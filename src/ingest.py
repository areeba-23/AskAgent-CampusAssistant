"""Part A, step 1: load documents -> split into chunks -> embed -> store in Chroma.

Run:  python -m src.ingest
"""
import csv
import re
from functools import lru_cache

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from src import config


# ---------------------------------------------------------------- loading

def parse_pages(spec, n_pages):
    """'5-7' -> [5, 6, 7]   (1-based, inclusive). Empty spec = all pages."""
    if not spec:
        return list(range(1, n_pages + 1))
    pages = []
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        pages.extend(range(int(a), int(b or a) + 1))
    return [p for p in pages if 1 <= p <= n_pages]


def clean(text):
    text = text.replace("­", "")            # soft hyphens from PDFs
    text = re.sub(r"[ \t]+", " ", text)          # collapse spaces
    text = re.sub(r"\n{3,}", "\n\n", text)       # collapse blank lines
    return text.strip()


def load_document(row):
    """Return a list of (page_number, text) for one manifest row."""
    path = config.RAW_DIR / row["file"]
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(path)
        pages = parse_pages(row.get("pages", ""), len(reader.pages))
        return [(p, clean(reader.pages[p - 1].extract_text() or "")) for p in pages]
    if suffix in (".txt", ".md"):
        return [(1, clean(path.read_text(encoding="utf-8")))]
    if suffix in (".html", ".htm"):
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        return [(1, clean(soup.get_text("\n")))]
    raise ValueError(f"Unsupported file type: {path.name}")


def read_manifest():
    with open(config.MANIFEST, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["doc_id"].strip()]


# ---------------------------------------------------------------- chunking

@lru_cache(maxsize=1)
def get_embedder():
    return SentenceTransformer(config.EMBED_MODEL)


def count_tokens(text):
    """Number of word-piece tokens the embedding model will see."""
    return len(get_embedder().tokenizer.tokenize(text))


def split_sentences(text):
    # Split after . ? ! or at line breaks; good enough for policy documents.
    parts = re.split(r"(?<=[.?!])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_pages(pages, max_tokens=config.CHUNK_TOKENS, overlap=config.OVERLAP_TOKENS):
    """Pack whole sentences into chunks of at most `max_tokens` tokens.

    The last sentences of each chunk (about `overlap` tokens) are repeated at the
    start of the next chunk, so a rule that falls on a boundary is not cut in half.
    Each chunk remembers the page its first sentence came from (for citations).
    """
    # 1. sentence list with page numbers; very long "sentences" are split by words
    sents = []
    for page, text in pages:
        for s in split_sentences(text):
            words = s.split()
            while count_tokens(" ".join(words)) > max_tokens:
                cut = max(1, len(words) // 2)
                while cut > 1 and count_tokens(" ".join(words[:cut])) > max_tokens:
                    cut //= 2
                sents.append((page, " ".join(words[:cut])))
                words = words[cut:]
            if words:
                sents.append((page, " ".join(words)))

    # 2. greedy packing
    chunks, current, current_tokens = [], [], 0
    for page, s in sents:
        n = count_tokens(s)
        if current and current_tokens + n > max_tokens:
            chunks.append(current)
            # carry over the tail of the previous chunk as overlap
            tail, tail_tokens = [], 0
            for prev in reversed(current):
                t = count_tokens(prev[1])
                if tail_tokens + t > overlap:
                    break
                tail.insert(0, prev)
                tail_tokens += t
            current, current_tokens = tail, tail_tokens
        current.append((page, s))
        current_tokens += n
    if current:
        chunks.append(current)

    return [{"page": c[0][0], "text": " ".join(s for _, s in c)} for c in chunks]


# ---------------------------------------------------------------- storing

def get_collection(reset=False):
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    if reset:
        try:
            client.delete_collection(config.COLLECTION)
        except Exception:
            pass
    # cosine space: distance = 1 - cosine similarity
    return client.get_or_create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})


def build_index():
    rows = read_manifest()
    collection = get_collection(reset=True)
    total = indexed = 0
    for row in rows:
        if not (config.RAW_DIR / row["file"]).exists():
            print(f"  - {row['doc_id']}: file '{row['file']}' not in data/raw yet, skipped")
            continue
        if "TODO" in row.get("pages", ""):
            print(f"  - {row['doc_id']}: page range still TODO in manifest, skipped")
            continue
        chunks = chunk_pages(load_document(row))
        if not chunks:
            print(f"  ! {row['doc_id']}: no text extracted (scanned PDF?)")
            continue
        texts = [c["text"] for c in chunks]
        vectors = get_embedder().encode(texts, normalize_embeddings=True).tolist()
        collection.add(
            ids=[f"{row['doc_id']}::{i}" for i in range(len(chunks))],
            documents=texts,
            embeddings=vectors,
            metadatas=[{
                "doc_id": row["doc_id"], "title": row["title"], "source": row["source"],
                "date": row["date"], "page": c["page"], "chunk": i,
            } for i, c in enumerate(chunks)],
        )
        total += len(chunks)
        indexed += 1
        print(f"  {row['doc_id']:<28} {len(chunks):>4} chunks")
    print(f"Indexed {indexed}/{len(rows)} documents, {total} chunks -> {config.CHROMA_DIR}")


if __name__ == "__main__":
    build_index()
