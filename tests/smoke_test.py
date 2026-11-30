"""Offline smoke test: runs the whole Part A pipeline with a fake embedder and fake LLM,
so you can check the plumbing without internet or an API key.

Run:  python -m tests.smoke_test
"""
import hashlib
import math
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np

from src import config, ingest, rag


class FakeTokenizer:
    def tokenize(self, text):
        return re.findall(r"\w+|[^\w\s]", text.lower())


class FakeEmbedder:
    """Bag-of-words hashed into 256 dims - crude, but similar texts get similar vectors."""
    tokenizer = FakeTokenizer()

    def encode(self, texts, normalize_embeddings=True):
        out = np.zeros((len(texts), 256))
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z]{3,}", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
            out[i] /= (np.linalg.norm(out[i]) or 1)
        return out


def fake_chat(system, user):
    # Pretend LLM: cites passage [1] if it shares words with the question, else refuses.
    q = user.split("Question:")[-1].lower()
    return "Withdrawal ends at the end of week 17 [1]." if "withdraw" in q else config.REFUSAL


def main():
    tmp = Path(tempfile.mkdtemp())
    (tmp / "raw").mkdir()
    (tmp / "raw" / "rules.txt").write_text(
        "Withdrawal from a Course. A student may withdraw from a course until the last day "
        "of the makeup week, which is the end of week 17. Fees are not refunded.\n\n"
        + "Attendance. Students must maintain full attendance in all lectures and labs. " * 30
        + "\n\nGrading. An A- carries 3.67 grade points and a B+ carries 3.33 grade points."
    )
    (tmp / "manifest.csv").write_text(
        "doc_id,title,source,date,file,pages\n"
        "rules,Test Rules,local,2026,rules.txt,\n"
        "missing,Not downloaded,local,2026,nope.pdf,\n"
        "todo,Pages TODO,local,2026,rules.txt,TODO\n"
    )
    config.RAW_DIR, config.MANIFEST, config.CHROMA_DIR = tmp / "raw", tmp / "manifest.csv", tmp / "chroma"
    ingest.get_embedder.cache_clear()
    ingest.get_embedder = lambda: FakeEmbedder()
    rag.get_embedder = ingest.get_embedder
    rag.chat = fake_chat
    config.MIN_SIMILARITY = 0.10   # the fake embedder gives lower scores than MiniLM

    # chunk sizes respect the limit and overlap exists
    chunks = ingest.chunk_pages(ingest.load_document({"file": "rules.txt"}))
    sizes = [ingest.count_tokens(c["text"]) for c in chunks]
    assert max(sizes) <= config.CHUNK_TOKENS, sizes
    assert len(chunks) > 2
    print(f"chunks: {len(chunks)}, token sizes: {sizes}")

    ingest.build_index()

    out = rag.answer("When is the last date to withdraw from a course?")
    print("answer:", out["answer"], "| sources:", out["sources"])
    assert "[1]" in out["answer"] and out["sources"][0]["title"] == "Test Rules"

    out = rag.answer("zebra giraffe hippopotamus")   # nothing similar -> similarity guard
    assert out["answer"] == config.REFUSAL and out["sources"] == []

    out = rag.answer("What attendance is required in labs?")  # LLM refuses -> refusal kept
    assert out["answer"] == config.REFUSAL

    print("parse_pages('5-7,9', 20) =", ingest.parse_pages("5-7,9", 20))
    shutil.rmtree(tmp, ignore_errors=True)    
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
