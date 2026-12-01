"""Part A, step 2: retrieve the top-k chunks and generate a cited answer.

Run:  python -m src.rag "Can I withdraw from a course in my first semester?"
"""
import re
import sys
from src import config
from src.ingest import get_collection, get_embedder
from src.llm import chat

SYSTEM_PROMPT = f"""You are AskAgent, an assistant for FAST-NUCES students.
Answer ONLY using the numbered context passages below.
- After every claim, cite the passage(s) it came from, like [1] or [2][3].
- If the passages do not contain the answer, reply exactly: "{config.REFUSAL}"
- If the question is about a different university than FAST-NUCES, reply exactly: "{config.REFUSAL}"
- Withdrawing from a COURSE is different from withdrawing from the UNIVERSITY or programme.
  Fee-refund schedules for leaving the university do not apply to course withdrawal.
- If a FAST-NUCES rule and an HEC policy disagree, give the FAST-NUCES rule, since it is what applies to FAST students.
- Include every detail from the passages that the question asks for (numbers, credit hours, thresholds,
  conditions, exceptions). Never drop a supported detail to save space.
- Do not use outside knowledge. Be concise, but never at the cost of the rule above.
- Write plain text only: no LaTeX, and cite only as [1], [2]."""

MAX_PER_DOC = 2      # at most this many chunks from any one document
CANDIDATES = 12      # how many chunks to fetch before applying the cap

def retrieve(query, k=config.TOP_K):
    """Return the k most similar chunks, at most MAX_PER_DOC from any one document."""
    vector = get_embedder().encode([query], normalize_embeddings=True).tolist()
    res = get_collection().query(query_embeddings=vector, n_results=max(CANDIDATES, k))
    out, per_doc = [], {}
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        if per_doc.get(meta["doc_id"], 0) >= MAX_PER_DOC:
            continue
        per_doc[meta["doc_id"]] = per_doc.get(meta["doc_id"], 0) + 1
        out.append({"text": doc, **meta, "score": round(1 - dist, 3)})   # cosine similarity
        if len(out) == k:
            break
    return out


def format_context(chunks):
    return "\n\n".join(
        f"[{i}] ({c['title']}, p.{c['page']})\n{c['text']}" for i, c in enumerate(chunks, 1)
    )


def answer(question, k=config.TOP_K):
    chunks = retrieve(question, k)
    return answer_from_chunks(question, chunks)


def answer_from_chunks(question, chunks, extra_context=""):
    # Guard 1: nothing relevant was retrieved -> refuse without calling the LLM.
    # A tool result in extra_context is a good enough reason to still answer.
    if not extra_context and (not chunks or chunks[0]["score"] < config.MIN_SIMILARITY):
        return {"answer": config.REFUSAL, "sources": [], "chunks": chunks}

    prompt = f"Context:\n{format_context(chunks)}\n\n"
    if extra_context:
        prompt += f"Tool result (computed exactly, no citation needed):\n{extra_context}\n\n"
    reply = chat(SYSTEM_PROMPT, prompt + f"Question: {question}")
    reply = re.sub(r"【(\d+)(?:†[^】]*)?】", r"[\1]", reply)   # model sometimes uses fullwidth brackets

    # Guard 2: the LLM itself said the context does not answer the question.
    refused = config.REFUSAL.lower().rstrip(".") in reply.lower()
    sources = [] if refused else [
        {"n": i, "title": c["title"], "source": c["source"], "date": c["date"], "page": c["page"]}
        for i, c in enumerate(chunks, 1) if f"[{i}]" in reply   # only passages actually cited
    ]
    return {"answer": config.REFUSAL if refused else reply, "sources": sources, "chunks": chunks}


def answer_llm_only(question):
    """Baseline V1 for Part D: the same LLM with no documents."""
    return {"answer": chat("You are a helpful assistant for FAST-NUCES students. Be concise.", question)}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What is the minimum CGPA required to graduate?"
    out = answer(q)
    print(f"Q: {q}\n\nA: {out['answer']}\n")
    for s in out["sources"]:
        print(f"  [{s['n']}] {s['title']}, p.{s['page']} ({s['date']}) - {s['source']}")
    print("\nRetrieved:", [(c["doc_id"], c["score"]) for c in out["chunks"]])
