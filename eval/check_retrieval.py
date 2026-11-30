"""Quick retrieval check: recall@k on the test-set questions that have a source document.

recall@k = fraction of questions where at least one of the expected source
documents appears among the top-k retrieved chunks.
Also prints the best similarity score for every question, which helps you pick
config.MIN_SIMILARITY (answerable questions should score above it, unanswerable below).

Run:  python -m eval.check_retrieval          (uses config.TOP_K)
      python -m eval.check_retrieval 3
"""
import csv
import sys

from src import config
from src.rag import retrieve


def main(k):
    with open(config.ROOT / "eval" / "test_set.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    hits = graded = 0
    print(f"{'id':<5}{'type':<14}{'best':>6}  hit  retrieved docs")
    for r in rows:
        chunks = retrieve(r["question"], k)
        got = [c["doc_id"] for c in chunks]
        expected = [d for d in r["source_doc_ids"].split(";") if d]
        mark = ""
        if expected:
            graded += 1
            ok = any(d in got for d in expected)
            hits += ok
            mark = "yes" if ok else "NO"
        best = chunks[0]["score"] if chunks else 0
        print(f"{r['id']:<5}{r['type']:<14}{best:>6.3f}  {mark:<4} {got}")

    if graded:
        print(f"\nrecall@{k} = {hits}/{graded} = {hits / graded:.2f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else config.TOP_K)
