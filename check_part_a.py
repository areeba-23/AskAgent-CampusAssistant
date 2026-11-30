"""Part A final check: recall@3, recall@5 and RAG answers to all 30 test questions.
Everything is written to part_a_check.txt in the askagent folder.

Run:  python check_part_a.py
"""
import csv
import time

from src import config
from src.rag import answer, retrieve

OUT = config.ROOT / "part_a_check.txt"


def main():
    with open(config.ROOT / "eval" / "test_set.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    lines = []

    # 1. retrieval recall at k=3 and k=5
    for k in (3, 5):
        hits = graded = 0
        lines.append(f"===== RETRIEVAL k={k} =====")
        for r in rows:
            got = [c["doc_id"] for c in retrieve(r["question"], k)]
            expected = [d for d in r["source_doc_ids"].split(";") if d]
            if expected:
                graded += 1
                ok = any(d in got for d in expected)
                hits += ok
                if not ok:
                    lines.append(f"MISS {r['id']} expected {expected} got {got}")
        lines.append(f"recall@{k} = {hits}/{graded}\n")
        print(f"recall@{k} = {hits}/{graded}")

    # 2. full answers
    lines.append(f"===== ANSWERS (TOP_K={config.TOP_K}) =====")
    for r in rows:
        try:
            out = answer(r["question"])
            ans = out["answer"]
            docs = [(c["doc_id"], c["score"]) for c in out["chunks"]]
        except Exception as e:
            ans, docs = f"ERROR: {e}", []
        lines.append(f"\n{r['id']} [{r['type']}] {r['question']}\nREF: {r['reference_answer']}\n"
                     f"ANS: {ans}\nRETRIEVED: {docs}")
        print(f"{r['id']} done")
        time.sleep(2)   # Groq free-tier rate limit

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()