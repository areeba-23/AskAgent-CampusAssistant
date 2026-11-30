"""Run every test question through AskAgent and save the results for review."""
import csv
import time

from src.rag import answer

rows = list(csv.DictReader(open("eval/test_set.csv", encoding="utf-8")))
out = []
for r in rows:
    res = answer(r["question"])
    out.append({
        "id": r["id"],
        "type": r["type"],
        "question": r["question"],
        "reference": r.get("reference_answer", ""),
        "answer": res["answer"],
        "cited": "; ".join(f"[{s['n']}] {s['title']} p.{s['page']}" for s in res["sources"]),
        "best_score": res["chunks"][0]["score"] if res["chunks"] else "",
    })
    print(r["id"], r["type"], "-", res["answer"][:90].replace("\n", " "))
    time.sleep(1)   # stay under the free-tier rate limit

with open("eval/part_a_results.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
    w.writeheader()
    w.writerows(out)
print("saved eval/part_a_results.csv")