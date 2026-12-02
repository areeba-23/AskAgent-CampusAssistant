"""Part C: recall@k with and without HyDE, on the test questions that retrieve from documents.

Run:  python -m src.eval_recall

recall@k = questions where at least one gold source is in the top-k chunks / retrieving questions.
Questions of type tool and unanswerable are skipped, they have no gold source to retrieve.
Rows are saved to part_c_recall.csv after every question.
"""
import csv
import time

from src import config
from src.agents import retrieval_agent

RESULTS_FILE = config.ROOT / "part_c_recall.csv"
FIELDS = ["id", "gold_sources", "v2_retrieved", "v2_hit", "v3_retrieved", "v3_hit"]


def retrieved_sources(question, use_hyde):
    config.USE_HYDE = use_hyde
    try:
        found = retrieval_agent({"question": question})
    except Exception as error:
        print("error, waiting 30s and trying once more:", str(error)[:80])
        time.sleep(30)
        found = retrieval_agent({"question": question})
    return [c["doc_id"] for c in found["chunks"]]


def save_results(results):
    with open(RESULTS_FILE, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)


def main():
    with open(config.ROOT / "eval" / "test_set.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["type"] in ("doc", "both")]

    print(f"top-k = {config.TOP_K}, retrieving questions = {len(rows)}")
    results = []
    for r in rows:
        gold = [d for d in r["source_doc_ids"].split(";") if d]
        v2 = retrieved_sources(r["question"], use_hyde=False)
        v3 = retrieved_sources(r["question"], use_hyde=True)
        v2_hit = any(d in v2 for d in gold)
        v3_hit = any(d in v3 for d in gold)

        results.append({
            "id": r["id"], "gold_sources": ";".join(gold),
            "v2_retrieved": ";".join(v2), "v2_hit": v2_hit,
            "v3_retrieved": ";".join(v3), "v3_hit": v3_hit,
        })
        save_results(results)
        print(r["id"], "off:", "hit" if v2_hit else "MISS", "| on:", "hit" if v3_hit else "MISS")
        time.sleep(2)

    config.USE_HYDE = False
    total = len(results)
    v2_hits = sum(x["v2_hit"] for x in results)
    v3_hits = sum(x["v3_hit"] for x in results)
    print(f"\nrecall@{config.TOP_K} HyDE off: {v2_hits}/{total} = {v2_hits / total:.2f}")
    print(f"recall@{config.TOP_K} HyDE on:  {v3_hits}/{total} = {v3_hits / total:.2f}")
    for x in results:
        if x["v2_hit"] != x["v3_hit"]:
            print("flipped:", x["id"], "off", x["v2_hit"], "-> on", x["v3_hit"])
    print("saved", RESULTS_FILE)


if __name__ == "__main__":
    main()
