"""Run one question through the agent graph.

Run:  python -m src.askagent "Can I still withdraw on 15 March?"
Test: python -m src.askagent --test        (all questions in eval/test_set.csv)
      python -m src.askagent --test Q15 Q22 Q24
      python -m src.askagent --test --resume     (skip ids already in part_b_results.csv)
Add --hyde anywhere to search with a made-up answer (HyDE):
      python -m src.askagent --hyde "Can I repeat a course?"
"""
import csv
import os
import sys
import time

from src import config
from src.graph import build_graph

app = build_graph()


def run(question):
    start_state = {"question": question, "retry_count": 0, "needs_retry": False}
    return app.invoke(start_state)


def show(final):
    print("Route:", final["route"])
    print("Search query:", final.get("search_query", "-"))
    print("Tool result:", final.get("tool_result", "-"))
    print("Retries used:", final["retry_count"])
    print("\nAnswer:", final["answer"])
    for s in final.get("sources", []):
        print(f"  [{s['n']}] {s['title']}, p.{s['page']}")


RESULTS_FILE = "part_b_results.csv"
FIELDS = ["id", "type", "question", "reference", "route", "search_query", "tool_result",
          "retries", "answer", "cited", "verifier_note"]


def save_results(results):
    with open(RESULTS_FILE, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)


def run_test_set(args):
    resume = "--resume" in args
    wanted_ids = [a for a in args if a != "--resume"]
    rows = list(csv.DictReader(open("eval/test_set.csv", encoding="utf-8")))
    if wanted_ids:
        rows = [r for r in rows if r["id"] in wanted_ids]

    results = []
    if resume and os.path.exists(RESULTS_FILE):
        results = list(csv.DictReader(open(RESULTS_FILE, encoding="utf-8-sig")))
        done = {r["id"] for r in results}
        rows = [r for r in rows if r["id"] not in done]

    for r in rows:
        try:
            final = run(r["question"])
        except Exception as error:
            print("error, waiting 30s and trying once more:", str(error)[:80])
            time.sleep(30)
            final = run(r["question"])

        cited = "; ".join(f"[{s['n']}] {s['title']} p.{s['page']}" for s in final.get("sources", []))
        results.append({
            "id": r["id"], "type": r["type"], "question": r["question"],
            "reference": r["reference_answer"], "route": final["route"],
            "search_query": final.get("search_query", ""), "tool_result": final.get("tool_result", ""),
            "retries": final["retry_count"], "answer": final["answer"], "cited": cited,
            "verifier_note": final.get("feedback", ""),
        })
        save_results(results)   # after every question, so a crash keeps the finished rows
        print(r["id"], r["type"], "->", final["route"], "| retries", final["retry_count"], "|",
              final["answer"][:80].replace("\n", " "))
        time.sleep(2)

    print("saved", RESULTS_FILE)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--hyde" in args:
        config.USE_HYDE = True
        RESULTS_FILE = "part_c_hyde_results.csv"   # keep the baseline file intact
        args.remove("--hyde")

    if args and args[0] == "--test":
        run_test_set(args[1:])
    else:
        show(run(" ".join(args) or "What is the minimum CGPA required to graduate?"))
