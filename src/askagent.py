"""Run one question through the agent graph.

Run:  python -m src.askagent "Can I still withdraw on 15 March?"
Test: python -m src.askagent --test        (all questions in eval/test_set.csv)
      python -m src.askagent --test Q15 Q22 Q24
"""
import csv
import sys
import time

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


def run_test_set(wanted_ids):
    rows = list(csv.DictReader(open("eval/test_set.csv", encoding="utf-8")))
    if wanted_ids:
        rows = [r for r in rows if r["id"] in wanted_ids]

    results = []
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
        print(r["id"], r["type"], "->", final["route"], "| retries", final["retry_count"], "|",
              final["answer"][:80].replace("\n", " "))
        time.sleep(2)

    with open("part_b_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print("saved part_b_results.csv")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        run_test_set(sys.argv[2:])
    else:
        show(run(" ".join(sys.argv[1:]) or "What is the minimum CGPA required to graduate?"))
