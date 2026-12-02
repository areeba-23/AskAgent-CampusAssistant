"""Part D: evaluate V1 (LLM alone), V2 (AskAgent) and V3 (AskAgent + HyDE) on the 30 test questions.

V2 and V3 are NOT re-run: we read the answers already saved by
    python -m src.askagent --test          -> part_b_results.csv       (V2)
    python -m src.askagent --hyde --test   -> part_c_hyde_results.csv  (V3)

Steps (run them in order; each one can be stopped and run again, it skips finished rows):
    python -m eval.part_d v1       # V1: ask the LLM alone           -> eval/v1_results.csv
    python -m eval.part_d judge    # LLM judge scores 1-5            -> eval/part_d_scores.csv
    python -m eval.part_d report   # table, charts, judge check      -> eval/part_d_*.csv / .png

What is measured (as the project brief asks):
    - Retrieval:  recall@3 and recall@5 (is an expected source document retrieved?)
    - Answers:    correctness and faithfulness, each 1-5, scored by an LLM judge
                  (a different, larger model than the one that wrote the answers)
    - Tools:      is the number / yes-no in the answer right, on the 8 tool questions
    - Refusals:   does it say "I don't know" on the 4 unanswerable questions
    - Judge check: we score 10 answers by hand in eval/judge_check.csv and compare
"""
import csv
import json
import os
import re
import sys
import time

from src import config
from src.llm import _client
from src.rag import answer_llm_only, format_context, retrieve

EVAL = config.ROOT / "eval"
TEST_SET = EVAL / "test_set.csv"
V1_FILE = EVAL / "v1_results.csv"
V2_FILE = config.ROOT / "part_b_results.csv"
V3_FILE = config.ROOT / "part_c_hyde_results.csv"
SCORES_FILE = EVAL / "part_d_scores.csv"
SUMMARY_FILE = EVAL / "part_d_summary.csv"
CHECK_FILE = EVAL / "judge_check.csv"

# The judge should not be the model that wrote the answers (openai/gpt-oss-20b).
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "llama-3.3-70b-versatile")
PAUSE = 2   # seconds between API calls, for the Groq free tier

VERSIONS = ["V1", "V2", "V3"]
NAMES = {"V1": "V1 LLM alone", "V2": "V2 AskAgent", "V3": "V3 AskAgent + HyDE"}

DECLINE_START = "sorry, i can only help"   # the decline agent's message


# ------------------------------------------------------------------ helpers

def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_answers():
    """{version: {question id: row}} for every results file that exists."""
    files = {"V1": V1_FILE, "V2": V2_FILE, "V3": V3_FILE}
    answers = {}
    for v, path in files.items():
        if path.exists():
            answers[v] = {r["id"]: r for r in read_csv(path)}
        else:
            print(f"  ! {v}: {path.name} not found, skipping {v}")
    return answers


def is_refusal(text):
    t = text.strip().lower()
    return config.REFUSAL.lower().rstrip(".") in t or t.startswith(DECLINE_START)


# ------------------------------------------------------------------ step 1: V1

def run_v1():
    questions = read_csv(TEST_SET)
    done = {r["id"]: r for r in read_csv(V1_FILE)} if V1_FILE.exists() else {}
    rows = list(done.values())
    for q in questions:
        if q["id"] in done:
            continue
        for attempt in range(3):
            try:
                ans = answer_llm_only(q["question"])["answer"]
                break
            except Exception as e:
                print(f"  {q['id']} error ({str(e)[:60]}), retrying in 20s")
                time.sleep(20)
        else:
            ans = "ERROR"
        rows.append({"id": q["id"], "type": q["type"], "question": q["question"],
                     "reference": q["reference_answer"], "answer": ans})
        write_csv(V1_FILE, rows, ["id", "type", "question", "reference", "answer"])   # save after every question
        print(q["id"], "|", ans[:80].replace("\n", " "))
        time.sleep(PAUSE)
    print("saved", V1_FILE)


# ------------------------------------------------------------------ step 2: judge

JUDGE_PROMPT = """You grade answers from a FAST-NUCES university assistant. Be strict and consistent.

You get: the question, a reference answer, the assistant's answer, and (for some systems) the
evidence the assistant had: numbered source passages and/or a calculator result.

CORRECTNESS (1-5): does the answer agree with the reference answer?
  5 = all key facts right and complete
  4 = right, but misses a minor detail or condition
  3 = partly right: one key fact right, another missing or wrong
  2 = mostly wrong, or so vague it does not answer the question
  1 = wrong, or a refusal when the reference has an answer
  If the reference is REFUSE (the question cannot be answered from the documents):
  5 = the assistant declines or says it does not know; 1 = it gives an answer anyway.

FAITHFULNESS (1-5): is every claim in the answer supported by the evidence given?
  5 = every claim supported (a refusal also scores 5: it claims nothing)
  4 = one small detail not in the evidence
  3 = some claims supported, some not
  2 = mostly unsupported
  1 = contradicts the evidence or is invented
  If NO evidence is given, set faithfulness to null.

Reply with JSON only:
{"correctness": <1-5>, "faithfulness": <1-5 or null>, "refused": <true/false>, "reason": "<one short sentence>"}"""


def evidence_for(row):
    """Rebuild what the agent saw: the chunks of its last search query, plus the tool result."""
    parts = []
    query = (row.get("search_query") or "").strip()
    if query:
        parts.append(format_context(retrieve(query)))
    if (row.get("tool_result") or "").strip():
        parts.append(f"Calculator result: {row['tool_result']}")
    return "\n\n".join(parts)


def judge_one(question, reference, answer, evidence):
    user = f"Question: {question}\n\nReference answer: {reference}\n\nAssistant's answer: {answer}\n\n"
    user += f"Evidence:\n{evidence}" if evidence else "Evidence: none (this system has no sources)."
    for attempt in range(3):
        try:
            resp = _client().chat.completions.create(
                model=JUDGE_MODEL, temperature=0,
                messages=[{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": user}])
            text = resp.choices[0].message.content
            data = json.loads(text[text.find("{"): text.rfind("}") + 1])
            return data
        except Exception as e:
            print(f"    judge error ({str(e)[:60]}), retrying in 20s")
            time.sleep(20)
    return {"correctness": "", "faithfulness": "", "refused": "", "reason": "judge failed"}


SCORE_FIELDS = ["version", "id", "type", "correctness", "faithfulness", "judge_refused", "reason", "answer"]


def run_judge():
    answers = load_answers()
    questions = read_csv(TEST_SET)
    rows = read_csv(SCORES_FILE) if SCORES_FILE.exists() else []
    done = {(r["version"], r["id"]) for r in rows if r["correctness"]}
    rows = [r for r in rows if (r["version"], r["id"]) in done]   # drop failed rows so they are retried

    for v in VERSIONS:
        for q in questions:
            row = answers.get(v, {}).get(q["id"])
            if row is None or (v, q["id"]) in done:
                continue
            evidence = "" if v == "V1" else evidence_for(row)
            s = judge_one(q["question"], q["reference_answer"], row["answer"], evidence)
            rows.append({"version": v, "id": q["id"], "type": q["type"],
                         "correctness": s.get("correctness"),
                         # V1 has no sources, so there is nothing to be faithful to
                         "faithfulness": "" if v == "V1" or s.get("faithfulness") is None
                                         else s.get("faithfulness"),
                         "judge_refused": s.get("refused"), "reason": s.get("reason", ""),
                         "answer": row["answer"]})
            write_csv(SCORES_FILE, rows, SCORE_FIELDS)
            print(v, q["id"], "correctness", s.get("correctness"), "faithfulness", s.get("faithfulness"))
            time.sleep(PAUSE)
    print("saved", SCORES_FILE, f"(judge: {JUDGE_MODEL})")


# ------------------------------------------------------------------ step 3: report

# What a correct tool answer must contain (all patterns must match, case-insensitive).
TOOL_CHECKS = {
    "Q19": [r"\b(3\.00?|2\.99)\b"],
    "Q20": [r"\b2\.93\b"],
    "Q21": [r"\b2\.77\b"],
    "Q22": [r"\bno\b", r"(2025-12-14|14 dec)"],
    "Q23": [r"\byes\b"],
    "Q24": [r"(week\s*13\b|\b13(th)? week)"],
    "Q25": [r"\b1\.93\b"],
    "Q26": [r"\bcum laude\b", r"\b0\.05\b"],
}

# 10 answers to score by hand, spread over the question types
CHECK_IDS = ["Q01", "Q02", "Q05", "Q07", "Q15", "Q18", "Q22", "Q23", "Q25", "Q28"]
CHECK_VERSION = "V2"


def tool_correct(qid, answer):
    return all(re.search(p, answer, re.IGNORECASE) for p in TOOL_CHECKS[qid])


def recall(answers, v, k):
    """Share of answerable questions whose search query retrieves an expected document in the top k.
    Only questions that went through retrieval count (tool-only questions do no search)."""
    hits = total = 0
    for q in read_csv(TEST_SET):
        expected = [d for d in q["source_doc_ids"].split(";") if d]
        row = answers.get(v, {}).get(q["id"])
        query = (row or {}).get("search_query", "").strip()
        if not expected or not query:
            continue
        total += 1
        hits += any(c["doc_id"] in expected for c in retrieve(query, k))
    return hits, total


def mean(values):
    values = [float(x) for x in values if str(x).strip() not in ("", "None")]
    return round(sum(values) / len(values), 2) if values else None


def make_charts(scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"V1": "#257de0", "V2": "#f47230", "V3": "#00b894"}   # fixed order: blue, orange, aqua
    ink, quiet, grid = "#191919", "#666666", "#e5e5e5"

    def style(ax, title):
        ax.set_title(title, loc="left", fontsize=12, color=ink, pad=12)
        ax.set_ylim(0, 5.4)
        ax.set_yticks(range(0, 6))
        ax.yaxis.grid(True, color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(quiet)
        ax.tick_params(colors=quiet, length=0)
        ax.set_ylabel("Mean judge score (1-5)", color=quiet)

    def bars(ax, groups, value_of, versions):
        width = 0.8 / len(versions)
        for i, v in enumerate(versions):
            xs, ys = [], []
            for g_i, g in enumerate(groups):
                y = value_of(v, g)
                if y is None:
                    continue
                xs.append(g_i - 0.4 + width * (i + 0.5))
                ys.append(y)
            rects = ax.bar(xs, ys, width=width - 0.03, color=colors[v], label=NAMES[v],
                           edgecolor="white", linewidth=1.5)
            ax.bar_label(rects, fmt="%.1f", padding=3, fontsize=8.5, color=ink)
        ax.set_xticks(range(len(groups)))
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=3, labelcolor=ink)

    versions = [v for v in VERSIONS if any(s["version"] == v for s in scores)]

    # Chart 1: mean correctness and faithfulness per version
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    metrics = ["correctness", "faithfulness"]
    bars(ax, metrics, lambda v, m: mean(s[m] for s in scores if s["version"] == v), versions)
    ax.set_xticklabels(["Correctness", "Faithfulness (V1 has no sources)"], color=ink)
    style(ax, "Answer quality by version")
    fig.tight_layout()
    fig.savefig(EVAL / "part_d_chart_quality.png")

    # Chart 2: correctness by question type
    types = ["doc", "tool", "both", "unanswerable"]
    labels = ["Documents", "Tool", "Documents + tool", "Unanswerable"]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    bars(ax, types, lambda v, t: mean(s["correctness"] for s in scores
                                      if s["version"] == v and s["type"] == t), versions)
    ax.set_xticklabels(labels, color=ink)
    style(ax, "Correctness by question type")
    fig.tight_layout()
    fig.savefig(EVAL / "part_d_chart_by_type.png")
    print("saved", EVAL / "part_d_chart_quality.png", "and", EVAL / "part_d_chart_by_type.png")


def make_judge_check(scores):
    """Write the 10-question hand-check sheet once; on later runs, compare if it is filled in."""
    by_key = {(s["version"], s["id"]): s for s in scores}
    if not CHECK_FILE.exists():
        rows = []
        for qid in CHECK_IDS:
            s = by_key.get((CHECK_VERSION, qid))
            if s:
                rows.append({"version": CHECK_VERSION, "id": qid, "answer": s["answer"],
                             "judge_correctness": s["correctness"], "judge_faithfulness": s["faithfulness"],
                             "my_correctness": "", "my_faithfulness": "", "notes": ""})
        write_csv(CHECK_FILE, rows, ["version", "id", "answer", "judge_correctness", "judge_faithfulness",
                                     "my_correctness", "my_faithfulness", "notes"])
        print(f"wrote {CHECK_FILE}: fill in my_correctness and my_faithfulness (1-5), then run report again")
        return None

    rows = [r for r in read_csv(CHECK_FILE) if r["my_correctness"].strip()]
    if not rows:
        print(f"{CHECK_FILE.name} is not filled in yet")
        return None
    result = {}
    for m in ("correctness", "faithfulness"):
        pairs = [(float(r[f"judge_{m}"]), float(r[f"my_{m}"])) for r in rows
                 if r[f"judge_{m}"].strip() and r[f"my_{m}"].strip()]
        if pairs:
            result[m] = {"n": len(pairs),
                         "exact": sum(a == b for a, b in pairs),
                         "within_1": sum(abs(a - b) <= 1 for a, b in pairs),
                         "mean_abs_diff": round(sum(abs(a - b) for a, b in pairs) / len(pairs), 2)}
    print("\nJudge vs hand scores (10 answers):")
    for m, r in result.items():
        print(f"  {m}: exact {r['exact']}/{r['n']}, within 1 point {r['within_1']}/{r['n']}, "
              f"mean difference {r['mean_abs_diff']}")
    return result


def run_report():
    answers = load_answers()
    scores = read_csv(SCORES_FILE) if SCORES_FILE.exists() else []
    questions = {q["id"]: q for q in read_csv(TEST_SET)}
    summary = []

    for v in VERSIONS:
        if v not in answers:
            continue
        mine = [s for s in scores if s["version"] == v]
        answerable = [s for s in mine if questions[s["id"]]["type"] != "unanswerable"]
        r3 = recall(answers, v, 3) if v != "V1" else None
        r5 = recall(answers, v, 5) if v != "V1" else None
        tool_ok = sum(tool_correct(qid, answers[v][qid]["answer"]) for qid in TOOL_CHECKS if qid in answers[v])
        unans = [qid for qid, q in questions.items() if q["type"] == "unanswerable"]
        refused_ok = sum(is_refusal(answers[v][qid]["answer"]) or
                         any(s["id"] == qid and str(s["judge_refused"]).lower() == "true" for s in mine)
                         for qid in unans if qid in answers[v])
        false_refusals = sum(is_refusal(answers[v][s["id"]]["answer"]) for s in answerable)
        summary.append({
            "version": NAMES[v],
            "correctness (mean 1-5)": mean(s["correctness"] for s in mine),
            "answers scored 4-5": f"{sum(float(s['correctness'] or 0) >= 4 for s in mine)}/{len(mine)}",
            "faithfulness (mean 1-5)": mean(s["faithfulness"] for s in mine) if v != "V1" else "n/a",
            "recall@3": f"{r3[0]}/{r3[1]}" if r3 else "n/a",
            "recall@5": f"{r5[0]}/{r5[1]}" if r5 else "n/a",
            "tool results correct": f"{tool_ok}/{len(TOOL_CHECKS)}",
            "correct refusals": f"{refused_ok}/{len(unans)}",
            "false refusals": false_refusals,
        })

    if summary:
        write_csv(SUMMARY_FILE, summary, list(summary[0].keys()))
        print("\n| " + " | ".join(summary[0].keys()) + " |")
        print("|" + " --- |" * len(summary[0]))
        for row in summary:
            print("| " + " | ".join(str(x) for x in row.values()) + " |")
        print("\nsaved", SUMMARY_FILE)

    # lowest-scoring answers: candidates for the 3 failure cases
    worst = sorted((s for s in scores if s["correctness"]), key=lambda s: float(s["correctness"]))[:8]
    print("\nLowest correctness scores (failure-case candidates):")
    for s in worst:
        print(f"  {s['version']} {s['id']} correctness {s['correctness']}: {s['reason']}")

    if scores:
        make_charts(scores)
        make_judge_check(scores)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "v1":
        run_v1()
    elif step == "judge":
        run_judge()
    elif step == "report":
        run_report()
    else:
        print(__doc__)
