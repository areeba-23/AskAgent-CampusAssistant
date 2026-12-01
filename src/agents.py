import json
from datetime import date

from src import config
from src.llm import chat
from src.rag import retrieve, answer_from_chunks, format_context
from src.tools import gpa_calculator, date_calculator, DEFAULT_START

MAX_RETRIES = 2

ROUTER_PROMPT = """You are the router of a FAST-NUCES campus assistant.
Read the student's question and reply with exactly one word:
doc - the answer is in university documents (rules, policies, fees, grading, admissions)
tool - it only needs a calculation: a GPA/CGPA from numbers or grades, or a deadline / week number from a date.
  "Can I still withdraw / drop on <date>?" and "Which week is <date> in?" are tool questions, because the calendar rules are built into the tool.
both - it needs a calculation AND a rule from the documents (for example a CGPA and then what that CGPA means).
  Deadline and week questions are never "both"; the tool already knows the calendar rules.
out_of_scope - nothing to do with university studies (weather, recipes, jokes, general chat)
Questions about FAST rules that the documents might not cover are still doc, not out_of_scope."""

REWRITE_PROMPT = """Rewrite the student's question as a short search query for a database of FAST-NUCES
academic rules and policies. Keep the important keywords. Reply with the query only."""

HYDE_PROMPT = """Write a short passage of 3 or 4 sentences, in the style of a university rulebook,
that answers the student's question. It is fine if some details are guessed.
Do not add citations. Reply with the passage only."""

TOOL_PROMPT = f"""You pick a tool and pull its arguments out of the student's question.
Reply with JSON only, nothing else.

Tool 1, GPA or CGPA:
{{"tool": "gpa_calculator",
  "courses": [["A", 3], ["B+", 3]],
  "sem_gpa": null, "sem_credits": 0,
  "old_cgpa": null, "old_credits": 0}}
- courses is a list of [grade, credit_hours]. Leave it empty if the question gives a semester GPA instead.
- sem_gpa and sem_credits are for "I got a GPA of 3.4 in 17 credit hours".
- old_cgpa and old_credits are the earlier CGPA and its credit hours. Use null if there are none.

Tool 2, dates and deadlines:
{{"tool": "date_calculator",
  "date": "2026-03-15",
  "action": "withdraw",
  "start_date": null}}
- date is the date the student asks about, as YYYY-MM-DD.
- action is "withdraw", "add/drop", or null if they only ask which week it is.
- start_date is the semester start date from the question as YYYY-MM-DD, or null if the question does not give one."""

VERIFIER_PROMPT = """You check an answer against the source passages.
Look at every claim in the answer, especially numbers, dates, grades and conditions.
A claim is supported only if the passages (or the tool result) clearly say it.
If any specific claim, and especially any number, is NOT found in the passages, the answer is unsupported.
Reply with SUPPORTED, or with UNSUPPORTED: followed by the claim that has no support."""


def router_agent(state):
    reply = chat(ROUTER_PROMPT, state["question"]).lower()
    route = "doc"
    for word in ["out_of_scope", "both", "tool", "doc"]:
        if word in reply:
            route = word
            break
    return {"route": route}


def decline_agent(state):
    message = ("Sorry, I can only help with questions about FAST-NUCES rules, courses and "
               "academic calculations like GPA and deadlines.")
    return {"answer": message, "sources": []}


def generate_hypothetical(question):
    return chat(HYDE_PROMPT, question)


def retrieval_agent(state):
    if config.USE_HYDE:
        question = state["question"]
        if state.get("feedback"):
            question = f"{question}\n(An earlier answer had this problem: {state['feedback']})"
        fake_answer = generate_hypothetical(question)
        return {"search_query": fake_answer, "chunks": retrieve(fake_answer)}

    user_text = state["question"]
    if state.get("feedback"):
        user_text = (f"{user_text}\n\nThe last search was '{state['search_query']}' and the answer had "
                     f"a problem: {state['feedback']}\nWrite a different search query.")
    search_query = chat(REWRITE_PROMPT, user_text).strip().strip('"')
    chunks = retrieve(search_query)
    return {"search_query": search_query, "chunks": chunks}


def tool_agent(state):
    reply = chat(TOOL_PROMPT, state["question"])
    start = reply.find("{")
    end = reply.rfind("}")
    try:
        args = json.loads(reply[start:end + 1])
    except ValueError:
        return {"tool_result": "The tool arguments could not be read from the question."}

    if args.get("tool") == "gpa_calculator":
        courses = [(grade, credits) for grade, credits in args.get("courses") or []]
        result = gpa_calculator(courses, args.get("old_cgpa"), args.get("old_credits") or 0,
                                args.get("sem_gpa"), args.get("sem_credits") or 0)
        if "error" in result:
            return {"tool_result": result["error"]}
        text = f"GPA = {result['gpa']} over {result['credits']} credit hours."
        if "cgpa" in result:
            text = text + f" New CGPA = {result['cgpa']} over {result['total_credits']} credit hours."
        return {"tool_result": text}

    if args.get("tool") == "date_calculator":
        try:
            day = date.fromisoformat(args["date"])
            start_date = DEFAULT_START
            if args.get("start_date"):
                start_date = date.fromisoformat(args["start_date"])
        except (KeyError, ValueError):
            return {"tool_result": "The date could not be read from the question."}
        result = date_calculator(day, args.get("action"), start_date)
        return {"tool_result": result.get("message") or result.get("error")}

    return {"tool_result": "No tool matched this question."}


def check_support(answer_text, chunks, tool_result):
    passages = format_context(chunks)
    if tool_result:
        passages = passages + f"\n\nTool result: {tool_result}"
    reply = chat(VERIFIER_PROMPT, f"Passages:\n{passages}\n\nAnswer:\n{answer_text}")
    if reply.strip().upper().startswith("SUPPORTED"):
        return True, ""
    return False, reply.replace("UNSUPPORTED:", "").strip()


def answer_agent(state):
    question = state["question"]

    # a tool-only answer is already computed exactly, so there is nothing to cite or verify
    if state["route"] == "tool":
        return {"answer": state["tool_result"], "sources": [], "needs_retry": False}

    asked = question
    if state.get("feedback"):
        asked = f"{question}\n(Leave out anything the passages do not clearly say: {state['feedback']})"

    result = answer_from_chunks(asked, state["chunks"], state.get("tool_result") or "")

    if result["answer"] == config.REFUSAL:
        # the tool result is still a real answer even if the documents had nothing to add
        if state.get("tool_result"):
            return {"answer": state["tool_result"], "sources": [], "needs_retry": False}
        return {"answer": result["answer"], "sources": [], "needs_retry": False}

    supported, problem = check_support(result["answer"], state["chunks"], state.get("tool_result"))
    if supported:
        return {"answer": result["answer"], "sources": result["sources"], "needs_retry": False}

    if state["retry_count"] < MAX_RETRIES:
        return {"retry_count": state["retry_count"] + 1, "feedback": problem, "needs_retry": True}

    return {"answer": config.REFUSAL, "sources": [], "needs_retry": False, "feedback": problem}
