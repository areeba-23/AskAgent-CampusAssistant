from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from src.agents import router_agent, retrieval_agent, tool_agent, answer_agent, decline_agent


class AgentState(TypedDict, total=False):
    question: str
    route: str
    search_query: str
    chunks: list
    tool_result: str
    answer: str
    sources: list
    retry_count: int
    feedback: str
    needs_retry: bool


def after_router(state):
    if state["route"] == "tool":
        return "tool"
    if state["route"] == "out_of_scope":
        return "decline"
    return "retrieval"


def after_retrieval(state):
    # the "both" route also needs the tool, but only the first time through
    if state["route"] == "both" and not state.get("tool_result"):
        return "tool"
    return "answer"


def after_answer(state):
    if state["needs_retry"]:
        return "retrieval"
    return END


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("router", router_agent)
    graph.add_node("retrieval", retrieval_agent)
    graph.add_node("tool", tool_agent)
    graph.add_node("answer", answer_agent)
    graph.add_node("decline", decline_agent)

    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", after_router, ["tool", "decline", "retrieval"])
    graph.add_conditional_edges("retrieval", after_retrieval, ["tool", "answer"])
    graph.add_edge("tool", "answer")
    graph.add_conditional_edges("answer", after_answer, ["retrieval", END])
    graph.add_edge("decline", END)

    return graph.compile()


def save_picture(path="graph.png"):
    picture = build_graph().get_graph().draw_mermaid_png()
    with open(path, "wb") as f:
        f.write(picture)
    print("saved", path)


if __name__ == "__main__":
    save_picture()
