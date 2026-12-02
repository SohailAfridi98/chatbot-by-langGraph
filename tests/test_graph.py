"""Offline unit tests for LangGraph StateGraph routing and MemorySaver."""

from langchain_core.messages import AIMessage, HumanMessage

from langgraph_agent.graph import build_graph


class FakeToolLLM:
    """Deterministic fake LLM that exercises tool-calling and direct replies offline."""

    def invoke(self, messages):
        last = messages[-1]
        if getattr(last, "type", "") == "tool":
            return AIMessage(content=f"The result is {last.content}.")
        if "calculate" in str(last.content).lower():
            return AIMessage(
                content="",
                tool_calls=[{"name": "calculator", "args": {"expression": "6 * 7"}, "id": "call_1"}],
            )
        return AIMessage(content=f"Echo: {last.content}")


def test_graph_direct_reply_and_thread_isolation():
    app = build_graph(FakeToolLLM())
    cfg_a = {"configurable": {"thread_id": "thread-a"}}
    cfg_b = {"configurable": {"thread_id": "thread-b"}}

    out_a = app.invoke({"messages": [HumanMessage(content="Hello A")], "persona": "General Assistant"}, cfg_a)
    out_b = app.invoke({"messages": [HumanMessage(content="Hello B")], "persona": "General Assistant"}, cfg_b)

    assert out_a["messages"][-1].content == "Echo: Hello A"
    assert out_b["messages"][-1].content == "Echo: Hello B"
    assert len(out_a["messages"]) == 2
    assert len(out_b["messages"]) == 2


def test_graph_tool_call_loop():
    app = build_graph(FakeToolLLM())
    cfg = {"configurable": {"thread_id": "tool-thread"}}

    out = app.invoke({"messages": [HumanMessage(content="Please calculate 6*7")], "persona": "General Assistant"}, cfg)
    assert out["messages"][-1].content == "The result is 42."
