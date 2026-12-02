"""Stateful LangGraph ReAct workflow with thread-isolated MemorySaver."""

from typing import Annotated, Any, Optional, TypedDict
from langchain_core.messages import SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from langgraph_agent.config import GEMINI_MODEL_ID, MAX_HISTORY_MESSAGES, PERSONA_PROMPTS
from langgraph_agent.tools import ALL_TOOLS


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    persona: str


def build_graph(llm_with_tools: Any, checkpointer: Optional[Any] = None, tools=None):
    """Build and compile the multi-node StateGraph using any tool-bound LLM."""
    tools = tools or ALL_TOOLS

    def agent_node(state: AgentState):
        persona_name = state.get("persona", "General Assistant")
        sys_prompt = PERSONA_PROMPTS.get(persona_name, PERSONA_PROMPTS["General Assistant"])
        recent_msgs = state["messages"][-MAX_HISTORY_MESSAGES:]
        response = llm_with_tools.invoke([SystemMessage(content=sys_prompt)] + recent_msgs)
        return {"messages": [response]}

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(tools))

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", tools_condition)
    workflow.add_edge("tools", "agent")

    return workflow.compile(checkpointer=checkpointer or MemorySaver())


def compile_agent(api_key: str, model_id: str = GEMINI_MODEL_ID, temperature: float = 0.2):
    """Instantiate ChatGoogleGenerativeAI and compile the stateful LangGraph agent."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    llm = ChatGoogleGenerativeAI(
        model=model_id,
        google_api_key=api_key,
        temperature=temperature,
    )
    return build_graph(llm.bind_tools(ALL_TOOLS))
