# Design Document — `chatbot-by-langGraph`

## 1. Objective
Build a modular, testable, stateful conversational agent using **LangGraph** and **Gemini (`gemini-3.5-flash-lite`)** with deterministic tool execution, thread-isolated memory, and a live execution trace UI.

## 2. State & Graph Topology
- **State (`AgentState`):** Holds `messages` (merged via LangGraph's `add_messages` reducer) and `persona` (dynamic system instruction selector).
- **Nodes:**
  - `agent`: Prepends the selected persona `SystemMessage` and invokes the tool-bound LLM over a bounded sliding window (`MAX_HISTORY_MESSAGES = 20`) to prevent unbounded token growth.
  - `tools`: LangGraph `ToolNode` executing `calculator`, `current_datetime`, and `wikipedia_summary`.
- **Routing:** `START -> agent -> tools_condition` routes to `tools` whenever `tool_calls` are emitted, then loops `tools -> agent` until a final natural-language response is produced.

## 3. Safety & Reliability Choices
- **Safe AST Math Sandbox:** `calculator` parses arithmetic via Python's `ast.parse(..., mode="eval")` with an explicit operator allowlist (`+`, `-`, `*`, `/`, `**`, `%`), blocking arbitrary code execution (`eval` / `__import__`).
- **Offline Testability:** `build_graph(llm_with_tools)` accepts any mock/fake LLM so the entire `StateGraph` and `MemorySaver` checkpointer can be verified with `pytest` without API keys or network access.
