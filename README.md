# Stateful Tool-Calling Chatbot with LangGraph & Gemini

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SohailAfridi98/chatbot-by-langGraph/blob/main/Chatbot_by_LangGraph.ipynb)

A modular, production-structured **LangGraph ReAct Agent** powered by **Gemini (`gemini-3.5-flash-lite`)** with persistent multi-thread memory (`MemorySaver`), conditional tool routing, offline `pytest` verification, and an interactive **Gradio** web interface.

## Key Features

- **Multi-Node LangGraph Workflow:** Uses `StateGraph` with `tools_condition` to dynamically route between reasoning (`agent`) and tool execution (`tools`).
- **Persistent Multi-Thread Memory:** Uses LangGraph's `MemorySaver` checkpointer with a bounded 20-message sliding window so each `thread_id` maintains isolated conversation state.
- **Built-In Tools:**
  - `calculator` — Safe AST-based arithmetic evaluator (`+`, `-`, `*`, `/`, `**`, `%`) blocking arbitrary code execution
  - `current_datetime` — Timezone-aware date & time lookup
  - `wikipedia_summary` — Live topic summaries via Wikipedia's REST API
- **Interactive Gradio GUI:** Includes thread switching (`New Thread`), an **Agent Persona** selector, one-click tool prompts, and a live **Agent Execution Trace**.
- **Offline `pytest` Suite:** Verifies tool safety, graph routing, and thread isolation without requiring an API key.

## Architecture

```mermaid
flowchart LR
    U[User Message<br/>Gradio GUI] --> S((START))
    S --> A[agent Node<br/>Gemini 3.5 Flash-Lite]
    A -->|tools_condition: tool_calls| T[tools Node<br/>calculator / datetime / wikipedia]
    T --> A
    A -->|tools_condition: final answer| E((END))
    M[(MemorySaver<br/>Thread Checkpointer)] <--> A
```

## Quickstart

### Option 1: Google Colab (Recommended)
1. Click the **Open in Colab** badge above (standard **CPU** runtime works out of the box).
2. Add your `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/) to **Colab Secrets** (or enter it when prompted).
3. Run the cells to install dependencies, execute `pytest -v`, and launch the Gradio GUI.

### Option 2: Local Setup
```bash
git clone https://github.com/SohailAfridi98/chatbot-by-langGraph.git
cd chatbot-by-langGraph
pip install -r requirements.txt
pytest -v
python -m langgraph_agent.app
```

## Repository Structure

```text
├── langgraph_agent/
│   ├── __init__.py
│   ├── config.py          # Model config, persona prompts & API key loader
│   ├── tools.py           # Safe AST calculator, datetime & Wikipedia tools
│   ├── graph.py           # AgentState, StateGraph & MemorySaver compiler
│   └── app.py             # Gradio Blocks GUI entrypoint
├── tests/
│   ├── test_tools.py      # Offline unit tests for tools & AST sandbox
│   └── test_graph.py      # Offline StateGraph & thread-isolation tests
├── docs/
│   └── DESIGN_DOC.md      # Architecture & engineering design notes
├── Chatbot_by_LangGraph.ipynb  # Thin Colab testbench (pytest + Gradio)
├── requirements.txt
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```
