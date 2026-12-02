"""Interactive Gradio Blocks GUI for the LangGraph ReAct Agent."""

import inspect
import traceback
import uuid
import gradio as gr
from langchain_core.messages import HumanMessage

from langgraph_agent.config import GEMINI_MODEL_ID, PERSONA_PROMPTS, get_gemini_api_key
from langgraph_agent.graph import compile_agent

CUSTOM_CSS = """
.gradio-container { max-width: 1180px !important; margin: auto !important; }
.header-banner {
    background: linear-gradient(135deg, #1e1b4b 0%, #4338ca 100%);
    color: white;
    padding: 20px 24px;
    border-radius: 14px;
    margin-bottom: 12px;
}
.header-banner h1 { margin: 0 0 6px 0; font-size: 1.55rem; color: white; }
.header-banner p { margin: 0; opacity: 0.92; font-size: 0.95rem; }
.status-pill {
    display: inline-block;
    background: rgba(255,255,255,0.16);
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    margin-top: 10px;
}
"""

SAMPLE_PROMPTS = [
    "What is 18% of 2450 plus 375?",
    "Fetch a Wikipedia summary of Alan Turing.",
    "What is the current date and time?",
    "My name is Sohail and I build multi-agent AI systems.",
]


def create_demo(agent_app):
    """Create the Gradio Blocks interface bound to a compiled LangGraph agent."""

    def run_agent(message, history, thread_id, persona):
        history = history or []
        if not message or not str(message).strip():
            return "", history, "*Send a message to inspect LangGraph node & tool execution.*"
        query = str(message).strip()
        tid = (thread_id or "default-thread").strip()
        config = {"configurable": {"thread_id": tid}}
        trace_lines = [f"**Thread ID:** `{tid}` | **Persona:** `{persona}`"]

        try:
            final_reply = ""
            for event in agent_app.stream(
                {"messages": [HumanMessage(content=query)], "persona": persona},
                config=config,
                stream_mode="updates",
            ):
                for node_name, update in event.items():
                    for m in update.get("messages", []):
                        tool_calls = getattr(m, "tool_calls", None)
                        if tool_calls:
                            calls_str = ", ".join(f"`{tc['name']}({tc['args']})`" for tc in tool_calls)
                            trace_lines.append(f"- **Node `{node_name}`** -> called {calls_str}")
                        elif node_name == "tools":
                            preview = str(m.content)[:220] + ("..." if len(str(m.content)) > 220 else "")
                            trace_lines.append(f"- **Node `tools` (`{m.name}`)** -> `{preview}`")
                        else:
                            trace_lines.append(f"- **Node `{node_name}`** -> generated final response")
                            final_reply = m.content
            if isinstance(final_reply, list):
                final_reply = " ".join(
                    str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in final_reply
                )
        except Exception as e:
            traceback.print_exc()
            final_reply = f"**Error:** {type(e).__name__}: {e}"
            trace_lines.append(f"- **Error:** `{e}`")

        history = history + [
            {"role": "user", "content": query},
            {"role": "assistant", "content": str(final_reply)},
        ]
        return "", history, "\n".join(trace_lines)

    def new_thread():
        return f"thread-{uuid.uuid4().hex[:6]}", [], "*Started a fresh conversation thread.*"

    chatbot_kwargs = {"height": 460, "show_label": False}
    if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
        chatbot_kwargs["type"] = "messages"

    theme = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate")

    with gr.Blocks(theme=theme, css=CUSTOM_CSS, title="LangGraph Stateful Agent") as demo:
        gr.HTML(f"""
            <div class="header-banner">
                <h1>LangGraph Stateful Tool-Calling Chatbot</h1>
                <p>Multi-node ReAct agent with persistent thread memory and conditional tool routing.</p>
                <div class="status-pill">
                    Graph: agent &harr; tools &nbsp;|&nbsp; Checkpointer: MemorySaver &nbsp;|&nbsp; LLM: {GEMINI_MODEL_ID}
                </div>
            </div>
        """)

        with gr.Row():
            with gr.Column(scale=1, min_width=270):
                gr.Markdown("### Session & Persona")
                thread_box = gr.Textbox(value="thread-1", label="Thread ID (Memory Key)")
                new_thread_btn = gr.Button("New Thread", variant="secondary", size="sm")
                persona_dd = gr.Dropdown(
                    choices=list(PERSONA_PROMPTS.keys()),
                    value="General Assistant",
                    label="Agent Persona",
                )
                gr.Markdown("### Try Tool & Memory Prompts")
                sample_btns = [gr.Button(p, size="sm", variant="secondary") for p in SAMPLE_PROMPTS]

            with gr.Column(scale=3):
                chatbot = gr.Chatbot(**chatbot_kwargs)
                with gr.Row():
                    msg_box = gr.Textbox(
                        placeholder="Ask a question, request a calculation, or look up a topic...",
                        show_label=False,
                        scale=5,
                        container=False,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)
                    clear_btn = gr.Button("Clear UI", variant="stop", size="sm", scale=1)

                with gr.Accordion("Agent Execution Trace (LangGraph Nodes & Tool Calls)", open=True):
                    trace_box = gr.Markdown("*Send a message to inspect LangGraph node & tool execution.*")

        send_btn.click(run_agent, inputs=[msg_box, chatbot, thread_box, persona_dd], outputs=[msg_box, chatbot, trace_box])
        msg_box.submit(run_agent, inputs=[msg_box, chatbot, thread_box, persona_dd], outputs=[msg_box, chatbot, trace_box])
        clear_btn.click(lambda: ("", [], "*Cleared chat display (thread memory preserved).*"), outputs=[msg_box, chatbot, trace_box])
        new_thread_btn.click(new_thread, outputs=[thread_box, chatbot, trace_box])
        for btn, p_text in zip(sample_btns, SAMPLE_PROMPTS):
            btn.click(
                lambda h, tid, per, q=p_text: run_agent(q, h, tid, per),
                inputs=[chatbot, thread_box, persona_dd],
                outputs=[msg_box, chatbot, trace_box],
            )
    return demo


def launch_app(share: bool = True, debug: bool = True):
    api_key = get_gemini_api_key()
    agent_app = compile_agent(api_key=api_key)
    demo = create_demo(agent_app)
    demo.launch(share=share, debug=debug)


if __name__ == "__main__":
    launch_app(share=False, debug=True)
