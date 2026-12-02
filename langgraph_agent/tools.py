"""Offline-safe and lightweight external tools for the LangGraph agent."""

import ast
import json
import operator
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from langchain_core.tools import tool

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_ast(node.operand))
    raise ValueError("Unsupported mathematical expression")


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression (supports +, -, *, /, **, %)."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_ast(tree.body)
        return str(result)
    except Exception as e:
        return f"Calculation error: {e}"


@tool
def current_datetime(utc_offset_hours: int = 5) -> str:
    """Get the current date and time for a given UTC offset in hours (default +5 for PKT)."""
    offset = int(utc_offset_hours)
    now = datetime.now(timezone(timedelta(hours=offset)))
    return f"{now.strftime('%A, %B %d, %Y at %I:%M %p')} (UTC{offset:+d})"


@tool
def wikipedia_summary(topic: str) -> str:
    """Fetch a concise summary of a topic from Wikipedia."""
    slug = urllib.parse.quote(topic.strip().replace(" ", "_"))
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
    req = urllib.request.Request(url, headers={"User-Agent": "LangGraph-Chatbot/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        title = data.get("title", topic)
        extract = data.get("extract", "No summary available.")
        page_url = data.get("content_urls", {}).get("desktop", {}).get("page", "")
        return f"{title}: {extract}\nSource: {page_url}"
    except Exception as e:
        return f"Could not fetch Wikipedia summary for '{topic}': {e}"


ALL_TOOLS = [calculator, current_datetime, wikipedia_summary]
