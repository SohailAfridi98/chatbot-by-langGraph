"""Offline unit tests for agent tools (no API keys or network required)."""

import io
import json
from unittest.mock import patch

from langgraph_agent.tools import calculator, current_datetime, wikipedia_summary


def test_calculator_arithmetic():
    assert calculator.invoke({"expression": "2 + 3 * 4"}) == "14"
    assert calculator.invoke({"expression": "(2450 * 0.18) + 375"}) == "816.0"
    assert calculator.invoke({"expression": "2 ** 8"}) == "256"


def test_calculator_blocks_unsafe_code():
    res = calculator.invoke({"expression": "__import__('os').system('echo pwned')"})
    assert "Calculation error" in res


def test_calculator_division_by_zero():
    res = calculator.invoke({"expression": "10 / 0"})
    assert "Calculation error" in res


def test_current_datetime_format():
    res = current_datetime.invoke({"utc_offset_hours": 5})
    assert "UTC+5" in res


def test_wikipedia_summary_mocked():
    payload = json.dumps({
        "title": "Alan Turing",
        "extract": "English mathematician and computer scientist.",
        "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Alan_Turing"}},
    }).encode("utf-8")

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    with patch("urllib.request.urlopen", return_value=FakeResp(payload)):
        out = wikipedia_summary.invoke({"topic": "Alan Turing"})
    assert "Alan Turing" in out
    assert "https://en.wikipedia.org/wiki/Alan_Turing" in out
