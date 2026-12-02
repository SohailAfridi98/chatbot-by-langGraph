"""Configuration, persona prompts, and API key resolution."""

import os
from getpass import getpass
from typing import Optional

GEMINI_MODEL_ID = "gemini-3.5-flash-lite"
MAX_HISTORY_MESSAGES = 20

PERSONA_PROMPTS = {
    "General Assistant": (
        "You are a helpful, concise AI assistant. "
        "Use tools whenever math, live date/time, or factual lookups help."
    ),
    "Technical & Code Mentor": (
        "You are a senior software engineer. "
        "Give crisp, practical answers and use tools when calculations or lookups are needed."
    ),
    "Research Aide": (
        "You are a thorough research assistant. "
        "Verify facts using wikipedia_summary when appropriate and cite sources clearly."
    ),
}


def get_gemini_api_key(prompt_if_missing: bool = True) -> Optional[str]:
    """Resolve GEMINI_API_KEY from environment, Colab Secrets, or interactive prompt."""
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key
    try:
        from google.colab import userdata

        key = userdata.get("GEMINI_API_KEY")
        if key:
            return key
    except Exception:
        pass
    if prompt_if_missing:
        return getpass("Enter your GEMINI_API_KEY: ")
    return None
