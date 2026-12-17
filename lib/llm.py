import os
from typing import Any

from openai import OpenAI

DEFAULT_MODEL = "gpt-4o-mini"

_client: OpenAI | None = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
        )
    return _client


def chat(messages: list[dict[str, Any]], model: str = DEFAULT_MODEL, temperature: float = 0.2):
    """Thin wrapper around chat.completions.create so callers don't touch the client directly."""
    return get_client().chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
