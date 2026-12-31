"""LLM construction (Groq via langchain-groq). Imported lazily so unit tests
for tools/schemas/orchestration don't need the Groq SDK installed."""

from __future__ import annotations

from typing import Any


def get_groq_llm(model: str, api_key: str, temperature: float = 0.0) -> Any:
    from langchain_groq import ChatGroq

    return ChatGroq(model=model, api_key=api_key, temperature=temperature)
