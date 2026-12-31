"""Central configuration, loaded from environment variables (optionally via a .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:  # python-dotenv is optional at runtime
        pass


@dataclass
class Settings:
    groq_api_key: str = ""
    tavily_api_key: str = ""
    # Fast model for the search/reader agents; stronger model for writer/critic.
    # Groq retires models from time to time, so both are env-overridable.
    agent_model: str = "llama-3.1-8b-instant"
    chain_model: str = "openai/gpt-oss-120b"
    threshold: float = 8.0   # critic score required to stop revising
    max_rounds: int = 3      # writer/critic rounds before giving up
    num_results: int = 5     # search results per query / pages to read

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv()
        return cls(
            groq_api_key=os.getenv("GROQ_API_KEY", ""),
            tavily_api_key=os.getenv("TAVILY_API_KEY", ""),
            agent_model=os.getenv("GROQ_AGENT_MODEL", "llama-3.1-8b-instant"),
            chain_model=os.getenv("GROQ_CHAIN_MODEL", "openai/gpt-oss-120b"),
        )

    def validate(self) -> None:
        """Fail fast with an actionable message if required keys are missing."""
        missing = []
        if not self.groq_api_key:
            missing.append("GROQ_API_KEY")
        if not self.tavily_api_key:
            missing.append("TAVILY_API_KEY")
        if missing:
            raise RuntimeError(
                "Missing required environment variable(s): "
                + ", ".join(missing)
                + ". Copy .env.example to .env and fill in your keys."
            )
