"""Pydantic schemas shared between agents, chains, and the orchestrator."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator


class Source(BaseModel):
    """A candidate page found by web search."""

    url: str
    title: str = ""
    snippet: str = ""
    score: Optional[float] = None


class ScrapedPage(BaseModel):
    """A page actually fetched and extracted by the Reader Agent's scrape tool."""

    url: str
    title: str = ""
    content: str = ""
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.content.strip())


def _clamp_score(value: object) -> object:
    """Clamp LLM-produced scores into the valid 0-10 range instead of failing."""
    if isinstance(value, (int, float)):
        return max(0.0, min(10.0, float(value)))
    return value


class Critique(BaseModel):
    """Structured output of the Critic Chain."""

    accuracy: float = Field(description="Groundedness/accuracy vs. the sources, 0-10")
    completeness: float = Field(description="Coverage of the question, 0-10")
    citation_quality: float = Field(description="Correct inline citations, 0-10")
    clarity: float = Field(description="Structure and readability, 0-10")
    overall_score: float = Field(description="Overall score, 0-10")
    summary: str = Field(default="", description="One-paragraph verdict")
    issues: list[str] = Field(default_factory=list, description="Specific problems found")
    suggestions: list[str] = Field(
        default_factory=list, description="Concrete fixes for the next draft"
    )

    _clamp = field_validator(
        "accuracy", "completeness", "citation_quality", "clarity", "overall_score",
        mode="before",
    )(_clamp_score)

    @property
    def verdict(self) -> str:
        return "pass" if self.overall_score >= 8.0 else "revise"
