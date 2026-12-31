"""The two chains (fixed LCEL pipelines, no tools):

- Writer Chain: prompt | LLM | StrOutputParser — drafts (or revises) an answer.
- Critic Chain: prompt | LLM.with_structured_output(Critique) — scores a draft.
"""

from __future__ import annotations

from typing import Any, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .schemas import Critique, ScrapedPage

_WRITER_SYSTEM = """You are an expert research writer.
Write a well-structured answer to the user's question using ONLY the sources provided below.
Rules:
- Every factual claim must be supported by a source; cite inline as [1], [2], ... using the source numbers given.
- Never invent facts, numbers, quotes, or URLs that are not in the sources.
- If the sources are insufficient to answer part of the question, say so explicitly instead of guessing.
- Use Markdown: a short summary first, then sections with headings, bullet points where useful.
- End with a "Limitations" note describing gaps in the sources, if any.
- If a critique of a previous draft is provided, revise the draft to address it while keeping what already worked."""

_WRITER_HUMAN = """Question: {question}

Sources:
{sources}

Critique of the previous draft (address this when revising; ignore if it says this is the first draft):
{critique}

Draft round: {round_number}
Write the answer now."""

_CRITIC_SYSTEM = """You are a skeptical research critic. You are given a question, a draft answer, and the exact sources the draft was allowed to use.
Score the draft strictly against those sources:
- accuracy: penalise any claim not supported by the sources, and any factual error.
- completeness: penalise missing aspects of the question that the sources could have covered.
- citation_quality: penalise missing, vague, or incorrect [n] citations.
- clarity: structure, readability, and organisation.
- overall_score: your holistic 0-10 score, weighted toward accuracy and completeness.
List specific issues (with quotes where possible) and concrete, actionable suggestions the writer can follow in a revision. Be strict: a draft with unsupported claims should not score 8 or above."""

_CRITIC_HUMAN = """Question: {question}

Draft answer:
{draft}

Sources:
{sources}

Score this draft now."""


def format_sources(pages: list[ScrapedPage]) -> str:
    """Numbered source block; the numbers are what the writer cites as [n]."""
    blocks = []
    for i, page in enumerate(pages, start=1):
        title = page.title or page.url
        blocks.append(f"[{i}] {title} <{page.url}>\n{page.content}")
    return "\n\n".join(blocks)


def format_critique(critique: Optional[Critique]) -> str:
    if critique is None:
        return "No critique yet — this is the first draft."
    lines = [
        f"Overall score: {critique.overall_score:.1f}/10 "
        f"(accuracy {critique.accuracy:.1f}, completeness {critique.completeness:.1f}, "
        f"citations {critique.citation_quality:.1f}, clarity {critique.clarity:.1f})",
        f"Summary: {critique.summary}",
        "Issues:",
        *[f"- {issue}" for issue in critique.issues],
        "Suggestions:",
        *[f"- {suggestion}" for suggestion in critique.suggestions],
    ]
    return "\n".join(lines)


def build_writer_chain(llm: Any):
    """Writer Chain: prompt | LLM | string output."""
    prompt = ChatPromptTemplate.from_messages(
        [("system", _WRITER_SYSTEM), ("human", _WRITER_HUMAN)]
    )
    return prompt | llm | StrOutputParser()


def build_critic_chain(llm: Any):
    """Critic Chain: prompt | LLM returning a structured Critique."""
    prompt = ChatPromptTemplate.from_messages(
        [("system", _CRITIC_SYSTEM), ("human", _CRITIC_HUMAN)]
    )
    return prompt | llm.with_structured_output(Critique)
