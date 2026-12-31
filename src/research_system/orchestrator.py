"""Orchestration: Search Agent -> Reader Agent -> Writer/Critic revision loop.

Plain Python on purpose (no LangGraph): each stage is injected as a callable
or a LangChain runnable, which keeps the whole pipeline unit-testable with
fakes and no API keys.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .chains import format_critique, format_sources
from .schemas import Critique, ScrapedPage, Source

SearchFn = Callable[[str], list[Source]]
ReaderFn = Callable[[list[Source]], list[ScrapedPage]]


@dataclass
class ResearchResult:
    question: str
    answer: str
    pages: list[ScrapedPage]
    critiques: list[Critique] = field(default_factory=list)

    @property
    def rounds(self) -> int:
        return len(self.critiques)

    @property
    def final_score(self) -> Optional[float]:
        return self.critiques[-1].overall_score if self.critiques else None


def _as_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    content = getattr(result, "content", None)
    return str(content) if content is not None else str(result)


def _as_critique(result: Any) -> Critique:
    if isinstance(result, Critique):
        return result
    if isinstance(result, dict):
        return Critique(**result)
    return Critique.model_validate(result)


def run_research(
    question: str,
    *,
    writer_chain: Any,
    critic_chain: Any,
    search_fn: SearchFn,
    reader_fn: ReaderFn,
    max_rounds: int = 3,
    threshold: float = 8.0,
    log: Callable[[str], None] = print,
) -> ResearchResult:
    """Run the full pipeline and return the final draft plus its critique history."""
    log("[1/4] Search Agent: finding candidate pages...")
    candidates = search_fn(question)
    if not candidates:
        raise RuntimeError("Search Agent returned no candidate pages.")
    log(f"      {len(candidates)} candidate(s): " + ", ".join(s.url for s in candidates))

    log("[2/4] Reader Agent: scraping the most relevant pages...")
    all_pages = reader_fn(candidates)
    pages = [p for p in all_pages if p.ok]
    if not pages:
        raise RuntimeError(
            "Reader Agent could not extract readable text from any candidate page."
        )
    log(f"      Read {len(pages)} page(s) successfully.")

    sources_text = format_sources(pages)
    critiques: list[Critique] = []
    draft = ""

    for round_number in range(1, max_rounds + 1):
        log(f"[3/4] Writer Chain: drafting (round {round_number}/{max_rounds})...")
        draft = _as_text(
            writer_chain.invoke(
                {
                    "question": question,
                    "sources": sources_text,
                    "critique": format_critique(critiques[-1] if critiques else None),
                    "round_number": round_number,
                }
            )
        )

        log(f"[4/4] Critic Chain: scoring draft (round {round_number}/{max_rounds})...")
        critique = _as_critique(
            critic_chain.invoke(
                {"question": question, "draft": draft, "sources": sources_text}
            )
        )
        critiques.append(critique)
        log(
            f"      Score: {critique.overall_score:.1f}/10 — {critique.summary.strip()}"
        )
        if critique.overall_score >= threshold:
            log(f"Score {critique.overall_score:.1f} >= {threshold}: accepted.")
            break
        if round_number < max_rounds:
            log("Below threshold — sending critique back to the Writer Chain...")

    return ResearchResult(
        question=question, answer=draft, pages=pages, critiques=critiques
    )
