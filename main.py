#!/usr/bin/env python3
"""CLI entry point for the multi-agent research system.

Usage:
    python main.py "What are the latest developments in fusion energy?"
    python main.py "quantum error correction" --max-rounds 2 --threshold 7.5 \\
        --output outputs/quantum.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from the repo root without installing the package.
sys.path.insert(0, str(Path(__file__).parent / "src"))

from research_system.agents import (  # noqa: E402
    build_reader_agent,
    build_search_agent,
    run_reader_agent,
    run_search_agent,
)
from research_system.chains import build_critic_chain, build_writer_chain  # noqa: E402
from research_system.config import Settings  # noqa: E402
from research_system.llm import get_groq_llm  # noqa: E402
from research_system.orchestrator import run_research  # noqa: E402
from research_system.output import save_report  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-agent research: Search Agent + Reader Agent, "
        "then a Writer Chain scored by a Critic Chain."
    )
    parser.add_argument("question", nargs="+", help="Research question (quote it if it has spaces)")
    parser.add_argument("--output", default="outputs/report.md", help="Markdown report path")
    parser.add_argument("--max-rounds", type=int, default=3, help="Max writer/critic rounds (default 3)")
    parser.add_argument("--threshold", type=float, default=8.0, help="Score needed to accept a draft (default 8.0)")
    parser.add_argument("--num-results", type=int, default=5, help="Search results / pages to read (default 5)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    question = " ".join(args.question)

    settings = Settings.from_env()
    settings.threshold = args.threshold
    settings.max_rounds = args.max_rounds
    settings.num_results = args.num_results
    try:
        settings.validate()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    # Agents get the fast model; writer/critic chains get the stronger one.
    agent_llm = get_groq_llm(settings.agent_model, settings.groq_api_key, temperature=0.0)
    writer_llm = get_groq_llm(settings.chain_model, settings.groq_api_key, temperature=0.3)
    critic_llm = get_groq_llm(settings.chain_model, settings.groq_api_key, temperature=0.0)

    search_agent = build_search_agent(agent_llm, max_results=settings.num_results)
    reader_agent = build_reader_agent(agent_llm, max_pages=settings.num_results)
    writer_chain = build_writer_chain(writer_llm)
    critic_chain = build_critic_chain(critic_llm)

    try:
        result = run_research(
            question,
            writer_chain=writer_chain,
            critic_chain=critic_chain,
            search_fn=lambda q: run_search_agent(search_agent, q, settings.num_results),
            reader_fn=lambda cands: run_reader_agent(
                reader_agent, question, cands, settings.num_results
            ),
            max_rounds=settings.max_rounds,
            threshold=settings.threshold,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    path = save_report(result, args.output)
    print("\n===== FINAL ANSWER =====")
    print(result.answer)
    print("\n===== SUMMARY =====")
    for i, critique in enumerate(result.critiques, start=1):
        print(f"Round {i}: {critique.overall_score:.1f}/10")
    print(f"Report saved to: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
