"""Tests for the agent runners' JSON parsing and deterministic fallbacks."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from research_system.agents import (  # noqa: E402
    parse_scraped_pages,
    parse_sources,
    run_reader_agent,
    run_search_agent,
)
from research_system.schemas import Source  # noqa: E402


class FakeAgent:
    """Minimal AgentExecutor stand-in returning a canned final output."""

    def __init__(self, output):
        self.output = output
        self.calls = []

    def invoke(self, payload):
        self.calls.append(payload)
        return {"output": self.output}


def test_parse_sources_from_fenced_json():
    output = '```json\n[{"url": "https://x.dev/1", "title": "One"}]\n```'
    sources = parse_sources(output)
    assert sources[0].url == "https://x.dev/1" and sources[0].title == "One"


def test_parse_sources_accepts_url_strings_and_dedupes():
    output = '["https://x.dev/1", "https://x.dev/1"]'
    assert [s.url for s in parse_sources(output)] == ["https://x.dev/1"]


def test_parse_scraped_pages():
    output = '{"pages": [{"url": "https://x.dev/1", "title": "T", "content": "text"}]}'
    pages = parse_scraped_pages(output)
    assert pages[0].ok and pages[0].content == "text"


def test_run_reader_agent_uses_agent_output():
    agent = FakeAgent('[{"url": "https://x.dev/1", "title": "T", "content": "from agent"}]')
    candidates = [Source(url="https://x.dev/1"), Source(url="https://x.dev/2")]
    pages = run_reader_agent(agent, "q?", candidates)
    assert len(pages) == 1 and pages[0].content == "from agent"


def test_run_search_agent_falls_back_when_output_unparseable(monkeypatch):
    import research_system.agents as agents

    monkeypatch.setattr(
        agents, "search_web", lambda query, max_results: [Source(url="https://fallback.dev")]
    )
    sources = run_search_agent(FakeAgent("I cannot follow JSON instructions."), "q?")
    assert [s.url for s in sources] == ["https://fallback.dev"]
