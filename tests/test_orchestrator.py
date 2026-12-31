"""End-to-end orchestrator tests with fake chains — no API keys needed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from research_system.orchestrator import run_research  # noqa: E402
from research_system.output import render_report  # noqa: E402
from research_system.schemas import Critique, ScrapedPage, Source  # noqa: E402


class FakeWriterChain:
    def __init__(self):
        self.inputs = []

    def invoke(self, payload):
        self.inputs.append(payload)
        round_number = payload["round_number"]
        return f"Draft v{round_number} answering with citations [1]."


class FakeCriticChain:
    """Returns queued scores as Critique objects (or dicts, to also exercise coercion)."""

    def __init__(self, scores):
        self.scores = list(scores)
        self.inputs = []

    def invoke(self, payload):
        self.inputs.append(payload)
        score = self.scores.pop(0)
        result = {
            "accuracy": score,
            "completeness": score,
            "citation_quality": score,
            "clarity": score,
            "overall_score": score,
            "summary": f"verdict at {score}",
            "issues": ["needs more detail"],
            "suggestions": ["add a citation"],
        }
        return Critique(**result) if len(self.inputs) % 2 else result


def _search_fn(question):
    return [Source(url="https://example.com/a", title="A")]


def _reader_fn(candidates):
    return [ScrapedPage(url="https://example.com/a", title="A", content="source text")]


def _run(writer, critic, **kwargs):
    return run_research(
        "What is X?",
        writer_chain=writer,
        critic_chain=critic,
        search_fn=_search_fn,
        reader_fn=_reader_fn,
        log=lambda msg: None,
        **kwargs,
    )


def test_loop_revises_until_threshold_met():
    writer, critic = FakeWriterChain(), FakeCriticChain([5.0, 9.0])
    result = _run(writer, critic, max_rounds=3, threshold=8.0)
    assert result.rounds == 2
    assert result.answer == "Draft v2 answering with citations [1]."
    assert result.final_score == 9.0
    # The second writer call must receive the first critique.
    assert "5.0/10" in writer.inputs[1]["critique"]


def test_loop_stops_at_max_rounds_below_threshold():
    writer, critic = FakeWriterChain(), FakeCriticChain([3.0, 4.0, 4.5])
    result = _run(writer, critic, max_rounds=3, threshold=8.0)
    assert result.rounds == 3 and result.final_score == 4.5


def test_first_draft_passing_stops_immediately():
    writer, critic = FakeWriterChain(), FakeCriticChain([9.5])
    result = _run(writer, critic, max_rounds=3, threshold=8.0)
    assert result.rounds == 1


def test_no_sources_raises():
    try:
        run_research(
            "q?",
            writer_chain=FakeWriterChain(),
            critic_chain=FakeCriticChain([9.0]),
            search_fn=lambda q: [],
            reader_fn=_reader_fn,
            log=lambda msg: None,
        )
    except RuntimeError as exc:
        assert "no candidate" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")


def test_report_contains_references_and_scores():
    result = _run(FakeWriterChain(), FakeCriticChain([9.0]), max_rounds=3, threshold=8.0)
    markdown = render_report(result)
    assert "# Research Report: What is X?" in markdown
    assert "[A](https://example.com/a)" in markdown
    assert "| 1 | 9.0 |" in markdown
