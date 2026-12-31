"""Tests for the FastAPI backend (server.py) with the pipeline faked out."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import server  # noqa: E402
from research_system.orchestrator import ResearchResult  # noqa: E402
from research_system.schemas import Critique, ScrapedPage  # noqa: E402

FAKE_CRITIQUE = Critique(
    accuracy=9, completeness=8, citation_quality=9, clarity=8,
    overall_score=9.0, summary="solid", issues=[], suggestions=[],
)


def fake_execute(question, settings, log):
    log("[1/4] Search Agent: finding candidate pages...")
    log("      1 candidate(s): https://example.com/a")
    log("[2/4] Reader Agent: scraping the most relevant pages...")
    log("[3/4] Writer Chain: drafting (round 1/3)...")
    log("[4/4] Critic Chain: scoring draft (round 1/3)...")
    log("      Score: 9.0/10 — solid")
    return ResearchResult(
        question=question,
        answer="A cited answer [1].",
        pages=[ScrapedPage(url="https://example.com/a", title="Example", content="text")],
        critiques=[FAKE_CRITIQUE],
    )


@pytest.fixture()
def client(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(server, "_execute", fake_execute)
    return TestClient(server.app)


def parse_sse(text):
    events = []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data:"):
                events.append(json.loads(line[5:].strip()))
    return events


def _no_keys_settings():
    # Patch from_env directly: a local .env file would otherwise refill the
    # variables that delenv removes (load_dotenv runs inside from_env).
    return server.Settings(groq_api_key="", tavily_api_key="")


def test_health_reports_missing_keys(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(server.Settings, "from_env", classmethod(lambda cls: _no_keys_settings()))
    data = TestClient(server.app).get("/api/health").json()
    assert data["ok"] is False
    assert data["missing"] == ["GROQ_API_KEY", "TAVILY_API_KEY"]


def test_research_json(client):
    response = client.post("/api/research", json={"question": "What is X?"})
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "A cited answer [1]."
    assert data["final_score"] == 9.0 and data["rounds"] == 1
    assert data["references"] == [{"title": "Example", "url": "https://example.com/a"}]
    assert "# Research Report: What is X?" in data["markdown"]


def test_research_stream_events(client):
    response = client.post("/api/research/stream", json={"question": "What is X?"})
    assert response.status_code == 200
    events = parse_sse(response.text)
    types = [e["type"] for e in events]
    assert types[0] == "stage" and events[0]["stage"] == "search"
    assert "score" in types
    score = next(e for e in events if e["type"] == "score")
    assert score["score"] == 9.0 and score["round"] == 1
    assert types[-1] == "done"
    assert events[-1]["result"]["final_score"] == 9.0


def test_research_rejects_blank_question(client):
    response = client.post("/api/research", json={"question": "   "})
    assert response.status_code == 422


def test_missing_keys_returns_503(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(server.Settings, "from_env", classmethod(lambda cls: _no_keys_settings()))
    response = TestClient(server.app).post(
        "/api/research", json={"question": "What is X?"}
    )
    assert response.status_code == 503
    assert "GROQ_API_KEY" in response.json()["detail"]


def test_index_and_static_assets(client):
    index = client.get("/")
    assert index.status_code == 200
    assert 'id="question"' in index.text
    assert "/static/styles.css" in index.text
    js = client.get("/static/app.js")
    assert js.status_code == 200 and "/api/research/stream" in js.text
