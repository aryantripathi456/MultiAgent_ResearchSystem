#!/usr/bin/env python3
"""Web UI backend: FastAPI wrapper around the existing research pipeline.

Serves the static frontend in `web/` and exposes:
- GET  /                        -> the UI
- GET  /api/health              -> {ok, missing[]} (whether API keys are configured)
- POST /api/research            -> full JSON result (synchronous)
- POST /api/research/stream     -> Server-Sent Events: stage/score progress, then a final result

API keys stay server-side: the frontend only ever sees progress events and the
finished report. `run_research()` is synchronous, so it runs in a thread and
forwards its `log` lines through an asyncio queue to the event stream.

Run:  .\\.venv\\Scripts\\python.exe -m uvicorn server:app --port 8000
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Optional

sys.path.insert(0, str(Path(__file__).parent / "src"))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field, field_validator  # noqa: E402

from research_system.agents import (  # noqa: E402
    build_reader_agent,
    build_search_agent,
    run_reader_agent,
    run_search_agent,
)
from research_system.chains import build_critic_chain, build_writer_chain  # noqa: E402
from research_system.config import Settings  # noqa: E402
from research_system.llm import get_groq_llm  # noqa: E402
from research_system.orchestrator import ResearchResult, run_research  # noqa: E402
from research_system.output import render_report  # noqa: E402

WEB_DIR = Path(__file__).parent / "web"

app = FastAPI(title="Multi-Agent Research System")


# --------------------------------------------------------------------------- #
# Request/response shapes
# --------------------------------------------------------------------------- #
class ResearchRequest(BaseModel):
    question: str
    threshold: float = Field(default=8.0, ge=0.0, le=10.0)
    max_rounds: int = Field(default=3, ge=1, le=5)
    num_results: int = Field(default=5, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be empty.")
        return value


def _settings_for(request: ResearchRequest) -> Settings:
    settings = Settings.from_env()
    settings.threshold = request.threshold
    settings.max_rounds = request.max_rounds
    settings.num_results = request.num_results
    return settings


def _validate_or_503(settings: Settings) -> None:
    try:
        settings.validate()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _result_payload(result: ResearchResult) -> dict[str, Any]:
    return {
        "question": result.question,
        "answer": result.answer,
        "markdown": render_report(result),
        "references": [
            {"title": page.title or page.url, "url": page.url} for page in result.pages
        ],
        "critiques": [c.model_dump() for c in result.critiques],
        "rounds": result.rounds,
        "final_score": result.final_score,
    }


# --------------------------------------------------------------------------- #
# Pipeline execution (kept in one place so tests can monkeypatch it)
# --------------------------------------------------------------------------- #
def build_pipeline(settings: Settings):
    """Mirror of main.py: fast model for agents, stronger model for chains."""
    agent_llm = get_groq_llm(settings.agent_model, settings.groq_api_key, temperature=0.0)
    writer_llm = get_groq_llm(settings.chain_model, settings.groq_api_key, temperature=0.3)
    critic_llm = get_groq_llm(settings.chain_model, settings.groq_api_key, temperature=0.0)
    return (
        build_writer_chain(writer_llm),
        build_critic_chain(critic_llm),
        build_search_agent(agent_llm, max_results=settings.num_results),
        build_reader_agent(agent_llm, max_pages=settings.num_results),
    )


def _execute(
    question: str, settings: Settings, log: Callable[[str], None]
) -> ResearchResult:
    writer_chain, critic_chain, search_agent, reader_agent = build_pipeline(settings)
    return run_research(
        question,
        writer_chain=writer_chain,
        critic_chain=critic_chain,
        search_fn=lambda q: run_search_agent(search_agent, q, settings.num_results),
        reader_fn=lambda cands: run_reader_agent(
            reader_agent, question, cands, settings.num_results
        ),
        max_rounds=settings.max_rounds,
        threshold=settings.threshold,
        log=log,
    )


# --------------------------------------------------------------------------- #
# Log-line -> UI event mapping (orchestrator emits "[1/4] ..." style lines)
# --------------------------------------------------------------------------- #
_ROUND_RE = re.compile(r"round (\d+)", re.IGNORECASE)
_SCORE_RE = re.compile(r"Score:\s*([\d.]+)/10(?:\s*—\s*(.*))?")


def _stage(stage: str, status: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"type": "stage", "stage": stage, "status": status, "message": message, **extra}


def events_for_log(line: str, state: dict[str, Any]) -> list[dict[str, Any]]:
    """Translate one orchestrator log line into zero or more UI events."""
    text = line.strip()
    if text.startswith("[1/4]"):
        return [_stage("search", "active", text)]
    if text.startswith("[2/4]"):
        return [_stage("search", "done", ""), _stage("reader", "active", text)]
    if text.startswith("[3/4]"):
        match = _ROUND_RE.search(text)
        state["round"] = int(match.group(1)) if match else state.get("round", 1)
        return [
            _stage("reader", "done", ""),
            _stage("writer", "active", text, round=state["round"]),
        ]
    if text.startswith("[4/4]"):
        match = _ROUND_RE.search(text)
        if match:
            state["round"] = int(match.group(1))
        return [
            _stage("writer", "done", "", round=state.get("round")),
            _stage("critic", "active", text, round=state.get("round")),
        ]
    score_match = _SCORE_RE.search(text)
    if score_match:
        return [
            {
                "type": "score",
                "round": state.get("round", 1),
                "score": float(score_match.group(1)),
                "message": (score_match.group(2) or "").strip(),
            }
        ]
    if text:
        return [{"type": "info", "message": text}]
    return []


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/api/health")
def health() -> dict[str, Any]:
    settings = Settings.from_env()
    missing = []
    if not settings.groq_api_key:
        missing.append("GROQ_API_KEY")
    if not settings.tavily_api_key:
        missing.append("TAVILY_API_KEY")
    return {"ok": not missing, "missing": missing}


@app.post("/api/research")
def research(request: ResearchRequest) -> dict[str, Any]:
    settings = _settings_for(request)
    _validate_or_503(settings)
    try:
        result = _execute(request.question, settings, log=lambda _msg: None)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return _result_payload(result)


_DONE = object()


@app.post("/api/research/stream")
async def research_stream(request: ResearchRequest) -> StreamingResponse:
    settings = _settings_for(request)
    _validate_or_503(settings)

    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def enqueue(item: Any) -> None:  # called from the worker thread
        loop.call_soon_threadsafe(queue.put_nowait, item)

    def worker() -> None:
        try:
            result = _execute(
                request.question, settings, log=lambda msg: enqueue(("log", msg))
            )
            enqueue(("result", _result_payload(result)))
        except Exception as exc:  # noqa: BLE001 - report to the UI as an event
            enqueue(("error", str(exc)))
        finally:
            enqueue(_DONE)

    async def event_source():
        task = asyncio.create_task(asyncio.to_thread(worker))
        state: dict[str, Any] = {}
        try:
            while True:
                item = await queue.get()
                if item is _DONE:
                    break
                kind, payload = item
                if kind == "log":
                    for event in events_for_log(payload, state):
                        yield _sse(event)
                elif kind == "result":
                    yield _sse({"type": "done", "result": payload})
                elif kind == "error":
                    yield _sse({"type": "error", "message": payload})
        finally:
            await task

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --------------------------------------------------------------------------- #
# Static frontend
# --------------------------------------------------------------------------- #
@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
