"""The two agents, each restricted to a single tool:

- Search Agent: tool = web_search. Turns a question into candidate URLs.
- Reader Agent: tool = scrape_url. Turns candidate URLs into extracted text.

Both are classic LangChain tool-calling agents. Because agent output is free
text, each agent is prompted to reply with strict JSON, and each `run_*`
helper falls back to calling the underlying tool function directly if the
agent's output can't be parsed — so a disobedient agent degrades the system
to a plain tool pipeline instead of crashing it.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from .schemas import ScrapedPage, Source
from .tools import scrape_page, scrape_url, search_web, web_search

# LangChain moved the classic agents/prompts APIs between 0.3.x and 1.x
# (langchain_classic). Support both import locations.
try:  # LangChain >= 1.0
    from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
    from langchain_classic.prompts import ChatPromptTemplate, MessagesPlaceholder
except ImportError:  # LangChain 0.3.x
    from langchain.agents import AgentExecutor, create_tool_calling_agent
    from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder


# --------------------------------------------------------------------------- #
# JSON extraction / parsing helpers (agent output is free text)
# --------------------------------------------------------------------------- #
def extract_json(text: str) -> Any:
    """Best-effort extraction of a JSON value from an LLM reply."""
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", text)
    start = min(
        (i for i in (cleaned.find("["), cleaned.find("{")) if i != -1),
        default=-1,
    )
    if start == -1:
        return None
    end_char = "]" if cleaned[start] == "[" else "}"
    end = cleaned.rfind(end_char)
    if end == -1 or end < start:
        return None
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None


def parse_sources(output: str, max_results: int = 5) -> list[Source]:
    data = extract_json(output)
    if isinstance(data, dict):
        data = data.get("sources") or data.get("results") or [data]
    if not isinstance(data, list):
        return []
    sources: list[Source] = []
    seen: set[str] = set()
    for item in data:
        if isinstance(item, str):
            item = {"url": item}
        if not isinstance(item, dict) or not item.get("url"):
            continue
        url = str(item["url"])
        if url in seen:
            continue
        seen.add(url)
        sources.append(
            Source(
                url=url,
                title=str(item.get("title", "")),
                snippet=str(item.get("snippet") or item.get("content", "")),
                score=item.get("score"),
            )
        )
    return sources[:max_results]


def parse_scraped_pages(output: str, max_pages: int = 5) -> list[ScrapedPage]:
    data = extract_json(output)
    if isinstance(data, dict):
        data = data.get("pages") or [data]
    if not isinstance(data, list):
        return []
    pages: list[ScrapedPage] = []
    seen: set[str] = set()
    for item in data:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        url = str(item["url"])
        if url in seen:
            continue
        seen.add(url)
        pages.append(
            ScrapedPage(
                url=url,
                title=str(item.get("title", "")),
                content=str(item.get("content") or item.get("text", "")),
                error=item.get("error"),
            )
        )
    return pages[:max_pages]


# --------------------------------------------------------------------------- #
# Agent construction
# --------------------------------------------------------------------------- #
_SEARCH_SYSTEM = (
    "You are a Search Agent for a research system. Your only tool is web_search.\n"
    "Break the user's research question into 2-3 distinct web searches and run them all.\n"
    "Then reply with ONLY a JSON array (no prose, no markdown fences) of the most "
    "relevant results, each {{\"title\": ..., \"url\": ..., \"snippet\": ...}} — at most {max_results} items. "
    "Copy URLs exactly as returned by the tool; never invent a URL."
)

_READER_SYSTEM = (
    "You are a Reader Agent for a research system. Your only tool is scrape_url.\n"
    "You will be given candidate URLs with titles/snippets. Judge which are most "
    "relevant to the research question, call scrape_url on each of up to {max_pages} "
    "of them, then reply with ONLY a JSON array (no prose, no markdown fences) of "
    "{{\"url\": ..., \"title\": ..., \"content\": ...}} objects copied from the tool outputs. "
    "Never invent page content; if a page failed to load, use {{\"url\": ..., \"error\": ...}}."
)


def _build_agent(llm: Any, tools: list, system_prompt: str) -> AgentExecutor:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,
        max_iterations=8,
        handle_parsing_errors=True,
    )


def build_search_agent(llm: Any, max_results: int = 5) -> AgentExecutor:
    return _build_agent(
        llm, [web_search], _SEARCH_SYSTEM.format(max_results=max_results)
    )


def build_reader_agent(llm: Any, max_pages: int = 5) -> AgentExecutor:
    return _build_agent(
        llm, [scrape_url], _READER_SYSTEM.format(max_pages=max_pages)
    )


# --------------------------------------------------------------------------- #
# Agent runners (with deterministic fallbacks)
# --------------------------------------------------------------------------- #
def _agent_output(agent: Any, user_input: str) -> str:
    result = agent.invoke({"input": user_input})
    if isinstance(result, dict):
        return str(result.get("output", ""))
    return str(result)


def run_search_agent(
    agent: Any, question: str, max_results: int = 5
) -> list[Source]:
    """Ask the Search Agent for candidate sources; fall back to a direct search."""
    instruction = (
        f"Research question: {question}\n"
        f"Run web searches and return up to {max_results} of the most relevant "
        "results as a JSON array."
    )
    try:
        sources = parse_sources(_agent_output(agent, instruction), max_results)
    except Exception:  # noqa: BLE001 - degrade to the plain tool
        sources = []
    if sources:
        return sources
    return search_web(query=question, max_results=max_results)


def run_reader_agent(
    agent: Any, question: str, candidates: list[Source], max_pages: int = 5
) -> list[ScrapedPage]:
    """Ask the Reader Agent to scrape the best candidates; fall back to scraping directly."""
    listing = "\n".join(
        f"- {s.url} | {s.title} | {s.snippet[:200]}" for s in candidates
    )
    instruction = (
        f"Research question: {question}\n\nCandidate pages:\n{listing}\n\n"
        f"Scrape up to {max_pages} of the most relevant pages and return "
        "their contents as a JSON array."
    )
    pages: list[ScrapedPage] = []
    try:
        pages = parse_scraped_pages(_agent_output(agent, instruction), max_pages)
    except Exception:  # noqa: BLE001
        pages = []
    pages = [p for p in pages if p.ok]
    if pages:
        return pages
    # Deterministic fallback: scrape the top candidates ourselves.
    titles = {s.url: s.title for s in candidates}
    fallback: list[ScrapedPage] = []
    for source in candidates[:max_pages]:
        page = scrape_page(source.url)
        if page.ok and not page.title:
            page.title = titles.get(source.url, "")
        fallback.append(page)
    return fallback


__all__ = [
    "build_search_agent",
    "build_reader_agent",
    "run_search_agent",
    "run_reader_agent",
    "extract_json",
    "parse_sources",
    "parse_scraped_pages",
]
