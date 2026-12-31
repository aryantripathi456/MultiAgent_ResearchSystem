"""The two tools: web search (Tavily) and web scraping (BeautifulSoup4).

Each tool has a plain, directly-testable function (`search_web`, `scrape_page`)
plus a LangChain `@tool` wrapper (`web_search`, `scrape_url`) that returns a
JSON string for the agents. Tool failures are reported as data, not raised
into the agent loop, so an agent can recover or move on.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional

import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool

from .schemas import ScrapedPage, Source

MAX_SCRAPE_CHARS = 6000
_USER_AGENT = "Mozilla/5.0 (compatible; MultiAgentResearchSystem/0.1)"


# --------------------------------------------------------------------------- #
# Web search (Tavily)
# --------------------------------------------------------------------------- #
def search_web(
    query: str,
    max_results: int = 5,
    api_key: Optional[str] = None,
    client: Any = None,
) -> list[Source]:
    """Search the web with Tavily and return structured sources.

    `client` can be injected in tests (anything with a `.search(**kwargs)`
    method returning {"results": [...]}).
    """
    if client is None:
        key = api_key or os.getenv("TAVILY_API_KEY", "")
        if not key:
            raise RuntimeError(
                "TAVILY_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        from tavily import TavilyClient

        client = TavilyClient(api_key=key)

    response = client.search(query=query, max_results=max_results, search_depth="advanced")
    results = response.get("results", []) if isinstance(response, dict) else []
    sources: list[Source] = []
    for item in results:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        sources.append(
            Source(
                url=str(item["url"]),
                title=str(item.get("title", "")),
                snippet=str(item.get("content", "")),
                score=item.get("score"),
            )
        )
    return sources


@tool("web_search")
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web for current information. Returns a JSON list of
    {title, url, snippet, score} objects. Use this to find pages about a topic."""
    try:
        sources = search_web(query=query, max_results=max_results)
    except Exception as exc:
        return json.dumps([{"error": str(exc)}])
    return json.dumps([s.model_dump() for s in sources], indent=2)


# --------------------------------------------------------------------------- #
# Web scraping (BeautifulSoup4)
# --------------------------------------------------------------------------- #
def _extract_text(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "form", "svg"]):
        tag.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    text = root.get_text("\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return title, text[:MAX_SCRAPE_CHARS]


def scrape_page(url: str, timeout: int = 15) -> ScrapedPage:
    """Fetch one URL and extract clean text. Never raises for ordinary
    fetch/parse failures — the error is recorded on the returned page."""
    if not url.startswith(("http://", "https://")):
        return ScrapedPage(url=url, error=f"Unsupported URL (need http/https): {url}")
    try:
        response = requests.get(url, headers={"User-Agent": _USER_AGENT}, timeout=timeout)
        response.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        return ScrapedPage(url=url, error=f"Fetch failed for {url}: {exc}")
    try:
        title, text = _extract_text(response.text or "")
    except Exception as exc:  # noqa: BLE001
        return ScrapedPage(url=url, error=f"Parse failed for {url}: {exc}")
    if not text:
        return ScrapedPage(url=url, title=title, error=f"No readable text found at {url}")
    return ScrapedPage(url=url, title=title, content=text)


@tool("scrape_url")
def scrape_url(url: str) -> str:
    """Fetch a single web page and return its readable text as JSON
    {url, title, content} (or {url, error} if it could not be read)."""
    page = scrape_page(url)
    return json.dumps(page.model_dump(), indent=2)
