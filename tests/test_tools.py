"""Unit tests for the Tavily search and BeautifulSoup scrape tool functions."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from research_system import tools  # noqa: E402
from research_system.schemas import Source  # noqa: E402


class FakeTavilyClient:
    def search(self, query, max_results, search_depth):
        return {
            "results": [
                {"url": "https://example.com/a", "title": "A", "content": "alpha", "score": 0.9},
                {"url": "https://example.com/b", "title": "B", "content": "beta", "score": 0.7},
                {"title": "missing url is skipped"},
            ]
        }


def test_search_web_parses_results():
    sources = tools.search_web("anything", client=FakeTavilyClient())
    assert sources == [
        Source(url="https://example.com/a", title="A", snippet="alpha", score=0.9),
        Source(url="https://example.com/b", title="B", snippet="beta", score=0.7),
    ]


def test_search_web_requires_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    try:
        tools.search_web("anything")
    except RuntimeError as exc:
        assert "TAVILY_API_KEY" in str(exc)
    else:
        raise AssertionError("expected RuntimeError without a Tavily key")


class FakeResponse:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


HTML = """
<html><head><title>Example Title</title></head><body>
<nav>menu links</nav><script>track()</script>
<article><h1>Heading</h1><p>First paragraph.</p><p>Second paragraph.</p></article>
<footer>copyright</footer>
</body></html>
"""


def test_scrape_page_extracts_article_text(monkeypatch):
    monkeypatch.setattr(tools.requests, "get", lambda url, **kw: FakeResponse(HTML))
    page = tools.scrape_page("https://example.com/page")
    assert page.ok
    assert page.title == "Example Title"
    assert "First paragraph." in page.content
    assert "Second paragraph." in page.content
    assert "menu links" not in page.content
    assert "track()" not in page.content


def test_scrape_page_rejects_non_http():
    page = tools.scrape_page("ftp://example.com/file")
    assert not page.ok and page.error


def test_scrape_page_records_fetch_failure(monkeypatch):
    def boom(url, **kw):
        raise ConnectionError("down")

    monkeypatch.setattr(tools.requests, "get", boom)
    page = tools.scrape_page("https://example.com/down")
    assert not page.ok and "Fetch failed" in page.error
