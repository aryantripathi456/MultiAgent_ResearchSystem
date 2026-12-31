# Multi-Agent Research System

A small research pipeline built with **LangChain**:

- **Search Agent** — a tool-calling LLM agent whose only tool is `web_search` (Tavily). It turns your question into search queries and returns candidate URLs.
- **Reader Agent** — a tool-calling LLM agent whose only tool is `scrape_url` (BeautifulSoup4). It picks the most relevant pages and returns their extracted text.
- **Writer Chain** — a fixed LCEL pipeline (`prompt | LLM | parser`) that drafts a cited, grounded answer from the scraped sources.
- **Critic Chain** — a second LCEL pipeline that scores each draft (accuracy, completeness, citation quality, clarity) with structured output.

The Writer/Critic pair runs in a revision loop: the draft is sent back for rewriting with the critic's feedback until it scores **≥ 8/10** or **3 rounds** are exhausted. The final answer is saved as a Markdown report with references and a critic-history appendix.

Orchestration is a plain Python loop — no LangGraph.

## Setup

Requires Python 3.11+.

```bash
pip install -r requirements.txt
cp .env.example .env   # then add your GROQ_API_KEY and TAVILY_API_KEY
```

On this Windows machine a ready-made virtual environment already exists in
`.venv` (created and verified during setup). Use it directly, e.g.
`.\.venv\Scripts\python.exe main.py "..."`, or activate it first with
`.\.venv\Scripts\Activate.ps1` — otherwise `python` may pick up a different
interpreter without the dependencies installed. To rebuild it:
`py -3.14 -m venv .venv` then `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

Get keys from [console.groq.com](https://console.groq.com) and [tavily.com](https://tavily.com).

Model choices (fast `llama-3.1-8b-instant` for the agents, stronger `llama-3.3-70b-versatile` for the chains) can be overridden with `GROQ_AGENT_MODEL` / `GROQ_CHAIN_MODEL` in `.env`.

## Web UI

A modern, minimal, dark-themed interface (plain HTML/CSS/JS in `web/`, served by a
small FastAPI backend in `server.py`):

```bash
.\.venv\Scripts\python.exe -m uvicorn server:app --port 8000
# then open http://localhost:8000
```

Ask a question in the rounded input box and press Enter (or the arrow button).
You’ll see live progress through the four stages — Search → Read → Write →
Critique — including each critic round’s score. The finished answer renders as
formatted Markdown with references and a critic-history table, and
**Download .md** saves the same report the CLI produces. The “Advanced”
toggle exposes the acceptance threshold, max revision rounds, and page count
(the CLI flags below), persisted in your browser.

API keys stay server-side: the browser only talks to `POST /api/research/stream`
(server-sent progress events) and `GET /api/health`. Markdown is rendered with
marked.js and sanitized with DOMPurify via CDN.

## Usage (CLI)

```bash
python main.py "What are the latest developments in fusion energy?"
```

Options:

| Flag | Default | Meaning |
|------|---------|---------|
| `--output` | `outputs/report.md` | Where to save the Markdown report |
| `--max-rounds` | `3` | Maximum Writer/Critic rounds |
| `--threshold` | `8.0` | Critic score required to accept a draft |
| `--num-results` | `5` | Search results / pages read |

Example output (`outputs/report.md`) contains the final cited answer, a References list (only pages actually scraped), and per-round critic scores/issues/suggestions.

## How it works

```
question
  → Search Agent  (web_search tool)      → candidate URLs
  → Reader Agent  (scrape_url tool)      → extracted page text
  → Writer Chain  (draft, [n] citations) → draft
  → Critic Chain  (structured scoring)   → critique
      score ≥ threshold → done
      score < threshold → Writer revises with critique (up to max_rounds)
  → Markdown report
```

Both agents are prompted to reply in strict JSON; if an agent's reply can't be parsed, the runner falls back to calling the underlying tool function directly, so the system degrades to a plain tool pipeline instead of crashing.

Scraped pages are truncated to ~6,000 characters to stay within model context, and scripts/navs/footers are stripped before extraction. JavaScript-heavy pages that need rendering won't scrape well with BeautifulSoup — swap `scrape_page` in `src/research_system/tools.py` for Playwright/Firecrawl if you need that.

## Project layout

```
main.py                              # CLI
server.py                            # FastAPI backend for the Web UI
web/                                 # Web UI: index.html, styles.css, app.js
src/research_system/
  config.py                          # env-based settings (models, threshold, rounds)
  llm.py                             # Groq LLM factory
  tools.py                           # web_search (Tavily) + scrape_url (BS4)
  schemas.py                         # Source, ScrapedPage, Critique
  agents.py                          # Search Agent + Reader Agent (+ JSON fallbacks)
  chains.py                          # Writer Chain + Critic Chain (LCEL)
  orchestrator.py                    # Search → Reader → Writer⇄Critic loop
  output.py                          # Markdown report rendering
tests/                               # unit tests with fakes/mocks (no API keys)
```

## Tests

```bash
python -m pytest tests/ -q
```

The tests cover tool parsing/extraction, agent JSON parsing and fallbacks, and the full Writer⇄Critic loop (revision-until-threshold, max-rounds cap, report rendering) using fake chains — no API keys required.

## Live run

With real keys in `.env`, `python main.py "..."` runs the full pipeline against Groq + Tavily and prints each stage, per-round scores, and the final answer.
