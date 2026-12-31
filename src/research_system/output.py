"""Render a ResearchResult as a Markdown report (answer + references + critique history)."""

from __future__ import annotations

from pathlib import Path

from .orchestrator import ResearchResult


def render_report(result: ResearchResult) -> str:
    lines: list[str] = [
        f"# Research Report: {result.question}",
        "",
        result.answer.strip(),
        "",
        "---",
        "",
        "## References",
        "",
    ]
    for i, page in enumerate(result.pages, start=1):
        title = page.title or page.url
        lines.append(f"{i}. [{title}]({page.url})")

    lines += ["", "## Critic History", ""]
    if result.critiques:
        lines.append("| Round | Overall | Accuracy | Completeness | Citations | Clarity |")
        lines.append("|-------|---------|----------|--------------|-----------|---------|")
        for i, c in enumerate(result.critiques, start=1):
            lines.append(
                f"| {i} | {c.overall_score:.1f} | {c.accuracy:.1f} | "
                f"{c.completeness:.1f} | {c.citation_quality:.1f} | {c.clarity:.1f} |"
            )
        lines.append("")
        for i, c in enumerate(result.critiques, start=1):
            lines.append(f"### Round {i} critique — {c.overall_score:.1f}/10")
            lines.append("")
            if c.summary:
                lines.append(c.summary)
                lines.append("")
            if c.issues:
                lines.append("Issues:")
                lines.extend(f"- {issue}" for issue in c.issues)
                lines.append("")
            if c.suggestions:
                lines.append("Suggestions:")
                lines.extend(f"- {s}" for s in c.suggestions)
                lines.append("")
    else:
        lines.append("No critic rounds were run.")
    return "\n".join(lines).rstrip() + "\n"


def save_report(result: ResearchResult, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_report(result), encoding="utf-8")
    return out
