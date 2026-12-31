/* Multi-Agent Research UI — vanilla JS.
   Talks to the FastAPI backend in server.py:
     POST /api/research/stream  (SSE-style events: stage / score / info / done / error)
     GET  /api/health
   The final "done" payload carries the answer, references, critic history,
   and the full Markdown report used by the Download .md button. */

"use strict";

const $ = (id) => document.getElementById(id);

const els = {
  form: $("research-form"),
  panel: $("input-panel"),
  question: $("question"),
  submitBtn: $("submit-btn"),
  advancedToggle: $("advanced-toggle"),
  advancedPanel: $("advanced-panel"),
  examples: $("examples"),
  progress: $("progress"),
  progressDetail: $("progress-detail"),
  skeleton: $("skeleton"),
  errorCard: $("error-card"),
  errorText: $("error-text"),
  resultCard: $("result-card"),
  answer: $("answer"),
  scoreChip: $("score-chip"),
  downloadBtn: $("download-btn"),
  referencesSection: $("references-section"),
  references: $("references"),
  criticSection: $("critic-section"),
  critiqueTable: $("critique-table"),
  health: $("health"),
  healthText: $("health-text"),
  healthDot: $("health-dot"),
};

const settingsEls = {
  threshold: $("threshold"),
  maxRounds: $("max-rounds"),
  numResults: $("num-results"),
};
const settingOutputs = {
  threshold: $("threshold-value"),
  maxRounds: $("max-rounds-value"),
  numResults: $("num-results-value"),
};

const STAGE_ORDER = ["search", "reader", "writer", "critic"];
let currentResult = null;
let running = false;

/* ---------------- Settings (sliders + localStorage) ---------------- */
function readSettings() {
  return {
    threshold: parseFloat(settingsEls.threshold.value),
    maxRounds: parseInt(settingsEls.maxRounds.value, 10),
    numResults: parseInt(settingsEls.numResults.value, 10),
  };
}

function describeSettings() {
  settingOutputs.threshold.textContent = `${parseFloat(settingsEls.threshold.value).toFixed(1)} / 10`;
  settingOutputs.maxRounds.textContent = settingsEls.maxRounds.value;
  settingOutputs.numResults.textContent = settingsEls.numResults.value;
}

function saveSettings() {
  try {
    localStorage.setItem("research-ui-settings", JSON.stringify(readSettings()));
  } catch (_) { /* storage unavailable (private mode) — settings just won't persist */ }
}

function loadSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem("research-ui-settings") || "null");
    if (!saved) return;
    if (Number.isFinite(saved.threshold)) settingsEls.threshold.value = saved.threshold;
    if (Number.isFinite(saved.maxRounds)) settingsEls.maxRounds.value = saved.maxRounds;
    if (Number.isFinite(saved.numResults)) settingsEls.numResults.value = saved.numResults;
  } catch (_) { /* ignore malformed stored settings */ }
  describeSettings();
}

Object.values(settingsEls).forEach((input) => {
  input.addEventListener("input", () => { describeSettings(); saveSettings(); });
});
loadSettings();

els.advancedToggle.addEventListener("click", () => {
  const open = els.advancedPanel.hidden;
  els.advancedPanel.hidden = !open;
  els.advancedToggle.setAttribute("aria-expanded", String(open));
});

/* ---------------- Input behaviour ---------------- */
function autoResize() {
  els.question.style.height = "auto";
  els.question.style.height = `${Math.min(els.question.scrollHeight, 180)}px`;
}
els.question.addEventListener("input", autoResize);
els.question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    els.form.requestSubmit();
  }
});

els.examples.addEventListener("click", (event) => {
  const chip = event.target.closest(".chip");
  if (!chip) return;
  els.question.value = chip.textContent.trim();
  autoResize();
  els.question.focus();
});

/* ---------------- Health check ---------------- */
async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    if (data.ok) {
      els.health.classList.add("ok");
      els.healthText.textContent = "";
    } else {
      els.health.classList.add("bad");
      els.healthText.textContent = `Missing ${data.missing.join(", ")}`;
    }
  } catch (_) {
    els.health.classList.add("bad");
    els.healthText.textContent = "Backend unreachable";
  }
}

/* ---------------- Pipeline stepper UI ---------------- */
function stageEl(name) {
  return document.querySelector(`.stage[data-stage="${name}"]`);
}

function setStage(name, status, meta) {
  const el = stageEl(name);
  if (!el) return;
  el.classList.remove("active", "done");
  if (status) el.classList.add(status);
  if (meta !== undefined) el.querySelector(".stage-meta").textContent = meta;
}

function resetStages() {
  STAGE_ORDER.forEach((name) => setStage(name, "", ""));
}

function onStageEvent(event) {
  const { stage, status, round } = event;
  if (status === "active") {
    if (stage === "writer" && round > 1) setStage("critic", "", ""); // new revision round
    // Everything before the active stage is done (except across a revision loop).
    const idx = STAGE_ORDER.indexOf(stage);
    STAGE_ORDER.slice(0, idx).forEach((s) => {
      if (stageEl(s) && !stageEl(s).classList.contains("done")) setStage(s, "done");
    });
    setStage(stage, "active", round ? `· round ${round}` : "");
  } else if (status === "done") {
    setStage(stage, "done", stageEl(stage).querySelector(".stage-meta").textContent || "");
  }
  if (event.message) els.progressDetail.textContent = event.message;
}

function onScoreEvent(event) {
  const meta = `${Number(event.score).toFixed(1)}/10`;
  setStage("critic", "done", meta);
  els.progressDetail.textContent =
    `Critic scored round ${event.round}: ${meta}` + (event.message ? ` — ${event.message}` : "");
}

/* ---------------- Rendering ---------------- */
function renderMarkdownInto(el, markdown) {
  if (window.marked && window.DOMPurify) {
    el.innerHTML = window.DOMPurify.sanitize(window.marked.parse(markdown));
  } else {
    // CDN unreachable: show the raw Markdown rather than nothing.
    const pre = document.createElement("pre");
    pre.style.whiteSpace = "pre-wrap";
    pre.textContent = markdown;
    el.replaceChildren(pre);
  }
}

function renderReferences(references) {
  if (!references || references.length === 0) {
    els.referencesSection.hidden = true;
    return;
  }
  els.references.replaceChildren();
  references.forEach((ref) => {
    const li = document.createElement("li");
    const a = document.createElement("a");
    a.href = ref.url;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    a.textContent = ref.title || ref.url;
    li.appendChild(a);
    els.references.appendChild(li);
  });
  els.referencesSection.hidden = false;
}

function renderCritiques(critiques) {
  if (!critiques || critiques.length === 0) {
    els.criticSection.hidden = true;
    return;
  }
  const fmt = (n) => Number(n).toFixed(1);
  const rows = critiques
    .map((c, i) => {
      const cls = c.overall_score >= 8 ? "score-pass" : "score-revise";
      return (
        `<tr><td>Round ${i + 1}</td>` +
        `<td class="${cls}">${fmt(c.overall_score)}</td>` +
        `<td>${fmt(c.accuracy)}</td><td>${fmt(c.completeness)}</td>` +
        `<td>${fmt(c.citation_quality)}</td><td>${fmt(c.clarity)}</td></tr>`
      );
    })
    .join("");
  els.critiqueTable.innerHTML =
    "<table><thead><tr><th>Round</th><th>Overall</th><th>Accuracy</th>" +
    "<th>Completeness</th><th>Citations</th><th>Clarity</th></tr></thead>" +
    `<tbody>${rows}</tbody></table>`;
  els.criticSection.hidden = false;
}

function renderResult(result) {
  currentResult = result;
  renderMarkdownInto(els.answer, result.answer || "");
  renderReferences(result.references);
  renderCritiques(result.critiques);

  const score = result.final_score;
  if (score !== null && score !== undefined) {
    els.scoreChip.textContent = `Critic ${Number(score).toFixed(1)}/10 · ${result.rounds} round${result.rounds === 1 ? "" : "s"}`;
    els.scoreChip.className = `score-chip ${score >= 8 ? "pass" : "revise"}`;
    els.scoreChip.hidden = false;
  } else {
    els.scoreChip.hidden = true;
  }
  els.resultCard.hidden = false;
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  els.resultCard.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
}

/* ---------------- Download .md ---------------- */
function slugify(text) {
  const slug = text.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
  return (slug || "research").slice(0, 60);
}

els.downloadBtn.addEventListener("click", () => {
  if (!currentResult) return;
  const date = new Date().toISOString().slice(0, 10);
  const blob = new Blob([currentResult.markdown], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${slugify(currentResult.question)}-${date}.md`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
});

/* ---------------- Run lifecycle ---------------- */
function showError(message) {
  els.errorText.textContent = message;
  els.errorCard.hidden = false;
}

function setRunning(value) {
  running = value;
  els.submitBtn.disabled = value;
  els.submitBtn.classList.toggle("running", value);
  els.question.disabled = value;
}

async function runResearch(question) {
  const settings = readSettings();
  const response = await fetch("/api/research/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ question, ...settings }),
  });

  if (!response.ok) {
    let detail = `Backend returned HTTP ${response.status}.`;
    try {
      const data = await response.json();
      if (data && data.detail) detail = data.detail;
    } catch (_) { /* non-JSON error body */ }
    throw new Error(detail);
  }
  if (!response.body) throw new Error("This browser does not support streamed responses.");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let sep;
    while ((sep = buffer.indexOf("\n\n")) !== -1) {
      const rawEvent = buffer.slice(0, sep);
      buffer = buffer.slice(sep + 2);
      const dataLine = rawEvent.split("\n").find((l) => l.startsWith("data:"));
      if (!dataLine) continue;
      let event;
      try { event = JSON.parse(dataLine.slice(5).trim()); } catch (_) { continue; }

      if (event.type === "stage") onStageEvent(event);
      else if (event.type === "score") onScoreEvent(event);
      else if (event.type === "info") els.progressDetail.textContent = event.message;
      else if (event.type === "done") {
        STAGE_ORDER.forEach((s) => {
          if (s !== "critic") setStage(s, "done");
        });
        setStage("critic", "done", stageEl("critic").querySelector(".stage-meta").textContent);
        els.progressDetail.textContent = "Done.";
        renderResult(event.result);
      } else if (event.type === "error") {
        throw new Error(event.message || "The research run failed.");
      }
    }
  }
}

els.form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (running) return;
  const question = els.question.value.trim();
  if (!question) {
    els.panel.classList.remove("shake");
    void els.panel.offsetWidth; // restart the animation
    els.panel.classList.add("shake");
    els.question.focus();
    return;
  }

  currentResult = null;
  els.errorCard.hidden = true;
  els.resultCard.hidden = true;
  resetStages();
  els.progress.hidden = false;
  els.skeleton.hidden = false;
  els.progressDetail.textContent = "Starting…";
  els.examples.style.display = "none";
  setRunning(true);

  try {
    await runResearch(question);
  } catch (err) {
    const message = err instanceof TypeError
      ? "Could not reach the backend. Start it with: .\\.venv\\Scripts\\python.exe -m uvicorn server:app --port 8000"
      : err.message;
    showError(message);
    els.progressDetail.textContent = "";
  } finally {
    setRunning(false);
    els.skeleton.hidden = true;
    els.examples.style.display = "";
  }
});

/* ---------------- Init ---------------- */
autoResize();
checkHealth();
els.question.focus();
