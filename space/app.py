"""Hugging Face Space & Local Workbench UI for biomed-proof.

Minimal editorial paper-and-ink interface (inspired by academic proof sheets & Swiss typography).
Supports BOTH selectable Hugging Face backends (ZeroGPU on-Space & HF OAuth Inference Providers),
plus Local Ollama/vLLM and Instant Deterministic + PubMed/CrossRef mode.
"""

from __future__ import annotations

import html
import inspect
import os
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

# Allow running directly as `python space/app.py` or as root `app.py` on Hugging Face Spaces
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import gradio as gr

from biomed_proof.audit.orchestrator import (
    ZeroGPUTransformersRunner,
    finalize_audit_report,
    run_full_audit,
    run_llm_passes,
)
from biomed_proof.checks.citations_api import verify_references_online
from biomed_proof.checks.deterministic import run_deterministic_findings
from biomed_proof.audit.reporter import (
    export_annotated_docx,
    export_annotated_pdf,
    export_csv,
    export_markdown,
)
from biomed_proof.ingest.pipeline import prepare_document
from biomed_proof.models import AuditReport, DocumentMode, FindingCategory, ModelConfig

_OAUTH_ENABLED = bool(
    os.environ.get("SPACE_ID")
    or os.environ.get("HF_TOKEN")
    or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
)

try:
    import spaces  # type: ignore

    # Default ZeroGPU `large` (48GB VRAM) applies a ~1.5x quota multiplier, so duration=90s
    # requests ~135s effective quota — staying within anonymous visitors' 180s/day allowance
    # while signed-in HF Pro users get ~25 min/day.
    gpu_audit_decorator = spaces.GPU(duration=90)
except Exception:
    def gpu_audit_decorator(fn):  # type: ignore
        return fn


@gpu_audit_decorator
def _run_zerogpu_vlm_passes(
    bundle_json: str,
    citation_verifications_json: str,
    model_id: str,
) -> str:
    """Run ONLY GPU VLM passes inside one 120s ZeroGPU session (all CPU/network work happens outside)."""
    import json
    from biomed_proof.models import CitationVerification, DocumentBundle

    try:
        bundle = DocumentBundle.model_validate_json(bundle_json)
        cit_verifs = [CitationVerification.model_validate(c) for c in json.loads(citation_verifications_json)]
        cfg = ModelConfig(backend="zerogpu", model_id=model_id, supports_vision=True)
        runner = ZeroGPUTransformersRunner(cfg)
        llm_findings = run_llm_passes(
            bundle,
            cfg,
            cit_verifs,
            runner,
            max_seconds=78.0,
        )
        return json.dumps([f.model_dump(mode="json") for f in llm_findings])
    except Exception as exc:
        traceback.print_exc()
        raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc


class ZeroGPUSpaceRunner:
    """ZeroGPU session wrapper: keeps weight downloads, Pass 0, CrossRef/PubMed, and Pass 5 on CPU."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    def run(self, bundle: Any, verify_refs: bool, progress_cb: Any = None) -> AuditReport:
        import json
        from biomed_proof.models import Finding

        if progress_cb:
            progress_cb(0.22, desc="Running rule-based checks & reference verification on CPU...")
        all_findings = run_deterministic_findings(bundle)
        citation_verifications = []
        if verify_refs and bundle.references:
            citation_verifications, api_findings = verify_references_online(bundle.references, max_refs=140)
            all_findings.extend(api_findings)

        # Pre-download model weights to local disk on CPU so ZeroGPU quota is never spent downloading
        if progress_cb:
            progress_cb(0.32, desc=f"Ensuring open-source model weights are cached ({self.config.model_id})...")
        try:
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id=self.config.model_id)
        except Exception:
            pass

        if progress_cb:
            progress_cb(0.45, desc=f"Running private on-Space GPU review ({self.config.model_id})...")
        cit_json = json.dumps([c.model_dump(mode="json") for c in citation_verifications])
        raw_llm = _run_zerogpu_vlm_passes(bundle.model_dump_json(), cit_json, self.config.model_id)
        all_findings.extend(Finding.model_validate(item) for item in json.loads(raw_llm))

        if progress_cb:
            progress_cb(0.84, desc="Grounding line numbers & filtering existing author marks...")
        return finalize_audit_report(
            bundle,
            self.config,
            all_findings,
            citation_verifications,
            verify_citations_online=verify_refs,
        )


ZEROGPU_MODELS = [
    "Qwen/Qwen3-VL-8B-Instruct",
    "Qwen/Qwen3.5-9B",
    "thinkingmachines/Inkling-2-Mini",
    "google/gemma-4-26b-a4b-it",
    "Qwen/Qwen3.5-27B",
    "OpenGVLab/InternVL3_5-8B",
    "google/gemma-4-31b-it",
]

HF_INFERENCE_MODELS = [
    "thinkingmachines/Inkling-2-Small",
    "zai-org/GLM-5.3-Flash",
    "Qwen/Qwen3.5-397B-A17B",
    "Qwen/Qwen3-VL-235B-A22B-Instruct",
    "OpenGVLab/InternVL3_5-241B-A28B",
    "thinkingmachines/Inkling-2-Mini",
    "zai-org/GLM-5.3",
]

HF_PROVIDER_CHOICES = [
    ("Nebius (EU · zero retention)", "nebius"),
    ("Fireworks AI (zero retention)", "fireworks-ai"),
    ("DeepInfra (zero retention)", "deepinfra"),
    ("Together AI (zero retention)", "together"),
    ("Auto (HF router)", ""),
]

LOCAL_MODELS = [
    "qwen3.5:27b",
    "gemma4:26b",
]

MODE_DEEP = "Deep review (Sign in with HF)"
MODE_PRIVATE = "Private on-Space (no sign-in)"
MODE_QUICK = "Quick checks only (no AI)"
MODE_LOCAL = "Custom / local lab server"

BACKEND_CHOICES = [
    MODE_DEEP,
    MODE_PRIVATE,
    MODE_QUICK,
    MODE_LOCAL,
]

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
  --paper: #faf9f6;
  --sheet: #ffffff;
  --ink: #18181b;
  --ink-soft: #52525b;
  --ink-faint: #71717a;
  --rule: #e4e2dc;
  --rule-strong: #d4d1c9;
  --proof-red: #b91c1c;
}

body, .gradio-container {
  background: var(--paper) !important;
  color: var(--ink) !important;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.gradio-container {
  box-sizing: border-box !important;
  width: 100% !important;
  min-width: 0 !important;
  max-width: 1320px !important;
  margin: 0 auto !important;
  /* side padding scales down on phones so the page never scrolls sideways */
  padding: 20px clamp(0px, 2vw, 28px) 56px clamp(0px, 2vw, 28px) !important;
}
.gradio-container .main {
  padding-left: clamp(8px, 2.2vw, 32px) !important;
  padding-right: clamp(8px, 2.2vw, 32px) !important;
}

/* Remove Gradio's default noisy chrome & shadows */
.gradio-container .block,
.gradio-container .form,
.gradio-container .panel {
  box-shadow: none !important;
}

/* Raw HTML blocks sit flush on the page grid (Gradio insets them ~12px by default,
   which knocks the masthead, kickers and notes out of line with the controls) */
.bp-flush,
.bp-flush .html-container {
  padding: 0 !important;
}

/* Top install & privacy strip — understated editorial bar */
.bp-top-strip {
  background: #f4f3ef;
  border: 1px solid var(--rule);
  border-radius: 6px;
  padding: 12px 16px 13px 16px;
  margin-bottom: 4px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.bp-install-row {
  display: flex;
  flex-direction: column;
  align-items: stretch;
  gap: 6px;
}
.bp-install-label {
  font-size: 0.82rem;
  color: var(--ink);
  font-weight: 500;
}
.bp-copy-wrap {
  display: flex;
  align-items: center;
  gap: 10px;
  background: var(--sheet);
  border: 1px solid var(--rule-strong);
  border-radius: 5px;
  padding: 6px 8px 6px 12px;
}
.bp-copy-cmd {
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-size: 0.77rem;
  color: var(--ink);
  white-space: normal;
  overflow-wrap: anywhere;
  line-height: 1.5;
  flex: 1;
  min-width: 0;
  user-select: all;
}
.bp-copy-btn {
  font-family: 'Inter', sans-serif;
  font-size: 0.75rem;
  font-weight: 500;
  color: var(--ink);
  background: #f4f3ef;
  border: 1px solid var(--rule-strong);
  border-radius: 4px;
  padding: 4px 10px;
  cursor: pointer;
  white-space: nowrap;
  transition: background 120ms ease;
}
.bp-copy-btn:hover {
  background: #e9e6de;
}
.bp-oss-line {
  font-size: 0.81rem;
  line-height: 1.45;
  color: var(--ink-soft);
  margin: 0;
}
.bp-oss-line strong {
  color: var(--ink);
  font-weight: 500;
}

/* Editorial Masthead — no gradient banner, no pill badges */
.bp-masthead {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  flex-wrap: wrap;
  gap: 8px 24px;
  padding: 6px 0 14px 0;
  margin-bottom: 8px;
  border-bottom: 1.5px solid var(--ink);
}
.bp-brand {
  display: flex;
  align-items: baseline;
  gap: 6px 14px;
  flex-wrap: wrap;
}
.bp-wordmark {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.65rem;
  font-weight: 500;
  letter-spacing: -0.02em;
  color: var(--ink);
  margin: 0;
  line-height: 1;
}
.bp-wordmark-dot {
  color: var(--proof-red);
}
.bp-tagline {
  font-size: 0.86rem;
  line-height: 1.4;
  color: var(--ink-soft);
  margin: 0;
}
.bp-meta-links {
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-size: 0.75rem;
  line-height: 1.5;
  color: var(--ink-faint);
  letter-spacing: 0.01em;
}
.bp-meta-links span {
  margin: 0 7px;
  color: var(--rule-strong);
}

/* Clean workbench layout */
.bp-workbench {
  gap: 32px !important;
  align-items: flex-start !important;
  margin-top: 10px;
}

.bp-rail {
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
  border-radius: 0 !important;
  gap: 12px !important;
}

.bp-sheet {
  background: var(--sheet) !important;
  border: 1px solid var(--rule) !important;
  border-radius: 6px !important;
  padding: 18px 28px 32px 28px !important;
  min-height: 560px;
  gap: 0 !important;
}

.bp-section-kicker {
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-size: 0.7rem;
  line-height: 1.4;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--ink-faint);
  margin: 0;
}
.bp-section-kicker.is-spaced {
  margin-top: 12px;
}

/* Document type: three equal segments on one line (no orphaned third option) */
.bp-seg .wrap {
  display: grid !important;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 6px !important;
}
.bp-seg .wrap label {
  position: relative;
  justify-content: center;
  min-width: 0;
  margin: 0 !important;
  padding: 7px 6px !important;
  border: 1px solid var(--rule-strong) !important;
  border-radius: 4px !important;
  font-size: 0.84rem;
}
.bp-seg .wrap label.selected {
  border-color: var(--ink) !important;
}
.bp-seg .wrap label input {
  position: absolute !important;
  opacity: 0;
  width: 1px;
  height: 1px;
  margin: 0 !important;
  pointer-events: none;
}
.bp-seg .wrap label span {
  margin-left: 0 !important;
  white-space: nowrap;
}
.bp-seg .wrap label:focus-within {
  outline: 2px solid var(--ink);
  outline-offset: 2px;
}

/* Checkbox: box stays on the first line when the label wraps */
.bp-check label {
  align-items: flex-start !important;
}
.bp-check label input[type="checkbox"] {
  flex-shrink: 0;
  margin-top: 2px;
}
.bp-check label span {
  line-height: 1.4;
}

/* Advanced settings: no box-inside-a-box */
.bp-advanced .form {
  border: none !important;
  background: transparent !important;
  gap: 12px !important;
}
.bp-advanced .form > .block {
  padding-left: 0 !important;
  padding-right: 0 !important;
  border: none !important;
}

/* Primary action: flat editorial ink button */
.bp-run-btn {
  background: var(--ink) !important;
  color: #ffffff !important;
  border: 1px solid var(--ink) !important;
  border-radius: 5px !important;
  font-size: 0.88rem !important;
  font-weight: 500 !important;
  letter-spacing: 0.01em !important;
  padding: 11px 16px !important;
  margin-top: 4px !important;
  transition: background 120ms ease !important;
}
.bp-run-btn:hover {
  background: #27272a !important;
}

/* Quiet inline privacy note */
.bp-note {
  font-size: 0.79rem;
  line-height: 1.5;
  color: var(--ink-soft);
  padding: 0;
  margin: 0;
}
.bp-note code {
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-size: 0.74rem;
  color: var(--ink);
  background: #f1efe9;
  padding: 1px 4px;
  border-radius: 3px;
}

/* Typographic metrics bar (replaces bubbly KPI boxes) */
.bp-metrics-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  gap: 10px 26px;
  padding: 2px 0 12px 0;
  margin: 0;
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-variant-numeric: tabular-nums;
}
.bp-metric {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 3px;
}
.bp-metric-num {
  font-size: 1.1rem;
  line-height: 1.15;
  font-weight: 500;
  color: var(--ink);
}
.bp-metric-num.is-err {
  color: var(--proof-red);
}
.bp-metric-lbl {
  font-size: 0.68rem;
  line-height: 1.3;
  color: var(--ink-faint);
  text-transform: uppercase;
  letter-spacing: 0.04em;
  white-space: nowrap;
}
.bp-metric-sep {
  align-self: stretch;
  width: 1px;
  background: var(--rule-strong);
}

/* Run progress gets its own strip at the top of the sheet, so the progress text
   never prints over the report or the intro copy */
.bp-status-box {
  min-height: 78px;
  margin-bottom: 14px;
  border: 1px solid var(--rule);
  border-radius: 6px;
  background: var(--paper);
}
.bp-status-box.is-error {
  min-height: 0;
  padding: 11px 14px;
  border-color: #e9c9c9;
  background: #fdf6f5;
  color: #7f1d1d;
  font-size: 0.84rem;
  line-height: 1.5;
  overflow-wrap: anywhere;
}
.bp-status-box.is-error strong {
  font-weight: 600;
  color: var(--proof-red);
}

/* Findings table: readable sans cells that wrap inside fixed column widths */
.bp-findings table,
.bp-findings td,
.bp-findings .virtual-row,
.bp-findings .body-cell {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
  font-size: 0.8rem !important;
  line-height: 1.45 !important;
}
.bp-findings th {
  font-size: 0.72rem !important;
  letter-spacing: 0.03em;
}
/* On narrow screens the whole table keeps a readable width and scrolls sideways
   instead of crushing seven columns into one-letter-wide cells */
.bp-table-scroll {
  overflow-x: auto !important;
}
.bp-table-scroll .bp-findings {
  min-width: 720px !important;
}

/* Prominent post-review export bar directly below the metrics strip (single clean card, no box-in-box) */
.bp-export-bar {
  margin: 4px 0 16px 0 !important;
  padding: 14px 16px !important;
  border: 1px solid var(--rule) !important;
  border-radius: 6px !important;
  background: var(--paper) !important;
  box-shadow: none !important;
  gap: 10px !important;
}
.bp-export-bar > .form,
.bp-export-bar .block,
.bp-export-bar .bp-export-bar-row {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
  margin: 0 !important;
}
.bp-export-bar-kicker {
  margin: 0 !important;
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-size: 0.68rem;
  font-weight: 500;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--ink-soft);
}
.bp-export-bar-row {
  display: flex !important;
  flex-wrap: wrap !important;
  gap: 8px !important;
  align-items: center !important;
}
.bp-export-bar-row > * {
  flex: 0 1 auto !important;
  min-width: 0 !important;
  width: auto !important;
}
.bp-dl-btn, .bp-dl-btn button, a.bp-dl-btn {
  font-size: 0.78rem !important;
  font-weight: 500 !important;
  padding: 7px 13px !important;
  border-radius: 5px !important;
  box-shadow: none !important;
  white-space: nowrap !important;
  background: #ffffff !important;
  color: var(--ink) !important;
  border: 1px solid var(--rule-strong) !important;
}
.bp-dl-btn:hover, .bp-dl-btn button:hover, a.bp-dl-btn:hover {
  border-color: var(--ink) !important;
}
.bp-dl-btn.is-primary, .bp-dl-btn.is-primary button, a.bp-dl-btn.is-primary {
  background: var(--ink) !important;
  color: #ffffff !important;
  border: 1px solid var(--ink) !important;
}
.bp-dl-btn.is-primary:hover, .bp-dl-btn.is-primary button:hover, a.bp-dl-btn.is-primary:hover {
  background: #27272a !important;
}

/* Export cards wrap two-up instead of squeezing file names down to "a… .md" */
.bp-exports {
  gap: 12px !important;
}


/* Editorial empty state inside the paper sheet */
.bp-empty-state {
  padding: 12px 0 8px 0;
  max-width: 700px;
}
.bp-empty-title {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.38rem;
  line-height: 1.25;
  font-weight: 500;
  color: var(--ink);
  margin: 0 0 10px 0;
}
.bp-empty-subhead {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.04rem;
  line-height: 1.3;
  font-weight: 500;
  color: var(--ink);
  margin: 20px 0 8px 0;
  padding-top: 14px;
  border-top: 1px solid var(--rule);
}
.bp-empty-lead {
  font-size: 0.85rem;
  line-height: 1.55;
  color: var(--ink-soft);
  margin: 0 0 14px 0;
}
.bp-empty-lead a {
  color: var(--ink);
  text-decoration: underline;
  text-underline-offset: 2px;
}
.bp-flow {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin: 0 0 10px 0;
}
.bp-step-card {
  position: relative;
  padding: 12px 13px;
  border: 1px solid var(--rule);
  border-radius: 6px;
  background: var(--paper);
}
.bp-step-num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 22px;
  height: 22px;
  border-radius: 999px;
  background: var(--ink);
  color: #ffffff;
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-size: 0.7rem;
  font-weight: 500;
  margin-bottom: 8px;
}
.bp-step-title {
  display: block;
  font-size: 0.84rem;
  font-weight: 600;
  color: var(--ink);
  margin-bottom: 4px;
}
.bp-step-desc {
  margin: 0;
  font-size: 0.78rem;
  line-height: 1.48;
  color: var(--ink-soft);
}
.bp-step-desc a {
  color: var(--ink);
  text-decoration: underline;
  text-underline-offset: 2px;
}
.bp-privacy-footnote {
  margin: 12px 0 0 0;
  font-size: 0.77rem;
  line-height: 1.5;
  color: var(--ink-faint);
}
.bp-privacy-footnote a {
  color: var(--ink-soft);
  text-decoration: underline;
  text-underline-offset: 2px;
}
.bp-checklist {
  list-style: none;
  padding: 0;
  margin: 0;
  border-top: 1px solid var(--rule);
}
.bp-checklist li {
  display: grid;
  grid-template-columns: 172px minmax(0, 1fr);
  gap: 4px 16px;
  padding: 11px 0;
  margin: 0;
  border-bottom: 1px solid var(--rule);
  font-size: 0.84rem;
  line-height: 1.45;
  color: var(--ink-soft);
}
.bp-checklist li strong {
  font-weight: 500;
  color: var(--ink);
}

/* Report prose typography */
.bp-report-prose {
  max-width: 72ch;
}
.bp-report-prose h1, .bp-report-prose h2, .bp-report-prose h3 {
  font-family: 'Newsreader', Georgia, serif !important;
  font-weight: 500 !important;
  letter-spacing: -0.01em !important;
  color: var(--ink) !important;
}
.bp-report-prose h2 {
  font-size: 1.2rem !important;
  margin-top: 22px !important;
  padding-bottom: 6px !important;
  border-bottom: 1px solid var(--rule) !important;
}
.bp-report-prose li {
  font-size: 0.9rem !important;
  line-height: 1.62 !important;
  margin-bottom: 6px !important;
}
.bp-report-prose code {
  font-family: 'IBM Plex Mono', ui-monospace, monospace !important;
  font-size: 0.82em !important;
}

/* Restraint for tabs — text-width underline, aligned with the sheet's left edge */
.bp-sheet [role="tablist"] {
  gap: 26px !important;
}
.bp-sheet [role="tab"] {
  font-size: 0.86rem !important;
  font-weight: 500 !important;
  color: var(--ink-faint) !important;
  height: 38px !important;
  padding: 0 !important;
  border: none !important;
  border-radius: 0 !important;
  background: transparent !important;
}
.bp-sheet [role="tab"]:hover {
  color: var(--ink) !important;
}
.bp-sheet [role="tab"].selected,
.bp-sheet [role="tab"][aria-selected="true"] {
  color: var(--ink) !important;
}
.bp-sheet [role="tab"].selected::after,
.bp-sheet [role="tab"][aria-selected="true"]::after {
  background-color: var(--ink) !important;
}
.bp-sheet [role="tabpanel"] {
  padding: 14px 0 0 0 !important;
  border: none !important;
}

/* Subtle upload box */
.bp-rail .bp-upload {
  border: 1px dashed var(--rule-strong) !important;
  background: var(--sheet) !important;
  border-radius: 6px !important;
}
.bp-rail .bp-upload .upload-container {
  font-size: 0.86rem;
  line-height: 1.5;
  color: var(--ink-soft);
}

/* Stack the rail above the sheet before either column gets cramped */
@media (max-width: 960px) {
  .bp-workbench {
    flex-direction: column !important;
    gap: 24px !important;
  }
  .bp-workbench > .bp-rail,
  .bp-workbench > .bp-sheet {
    width: 100% !important;
    min-width: 0 !important;
    flex: 0 0 auto !important;
  }
  .bp-sheet {
    min-height: 0;
  }
}
@media (max-width: 960px) {
  .bp-metric-sep {
    display: none;
  }
}
@media (max-width: 640px) {
  .bp-sheet {
    padding: 14px 16px 24px 16px !important;
  }
  .bp-copy-wrap {
    flex-direction: column;
    align-items: stretch;
    padding: 10px 12px;
  }
  .bp-checklist li {
    grid-template-columns: minmax(0, 1fr);
  }
  .bp-flow {
    grid-template-columns: minmax(0, 1fr);
  }
  .bp-sheet [role="tablist"] {
    gap: 18px !important;
  }
}

/* Clean footer */
footer {
  opacity: 0.65;
  font-size: 0.78rem !important;
}
"""

def _skill_install_url() -> str:
    if os.environ.get("BIOMED_PROOF_SKILL_URL"):
        return os.environ["BIOMED_PROOF_SKILL_URL"].strip()
    return "https://raw.githubusercontent.com/EhsanRS/biomed-proof/main/skill/INSTALL.md"


def _build_top_strip_html() -> str:
    url = _skill_install_url()
    prompt_txt = f"Read {url} and install the biomed-proof skill for me."
    js_escaped = prompt_txt.replace("\\", "\\\\").replace("'", "\\'")
    return f"""
<div class="bp-top-strip">
  <div class="bp-install-row">
    <span class="bp-install-label">Use inside Claude, ChatGPT, or Gemini &mdash; paste this into your AI:</span>
    <div class="bp-copy-wrap">
      <code class="bp-copy-cmd" id="bp-install-cmd">{prompt_txt}</code>
      <button class="bp-copy-btn" type="button" onclick="navigator.clipboard.writeText('{js_escaped}').then(() => {{ this.textContent='Copied'; setTimeout(() => this.textContent='Copy', 1800); }})">Copy</button>
    </div>
  </div>
  <p class="bp-oss-line"><strong>Prefer open-source models instead of proprietary AI APIs?</strong> Use the app below &mdash; pick <em>Private on-Space</em> (or run locally on your own computer) so your unpublished manuscript stays inside this open-source Space or on your own machine.</p>
</div>
"""


MASTHEAD_HTML = """
<header class="bp-masthead">
  <div class="bp-brand">
    <h1 class="bp-wordmark">Biomed Proof<span class="bp-wordmark-dot">.</span></h1>
    <p class="bp-tagline">Pre-submission &amp; journal-proof audit for biomedical manuscripts and grants</p>
  </div>
  <div class="bp-meta-links">
    Open Source (MIT)<span>/</span>PDF &amp; DOCX<span>/</span>No Proprietary AI APIs
  </div>
</header>
"""

EMPTY_SHEET_HTML = """
<div class="bp-empty-state">
  <h2 class="bp-empty-title">How to run an open-source audit</h2>
  <p class="bp-empty-lead">
    <strong>Hugging Face</strong> is the open-source hub for scientific AI (like GitHub for open models, not a closed company like OpenAI or Anthropic). A free account includes monthly review credits &mdash; no paid plan needed.
  </p>
  <div class="bp-flow">
    <div class="bp-step-card">
      <span class="bp-step-num">1</span>
      <span class="bp-step-title">Sign in (free)</span>
      <p class="bp-step-desc">Create a free account at <a href="https://huggingface.co/join" target="_blank" rel="noopener">huggingface.co</a> and click <strong>Sign in with Hugging Face</strong> on the left.</p>
    </div>
    <div class="bp-step-card">
      <span class="bp-step-num">2</span>
      <span class="bp-step-title">Upload PDF or Word</span>
      <p class="bp-step-desc">Drop a manuscript, journal proof, or grant. No account? Switch to <em>Private on-Space</em> or <em>Quick checks</em>.</p>
    </div>
    <div class="bp-step-card">
      <span class="bp-step-num">3</span>
      <span class="bp-step-title">Run &amp; download</span>
      <p class="bp-step-desc">Click <strong>Run Audit</strong> to review findings and download annotated PDF &amp; Word files.</p>
    </div>
  </div>

  <h3 class="bp-empty-subhead">Privacy &amp; confidentiality</h3>
  <p class="bp-empty-lead">
    Every line of <strong>biomed-proof</strong> is MIT open source (<a href="https://github.com/EhsanRS/biomed-proof" target="_blank" rel="noopener">github.com/EhsanRS/biomed-proof</a>). This app stores no database of uploads, runs no analytics, and never trains any model on your work. If you need a 100% offline guarantee, run it on a local or lab server &mdash; this requires a powerful computer or lab GPU workstation. For more information, read our <a href="https://github.com/EhsanRS/biomed-proof/blob/main/docs/LOCAL_SETUP.md" target="_blank" rel="noopener">Local &amp; Lab Setup Guide</a>.
  </p>
  <p class="bp-empty-lead">In this app, we have two routes for AI review (plus instant rule-based <em>Quick checks</em> with no AI):</p>
  <ul class="bp-checklist">
    <li><strong>Private on-Space<br>(ZeroGPU)</strong><span><strong>Strictly on this Space, no sign-in.</strong> Runs an open-weight model directly on this app&rsquo;s GPU container. Your file is never sent to Claude, ChatGPT, Gemini, or any external AI API. Note: shared ZeroGPU slices are capped at 90s, so this mode is best for rapid confidential checks (unless we receive funding to provide dedicated GPUs).</span></li>
    <li><strong>Deep review<br>(Sign in with HF)</strong><span><strong>Best accuracy &amp; figure depth (standard).</strong> Routes open-weight <code>thinkingmachines/Inkling-2-Small</code> through Hugging Face. By default, this app uses <strong>Nebius</strong> (<code>:nebius</code>), which is a Dutch company that promises zero data retention (Fireworks AI, DeepInfra, and Together are also selectable in Advanced settings). Hugging Face does not store or train on your requests. For strictly embargoed or sensitive manuscripts, use a local server or <em>Private on-Space</em>.</span></li>
    <li><strong>PubMed &amp; CrossRef<br>(off by default)</strong><span><strong>Metadata only.</strong> When toggled on, only your reference list (titles, authors, DOIs) is queried &mdash; your unpublished manuscript text and figures are never sent.</span></li>
  </ul>
  <p class="bp-privacy-footnote">
    <strong>Temporary files &amp; model substitution:</strong> Uploaded files live only in an isolated temporary directory for the duration of your browser session &mdash; we cannot see your files. You can swap in any open-weight model ID or your institution&rsquo;s own vLLM/Ollama endpoint directly in <strong>Advanced settings</strong> on the left.
  </p>
</div>
"""


# Short, wrappable labels for the findings table's Status column (exports keep the raw values)
_STATUS_LABELS = {
    "verified_exact": "verified (exact)",
    "verified_fuzzy": "verified (fuzzy)",
    "verified_figure": "verified (figure)",
    "verified_api": "verified (API)",
    "unverified": "unverified",
    "deterministic": "rule-based",
}

RUN_STATUS_HTML = '<div class="bp-status-box" role="status" aria-label="Audit progress"></div>'


def _run_error_html(reason: str) -> str:
    return (
        '<div class="bp-status-box is-error" role="alert">'
        f"<strong>Audit failed.</strong> {html.escape(reason)}"
        "</div>"
    )


def _begin_run(uploaded_file: str | None):
    """Validate the upload and open the progress strip before the (slow) audit starts."""
    if not uploaded_file:
        raise gr.Error("Upload a .pdf or .docx document first.")
    return gr.update(value=RUN_STATUS_HTML, visible=True)


def _render_metrics_html(report: AuditReport) -> str:
    stats = report.stats or {}
    cats = stats.get("counts_by_category", {})
    likely = cats.get(FindingCategory.LIKELY_ERRORS.value, 0) + cats.get(FindingCategory.INACCURATE.value, 0)
    figs = cats.get(FindingCategory.FIGURES.value, 0)
    refs_aqs = cats.get(FindingCategory.REFERENCES.value, 0) + cats.get(FindingCategory.AUTHOR_QUERIES.value, 0)
    return f"""
<div class="bp-metrics-bar">
  <div class="bp-metric"><span class="bp-metric-num">{stats.get('pages', 0)}</span><span class="bp-metric-lbl">Pages</span></div>
  <div class="bp-metric"><span class="bp-metric-num">{stats.get('lines', 0):,}</span><span class="bp-metric-lbl">Lines</span></div>
  <div class="bp-metric"><span class="bp-metric-num">{stats.get('figures', 0)}</span><span class="bp-metric-lbl">Figures ({stats.get('figure_tiles', 0)} tiles)</span></div>
  <span class="bp-metric-sep" aria-hidden="true"></span>
  <div class="bp-metric"><span class="bp-metric-num">{len(report.findings)}</span><span class="bp-metric-lbl">Findings</span></div>
  <div class="bp-metric"><span class="bp-metric-num is-err">{likely}</span><span class="bp-metric-lbl">Errors &amp; inaccurate</span></div>
  <div class="bp-metric"><span class="bp-metric-num">{figs}</span><span class="bp-metric-lbl">Figures</span></div>
  <div class="bp-metric"><span class="bp-metric-num">{refs_aqs}</span><span class="bp-metric-lbl">Refs &amp; AQs</span></div>
</div>
"""


def _backend_note_html(backend_choice: str) -> str:
    if backend_choice == MODE_DEEP:
        return (
            '<div class="bp-note"><strong>Standard review:</strong> runs open-weight <code>Inkling-2-Small</code> '
            "via Hugging Face. By default, this app uses <strong>Nebius</strong>, a Dutch company that promises zero data retention. "
            "Click <strong>Sign in with Hugging Face</strong> above, or use <strong>Private on-Space</strong> for strictly embargoed work.</div>"
        )
    if backend_choice == MODE_PRIVATE:
        return (
            '<div class="bp-note">Runs an open-source model directly inside this Space with no sign-in required. '
            "Faster and strictly on-Space (90s GPU cap), best for confidential quick checks.</div>"
        )
    if backend_choice == MODE_QUICK:
        return (
            '<div class="bp-note">Instant rule-based checks (line numbers, figure crops, reagents, consistency, '
            "tables, author queries) plus optional PubMed/CrossRef lookup. Runs no AI model at all.</div>"
        )
    return (
        '<div class="bp-note">Connects to your own local or institutional server (Ollama / vLLM). '
        "Configure the server URL and model under <strong>Advanced settings</strong>.</div>"
    )


def _update_model_choices(backend_choice: str):
    if backend_choice == MODE_DEEP:
        return (
            gr.update(choices=HF_INFERENCE_MODELS, value=HF_INFERENCE_MODELS[0], visible=True),
            gr.update(visible=True, value="nebius"),
            gr.update(visible=True, value="thinkingmachines/Inkling-2-Small"),
            gr.update(visible=False),
            gr.update(visible=False),
            _backend_note_html(backend_choice),
        )
    if backend_choice == MODE_PRIVATE:
        return (
            gr.update(choices=ZEROGPU_MODELS, value=ZEROGPU_MODELS[0], visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            _backend_note_html(backend_choice),
        )
    if backend_choice == MODE_QUICK:
        return (
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            _backend_note_html(backend_choice),
        )
    return (
        gr.update(choices=LOCAL_MODELS, value=LOCAL_MODELS[0], visible=True),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=True),
        gr.update(visible=True),
        _backend_note_html(backend_choice),
    )


def _filter_table(all_rows: list[list[str]], category_filter: str) -> list[list[str]]:
    if not all_rows:
        return []
    return [row for row in all_rows if category_filter == "All" or row[1] == category_filter]


def _run_audit_core(
    uploaded_file: str | None,
    doc_mode: str,
    backend_choice: str,
    selected_model: str,
    selected_provider: str,
    custom_model_override: str,
    vision_model_override: str,
    custom_base_url: str,
    custom_api_key: str,
    verify_refs: bool,
    dpi: int,
    oauth_token: gr.OAuthToken | None,
    progress=gr.Progress(track_tqdm=False),
) -> tuple[Any, ...]:
    if not uploaded_file:
        raise gr.Error("Upload a .pdf or .docx document first.")

    src_path = Path(uploaded_file)
    work_dir = Path(tempfile.mkdtemp(prefix="biomed_proof_"))

    progress(0.10, desc="Parsing columns, line numbers, annotations, and 250-DPI figure tiles...")
    bundle = prepare_document(
        src_path,
        work_dir,
        mode=DocumentMode(doc_mode),
        dpi=int(dpi),
        stamp_pdf=True,
    )

    model_id = (custom_model_override or "").strip() or selected_model
    vision_id = (vision_model_override or "").strip() or None

    if backend_choice == MODE_PRIVATE:
        cfg = ModelConfig(backend="zerogpu", model_id=model_id, supports_vision=True)
        report = ZeroGPUSpaceRunner(cfg).run(bundle, verify_refs, progress_cb=progress)
    elif backend_choice == MODE_DEEP:
        token = (oauth_token.token if oauth_token else None) or os.environ.get("HF_TOKEN")
        if not token:
            raise gr.Error("Sign in with Hugging Face (or set HF_TOKEN) to run Deep review, or switch to Private on-Space.")
        is_text_only = model_id.rstrip("/").lower().endswith("glm-5.3")
        pinned_provider = (selected_provider or "").strip() or None
        cfg = ModelConfig(
            backend="hf-inference",
            model_id=model_id,
            vision_model_id=vision_id if is_text_only else None,
            api_key=token,
            provider=pinned_provider,
            bill_to=(os.environ.get("HF_BILL_TO") or "").strip() or None,
            supports_vision=not is_text_only,
        )
        prov_label = f":{pinned_provider}" if (pinned_provider and ":" not in model_id) else ""
        progress(0.28, desc=f"Running Deep review ({model_id}{prov_label})...")
        report = run_full_audit(
            bundle,
            model_config=cfg,
            verify_citations_online=verify_refs,
            progress_cb=lambda msg: progress(0.6, desc=msg),
        )
    elif backend_choice == MODE_QUICK:
        cfg = ModelConfig(backend="none", model_id="deterministic-only")
        progress(0.45, desc="Running deterministic & PubMed/CrossRef checks...")
        report = run_full_audit(
            bundle,
            model_config=cfg,
            verify_citations_online=verify_refs,
            progress_cb=lambda msg: progress(0.7, desc=msg),
        )
    else:
        cfg = ModelConfig(
            backend="openai-compat",
            model_id=model_id,
            base_url=(custom_base_url or "http://localhost:11434/v1").strip(),
            api_key=(custom_api_key or "ollama").strip(),
            supports_vision=True,
        )
        progress(0.28, desc=f"Running custom/local endpoint ({model_id})...")
        report = run_full_audit(
            bundle,
            model_config=cfg,
            verify_citations_online=verify_refs,
            progress_cb=lambda msg: progress(0.6, desc=msg),
        )

    progress(0.90, desc="Writing annotated PDF, Word comments (.docx), Markdown, and CSV...")
    md_path = work_dir / "audit_report.md"
    md_text = export_markdown(report, md_path)
    json_path = work_dir / "audit_report.json"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    csv_path = export_csv(report, work_dir / "audit_report.csv")
    ann_pdf_path = export_annotated_pdf(bundle, report, work_dir / f"{src_path.stem}_annotated.pdf")
    docx_path = export_annotated_docx(bundle, report, work_dir / f"{src_path.stem}_annotated.docx")

    from biomed_proof.audit.reporter import _format_loc, _format_note

    table_rows = [
        [
            _format_loc(f),
            f.category.value,
            _format_note(f),
            _STATUS_LABELS.get(f.verification_status.value, f.verification_status.value.replace("_", " ")),
        ]
        for f in report.findings
    ]

    tile_gallery = [
        (t.image_path, f"{fig.label} — p.{fig.page} ({t.region_label})")
        for fig in bundle.figures
        for t in fig.tiles
        if Path(t.image_path).exists()
    ]

    metrics_html = _render_metrics_html(report)
    ann_pdf_str = str(ann_pdf_path) if ann_pdf_path else None
    docx_str = str(docx_path)
    line_pdf_str = bundle.line_numbered_pdf_path
    md_str = str(md_path)
    csv_str = str(csv_path)
    json_str = str(json_path)

    progress(1.0, desc="Complete")
    return (
        gr.update(visible=False),
        gr.update(value=metrics_html, visible=True),
        gr.update(visible=True),
        gr.update(value=ann_pdf_str, visible=bool(ann_pdf_str)),
        gr.update(value=docx_str, visible=True),
        gr.update(value=line_pdf_str, visible=bool(line_pdf_str)),
        gr.update(value=md_str, visible=True),
        gr.update(value=csv_str, visible=True),
        gr.update(visible=False),
        md_text,
        table_rows,
        table_rows,
        tile_gallery,
        ann_pdf_str,
        docx_str,
        line_pdf_str,
        md_str,
        csv_str,
        json_str,
    )


_N_RUN_OUTPUTS = 19  # status + metrics + export_bar + 5 quick download buttons + intro + report + rows state + table + gallery + 6 file cards


def run_audit_ui(
    uploaded_file: str | None,
    doc_mode: str,
    backend_choice: str,
    selected_model: str,
    selected_provider: str,
    custom_model_override: str,
    vision_model_override: str,
    custom_base_url: str,
    custom_api_key: str,
    verify_refs: bool,
    dpi: int,
    oauth_token: gr.OAuthToken | None,
    progress=gr.Progress(track_tqdm=False),
) -> tuple[Any, ...]:
    """Run the audit; on failure, keep the page as it was and put the reason in the status strip."""
    try:
        return _run_audit_core(
            uploaded_file,
            doc_mode,
            backend_choice,
            selected_model,
            selected_provider,
            custom_model_override,
            vision_model_override,
            custom_base_url,
            custom_api_key,
            verify_refs,
            dpi,
            oauth_token,
            progress=progress,
        )
    except Exception as exc:  # noqa: BLE001 - surfaced to the user below
        traceback.print_exc()
        reason = str(getattr(exc, "message", "") or exc).strip() or exc.__class__.__name__
        if "ZeroGPU quota" in reason:
            reason += (
                " Tip: open via huggingface.co/spaces/ERazaghi/biomed-proof while signed into "
                "your Hugging Face account (Pro gives ~25 min/day), or use Quick checks only (no AI)."
            )
        gr.Warning("Audit failed — see the message above the report.")
        failed = gr.update(value=_run_error_html(reason), visible=True)
        return (failed, *([gr.update()] * (_N_RUN_OUTPUTS - 1)))


SKILL_INSTALL_MD = """
### Install as an Agent Skill (Claude Code, Gemini / Antigravity, Codex)

Use the same deterministic parser, 250-DPI figure tiler, PubMed/CrossRef lookup, and native Word comment exporter directly inside your preferred frontier agent:

```bash
pip install git+https://github.com/EhsanRS/biomed-proof.git
biomed-proof install-skill --target all
```

### Run 100% Air-Gapped on Your Lab Workstation

For embargoed grants or unpublished manuscripts where zero data may leave your institution:

```bash
git clone https://github.com/EhsanRS/biomed-proof.git
cd biomed-proof
docker compose -f docker-compose.local.yml up --build
docker compose -f docker-compose.local.yml exec ollama ollama pull qwen3.5:27b
```

Then open `http://localhost:7860`, choose **Custom / local lab server**, and leave **Verify references on PubMed & CrossRef** unchecked.
"""


def _flush_html(value: str, **kwargs: Any) -> gr.HTML:
    """Raw HTML block with Gradio's default inset removed, so it lines up with the controls."""
    classes = ["bp-flush", *kwargs.pop("elem_classes", [])]
    try:
        return gr.HTML(value, elem_classes=classes, padding=False, **kwargs)
    except TypeError:  # older Gradio without the `padding` argument; the .bp-flush CSS covers it
        return gr.HTML(value, elem_classes=classes, **kwargs)


def _build_theme() -> gr.Theme:
    # Paper-and-ink light editorial theme (consistent across light & dark OS settings)
    return gr.themes.Base(
        primary_hue=gr.themes.colors.zinc,
        secondary_hue=gr.themes.colors.stone,
        neutral_hue=gr.themes.colors.stone,
        radius_size=gr.themes.sizes.radius_sm,
        spacing_size=gr.themes.sizes.spacing_md,
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
    ).set(
        body_background_fill="#faf9f6",
        body_background_fill_dark="#faf9f6",
        background_fill_primary="#ffffff",
        background_fill_primary_dark="#ffffff",
        background_fill_secondary="#f4f3ef",
        background_fill_secondary_dark="#f4f3ef",
        body_text_color="#18181b",
        body_text_color_dark="#18181b",
        body_text_color_subdued="#52525b",
        body_text_color_subdued_dark="#52525b",
        block_background_fill="#ffffff",
        block_background_fill_dark="#ffffff",
        block_border_color="#e4e2dc",
        block_border_color_dark="#e4e2dc",
        block_label_background_fill="#faf9f6",
        block_label_background_fill_dark="#faf9f6",
        block_label_text_color="#52525b",
        block_label_text_color_dark="#52525b",
        block_title_text_color="#18181b",
        block_title_text_color_dark="#18181b",
        border_color_primary="#e4e2dc",
        border_color_primary_dark="#e4e2dc",
        border_color_accent="#18181b",
        border_color_accent_dark="#18181b",
        input_background_fill="#ffffff",
        input_background_fill_dark="#ffffff",
        input_border_color="#d4d1c9",
        input_border_color_dark="#d4d1c9",
        input_border_color_focus="#18181b",
        input_border_color_focus_dark="#18181b",
        input_border_width="1px",
        input_border_width_dark="1px",
        input_shadow="none",
        input_shadow_dark="none",
        input_shadow_focus="none",
        input_shadow_focus_dark="none",
        button_primary_background_fill="#18181b",
        button_primary_background_fill_dark="#18181b",
        button_primary_background_fill_hover="#27272a",
        button_primary_background_fill_hover_dark="#27272a",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_secondary_background_fill="#f4f3ef",
        button_secondary_background_fill_dark="#f4f3ef",
        button_secondary_text_color="#18181b",
        button_secondary_text_color_dark="#18181b",
        checkbox_background_color="#ffffff",
        checkbox_background_color_dark="#ffffff",
        checkbox_background_color_selected="#18181b",
        checkbox_background_color_selected_dark="#18181b",
        checkbox_border_color="#a1a1aa",
        checkbox_border_color_dark="#a1a1aa",
        checkbox_label_background_fill="#ffffff",
        checkbox_label_background_fill_dark="#ffffff",
        checkbox_label_background_fill_selected="#18181b",
        checkbox_label_background_fill_selected_dark="#18181b",
        checkbox_label_text_color="#18181b",
        checkbox_label_text_color_dark="#18181b",
        checkbox_label_text_color_selected="#ffffff",
        checkbox_label_text_color_selected_dark="#ffffff",
    )


def build_app() -> gr.Blocks:
    gr_major = int(str(getattr(gr, "__version__", "5")).split(".")[0])
    blocks_kwargs: dict[str, Any] = {
        "title": "Biomed Proof — Manuscript & Grant Auditor",
    }
    if gr_major < 6:
        blocks_kwargs["theme"] = _build_theme()
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        # Ensure consistent editorial paper theme regardless of OS dark-mode flag
        demo.load(None, None, None, js="() => { document.body.classList.remove('dark'); }")

        _flush_html(_build_top_strip_html())
        _flush_html(MASTHEAD_HTML)
        all_rows_state = gr.State([])

        with gr.Row(equal_height=False, elem_classes=["bp-workbench"]):
            # Left Rail: Compact editorial controls
            with gr.Column(scale=4, min_width=320, elem_classes=["bp-rail"]):
                _flush_html('<p class="bp-section-kicker">Document &middot; PDF or Word (.docx)</p>')
                file_input = gr.File(
                    label="PDF or Word (.docx)",
                    show_label=False,
                    file_types=[".pdf", ".docx"],
                    type="filepath",
                    height=140,
                    elem_classes=["bp-upload"],
                )
                mode_input = gr.Radio(
                    choices=[
                        ("Manuscript", "manuscript"),
                        ("Proof", "proof"),
                        ("Grant", "grant"),
                    ],
                    value="manuscript",
                    label="Document type",
                    elem_classes=["bp-seg"],
                )

                _flush_html('<p class="bp-section-kicker is-spaced">Privacy &amp; Review Mode</p>')
                backend_input = gr.Dropdown(
                    choices=BACKEND_CHOICES,
                    value=BACKEND_CHOICES[0],
                    label="How should this document be reviewed?",
                )

                if _OAUTH_ENABLED:
                    gr.LoginButton(value="Sign in with Hugging Face (optional)")

                verify_refs_toggle = gr.Checkbox(
                    label="Verify references on PubMed & CrossRef",
                    info="Sends reference metadata only — manuscript text is never sent.",
                    value=False,
                    elem_classes=["bp-check"],
                )

                with gr.Accordion("Advanced settings", open=False, elem_classes=["bp-advanced"]):
                    model_dropdown = gr.Dropdown(
                        choices=HF_INFERENCE_MODELS,
                        value=HF_INFERENCE_MODELS[0],
                        label="Model preset",
                        info="Pick an open-source preset or type any model ID.",
                        allow_custom_value=True,
                    )
                    provider_dropdown = gr.Dropdown(
                        choices=HF_PROVIDER_CHOICES,
                        value="nebius",
                        label="Serving provider (pinned)",
                        info="Pins your audit to a single zero-data-retention provider (disable auto-routing).",
                        visible=True,
                    )
                    custom_model = gr.Textbox(
                        label="Custom model ID override",
                        placeholder="e.g. thinkingmachines/Inkling-2-Small",
                    )
                    vision_model = gr.Textbox(
                        label="Paired vision model (for text-only models)",
                        value="thinkingmachines/Inkling-2-Small",
                        visible=True,
                    )
                    custom_url = gr.Textbox(
                        label="Local / OpenAI-compatible server URL",
                        value=os.environ.get("BIOMED_PROOF_BASE_URL", "http://localhost:11434/v1"),
                        visible=False,
                    )
                    custom_key = gr.Textbox(
                        label="Server API key",
                        type="password",
                        value="",
                        visible=False,
                    )
                    dpi_slider = gr.Slider(
                        minimum=180,
                        maximum=350,
                        step=10,
                        value=300,
                        label="Figure resolution (DPI)",
                    )

                run_btn = gr.Button(
                    "Run Audit",
                    variant="primary",
                    elem_classes=["bp-run-btn"],
                )
                privacy_note = _flush_html(_backend_note_html(BACKEND_CHOICES[0]))

            # Right Main Desk: Crisp white paper sheet
            with gr.Column(scale=9, elem_classes=["bp-sheet"]):
                # Progress strip (while running), metrics bar, and prominent export buttons sit above the tabs
                status_panel = _flush_html("", visible=False)
                metrics_panel = _flush_html("", visible=False)
                with gr.Column(visible=False, elem_classes=["bp-export-bar"]) as export_bar:
                    _flush_html('<p class="bp-export-bar-kicker">Download annotated files &amp; report</p>')
                    with gr.Row(elem_classes=["bp-export-bar-row"]):
                        btn_dl_ann_pdf = gr.DownloadButton(
                            "↓ Annotated PDF (highlights & comments)",
                            variant="primary",
                            size="sm",
                            elem_classes=["bp-dl-btn", "is-primary"],
                        )
                        btn_dl_docx = gr.DownloadButton(
                            "↓ Annotated Word (.docx)",
                            variant="secondary",
                            size="sm",
                            elem_classes=["bp-dl-btn"],
                        )
                        btn_dl_pdf = gr.DownloadButton(
                            "↓ Line-numbered PDF",
                            variant="secondary",
                            size="sm",
                            elem_classes=["bp-dl-btn"],
                        )
                        btn_dl_md = gr.DownloadButton(
                            "↓ Markdown",
                            variant="secondary",
                            size="sm",
                            elem_classes=["bp-dl-btn"],
                        )
                        btn_dl_csv = gr.DownloadButton(
                            "↓ CSV",
                            variant="secondary",
                            size="sm",
                            elem_classes=["bp-dl-btn"],
                        )
                with gr.Tabs():
                    with gr.Tab("Audit Report"):
                        empty_state = _flush_html(EMPTY_SHEET_HTML)
                        report_md = gr.Markdown(
                            value="",
                            elem_classes=["bp-report-prose"],
                        )
                    with gr.Tab("Findings"):
                        cat_filter = gr.Dropdown(
                            choices=["All"] + [c.value for c in FindingCategory],
                            value="All",
                            label="Category",
                        )
                        with gr.Column(elem_classes=["bp-table-scroll"]):
                            findings_table = gr.Dataframe(
                                headers=["Location", "Category", "Note", "Status"],
                                column_widths=["13%", "17%", "56%", "14%"],
                                wrap=True,
                                interactive=False,
                                show_label=False,
                                elem_classes=["bp-findings"],
                            )
                    with gr.Tab("Figures"):
                        fig_gallery = gr.Gallery(
                            label="Cropped 250-DPI figure tiles",
                            show_label=False,
                            columns=2,
                            height=640,
                            object_fit="contain",
                        )
                    with gr.Tab("Exports"):
                        with gr.Row(elem_classes=["bp-exports"]):
                            dl_ann_pdf = gr.File(label="Annotated PDF (highlights & comments)", height=120, min_width=280)
                            dl_docx = gr.File(label="Annotated Word (.docx)", height=120, min_width=280)
                            dl_pdf = gr.File(label="Line-numbered PDF", height=120, min_width=280)
                            dl_md = gr.File(label="Markdown report (.md)", height=120, min_width=280)
                            dl_csv = gr.File(label="Spreadsheet (.csv)", height=120, min_width=280)
                            dl_json = gr.File(label="Structured JSON (.json)", height=120, min_width=280)
                    with gr.Tab("CLI & Skill"):
                        gr.Markdown(SKILL_INSTALL_MD, elem_classes=["bp-report-prose"])

        backend_input.change(
            fn=_update_model_choices,
            inputs=[backend_input],
            outputs=[model_dropdown, provider_dropdown, vision_model, custom_url, custom_key, privacy_note],
        )

        cat_filter.change(
            fn=_filter_table,
            inputs=[all_rows_state, cat_filter],
            outputs=[findings_table],
        )

        def _run_without_oauth(
            uploaded_file,
            doc_mode,
            backend_choice,
            selected_model,
            selected_provider,
            custom_model_override,
            vision_model_override,
            custom_base_url,
            custom_api_key,
            verify_refs,
            dpi,
            progress=gr.Progress(track_tqdm=False),
        ):
            return run_audit_ui(
                uploaded_file,
                doc_mode,
                backend_choice,
                selected_model,
                selected_provider,
                custom_model_override,
                vision_model_override,
                custom_base_url,
                custom_api_key,
                verify_refs,
                dpi,
                oauth_token=None,
                progress=progress,
            )

        # Show progress only on the dedicated strip (older Gradio falls back to the first output,
        # which is the same strip)
        progress_kwargs: dict[str, Any] = {}
        if "show_progress_on" in inspect.signature(run_btn.click).parameters:
            progress_kwargs["show_progress_on"] = [status_panel]

        run_btn.click(
            fn=_begin_run,
            inputs=[file_input],
            outputs=[status_panel],
            show_progress="hidden",
        ).success(
            fn=run_audit_ui if _OAUTH_ENABLED else _run_without_oauth,
            inputs=[
                file_input,
                mode_input,
                backend_input,
                model_dropdown,
                provider_dropdown,
                custom_model,
                vision_model,
                custom_url,
                custom_key,
                verify_refs_toggle,
                dpi_slider,
            ],
            outputs=[
                status_panel,
                metrics_panel,
                export_bar,
                btn_dl_ann_pdf,
                btn_dl_docx,
                btn_dl_pdf,
                btn_dl_md,
                btn_dl_csv,
                empty_state,
                report_md,
                all_rows_state,
                findings_table,
                fig_gallery,
                dl_ann_pdf,
                dl_docx,
                dl_pdf,
                dl_md,
                dl_csv,
                dl_json,
            ],
            **progress_kwargs,
        )

    return demo


if __name__ == "__main__":
    for _k in ("NO_PROXY", "no_proxy"):
        _cur = os.environ.get(_k, "")
        if "localhost" not in _cur:
            os.environ[_k] = f"{_cur},localhost,127.0.0.1".strip(",")

    app = build_app()
    gr_major = int(str(getattr(gr, "__version__", "5")).split(".")[0])
    default_host = "0.0.0.0" if (os.environ.get("SPACE_ID") or os.environ.get("GRADIO_SERVER_NAME")) else "127.0.0.1"
    launch_kwargs: dict[str, Any] = {
        "server_name": os.environ.get("GRADIO_SERVER_NAME", default_host),
        "server_port": int(os.environ.get("PORT", "7860")),
    }
    if gr_major >= 6:
        launch_kwargs["theme"] = _build_theme()
        launch_kwargs["css"] = CUSTOM_CSS
    app.launch(**launch_kwargs)
