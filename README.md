# `biomed-proof`

**Open-source biomedical manuscript, journal proof, and grant proposal auditor** — live on Hugging Face Spaces at **https://huggingface.co/spaces/ERazaghi/biomed-proof** — built to work equally well as:
1. An **installable Agent Skill (`SKILL.md` + CLI)** for **Claude (Claude Code / Claude Desktop), Gemini (Antigravity / Gemini CLI), and ChatGPT / Codex**, and
2. A **fully open-source VLM web app & CLI** (selectable **Hugging Face ZeroGPU**, **Hugging Face Inference Providers with OAuth**, or **100% local Ollama / vLLM** — with any model freely substitutable!).

---

## Key Capabilities

- **PDF & Word (`.docx`) Ingestion with Two-Column Reading Order:** Automatically detects 1-column, 2-column, and mixed-zone scientific layouts (XY-cut gutter projection), strips running headers/footers, preserves existing journal proof margin line numbers when present, or assigns canonical reading-order line numbers and stamps a downloadable **`line_numbered.pdf`**.
- **Author Marks & Track Changes Awareness:** Extracts existing PDF annotations (highlights, comments, strikeouts, ink marks), Word Track Changes (`<w:ins>`, `<w:del>`), Word comments, and journal Author Queries (`AQ1`, `AQ2`, …) so already-marked edits are skipped and author style changes are propagated consistently.
- **High-Resolution Figure Cropping + PDF Vector Text Overlay:** Detects figure regions, renders at 250 DPI, splits dense multi-panel figures into overlapping tiles, and extracts embedded PDF vector text strings (axis labels, gene names, panel keys) so tiny label typos (`IL16R`, `Outflow ract`, `ccl39.3`, `Epicardium1`) are caught reliably.
- **Deterministic Pre-Flight Checks (Zero Hallucinations):** Organism detection, UK/US spelling drift, abbreviation audits, sample-size (`n=`) ledger, consistency clustering (`Cell2location` variants, `10×`/`10X`, `cryo-injured`/`cryoinjured`, `ml`/`mL`), reagent typos (`1×DBPS`, missing buffer after `10 mM/`), empty table columns (e.g., blank Funding Grant IDs), and unanswered Author Queries.
- **Toggleable PubMed & CrossRef Verification:** Metadata-only bibliographic lookup (never sends manuscript text) verifying author names, years, bioRxiv/medRxiv preprints vs. journals, pages/e-locators, DOIs/PMIDs, and abstracts for semantic citation-claim checking.
- **Native Word Margin Comments Export (`.docx`):** Injects verified findings directly into your `.docx` as genuine Microsoft Word margin comments (preserving existing formatting, figures, tables, and author comments), alongside Markdown, CSV, JSON, and `line_numbered.pdf`.

---

## 1. Quickstart (Installable Skill for Claude / Gemini / ChatGPT)

**Easiest — paste this into Claude, ChatGPT, or Gemini:**
```text
Read https://raw.githubusercontent.com/EhsanRS/biomed-proof/main/skill/INSTALL.md and install the biomed-proof skill for me.
```

**Or install manually from the command line:**
```bash
pip install git+https://github.com/EhsanRS/biomed-proof.git
biomed-proof install-skill --target all
# Or target a specific agent: --target claude | gemini | antigravity | codex
```

Once installed, drop any `.pdf` or `.docx` into Claude Code, Antigravity/Gemini, or Codex and ask it to proofread or audit the manuscript/proof/grant. The agent will invoke `biomed-proof prepare`, inspect the zoomed figure tiles natively, optionally run `biomed-proof verify-refs` (PubMed/CrossRef), and run `biomed-proof verify-report` to produce verified Markdown, CSV, `line_numbered.pdf`, and `_annotated.docx` outputs.

---

## 2. Quickstart (Open-Source Models — Any Model Substitutable)

List built-in open-source presets:
```bash
biomed-proof list-presets
```

Run via **Hugging Face Inference Providers** (default: `thinkingmachines/Inkling-2-Small`; also `zai-org/GLM-5.3-Flash`, `Qwen/Qwen3.5-397B-A17B`, or *any* HF model):
```bash
export HF_TOKEN=hf_...
biomed-proof audit paper.pdf --preset hf:glm-5.3-flash --verify-refs --out ./audit_out
```

Substitute **any custom model** (and optional separate vision model for text-only flagships like `zai-org/GLM-5.3`):
```bash
biomed-proof audit paper.pdf \
  --backend hf-inference \
  --model zai-org/GLM-5.3 \
  --vision-model zai-org/GLM-5.3-Flash \
  --verify-refs
```

Run **100% locally / air-gapped** with Ollama or vLLM:
```bash
# CLI with local Ollama
biomed-proof audit grant.docx --mode grant --backend ollama --model qwen3.5:27b --no-verify-refs

# Or full local web UI + Ollama via Docker Compose
docker compose -f docker-compose.local.yml up --build
```

Run **Deterministic + PubMed/CrossRef checks only** (instant, no GPU/LLM required):
```bash
biomed-proof audit paper.pdf --backend none --verify-refs
```

---

## 3. Deploying on Hugging Face Spaces

Push this repository to a Hugging Face Space (configured with `space/README.md` YAML metadata):
- Both **HF Inference Providers (`gr.LoginButton` OAuth → `thinkingmachines/Inkling-2-Small` default / `zai-org/GLM-5.3-Flash` / `Qwen/Qwen3.5-397B-A17B` / any model)** and **ZeroGPU (On-Space `Qwen/Qwen3-VL-8B-Instruct` / `Qwen/Qwen3.5-9B` / `google/gemma-4-26b-a4b-it`)** are selectable directly in the UI.
- Includes `space/Dockerfile` with LibreOffice + Poppler so `.docx` manuscripts render with exact visual line numbers.
