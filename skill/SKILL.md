---
name: biomed-proof
description: Thorough biomedical manuscript, journal proof, and grant proposal auditor. Use when asked to proofread, fact-check, or audit a scientific PDF or Word (.docx) document, including checking figures/panels at high zoom, line-numbered text consistency, reagent/method errors, biological contradictions, citations/references, and author queries.
---

# `biomed-proof` — Biomedical Manuscript, Proof & Grant Auditor

Use this skill whenever the user provides a biomedical **PDF** or **Word (`.docx`)** manuscript, journal proof, or grant proposal and wants a thorough pre-submission or proof-stage review with exact line numbers, zoomed figure inspection, cross-section consistency checking, and optional PubMed/CrossRef reference verification.

## Prerequisites & Automatic Update Checks

Ensure the open-source Python helper `biomed-proof` is installed (`biomed-proof --help`). If missing, install it via `pip install git+https://github.com/EhsanRS/biomed-proof.git` (or `uv tool install git+https://github.com/EhsanRS/biomed-proof.git`).

**Checking for updates:** `biomed-proof prepare` automatically runs a lightweight, 24-hour cached version check against GitHub (offline-safe, sends zero manuscript data; disable via `BIOMED_PROOF_NO_UPDATE_CHECK=1`).
- If stdout prints **`Update available: biomed-proof X.Y.Z`**, briefly notify the user and offer to run `biomed-proof update` (which upgrades both the Python CLI and the installed `SKILL.md` / checklists in one command) before or after the audit.
- If the user explicitly asks to check for or install updates, run `biomed-proof check-update` or `biomed-proof update`.

---

## Mandatory Workflow

### Step 1 — Run Deterministic Preparation & High-Res Figure Tiling
Run `biomed-proof prepare` on the user's PDF or `.docx` file to normalize reading order (including two-column layouts), preserve existing journal proof margin line numbers (or stamp new ones), extract existing PDF annotations / Word Track Changes / Author Queries, crop 300-DPI overlapping figure tiles + PDF vector text, and generate the deterministic pre-flight index:

```bash
biomed-proof prepare "<INPUT_FILE>" --out "./audit_bundle" --mode manuscript
# Use --mode proof for typeset journal proofs, or --mode grant for grant proposals
```

This creates inside `./audit_bundle/`:
- `numbered_text.txt` — canonical line-numbered text (`[L###|P#:C#]`) in true reading order
- `line_numbered.pdf` — reference PDF with margin line numbers stamped
- `author_marks.json` — existing PDF highlights/comments, Word Track Changes, and Author Queries (`AQ#`)
- `preflight_index.json` — organism detection, UK/US spelling preference, abbreviation audit, sample-size ledger, consistency conflicts, and empty table columns
- `deterministic_findings.json` — zero-hallucination deterministic findings already found
- `figures/` — 300-DPI cropped & overlapping figure tiles (`*.png`)
- `bundle.json` — complete structured document including extracted PDF vector text inside each figure

### Step 2 — Optional Online PubMed & CrossRef Verification (Respect User Privacy!)
Ask or check whether the user wants **online metadata-only bibliographic verification** (which queries CrossRef and PubMed using *only* the reference list entries—never unpublished manuscript text):

```bash
biomed-proof verify-refs "./audit_bundle"
```

If the user prefers strictly offline auditing, skip this step and explicitly state in the final report that bibliographic details were not looked up online and should be confirmed manually.

### Step 3 — Inspect Author Marks & Pre-Flight Index First
Read `./audit_bundle/author_marks.json`, `./audit_bundle/preflight_index.json`, and `./audit_bundle/deterministic_findings.json`.

**Critical rules:**
1. **Skip already-marked edits:** Never re-flag typos, hyphenations, or circled figure labels that the author has already marked in `author_marks.json`.
2. **Propagate author style choices:** If an author mark changes a convention (e.g. `l` → `L`, `ml` → `mL`, or a transgene name), check whether other unmarked lines still use the old form and flag them under *Consistency*.
3. **Ignore PDF line-break hyphenation artifacts.**

### Step 4 — Read the Full Numbered Text & Cross-Check Sections
Read `./audit_bundle/numbered_text.txt` thoroughly from start to finish (chunking cleanly if very long). Consult `references/biomedical_checklist.md` (and `references/grant_checklist.md` for grant proposals) to systematically hunt for:
- **Biological / factual contradictions** across sections (e.g. describing a mutant as a full null in Results vs hypomorphic in Discussion/Methods; calling protease inhibitors "proteases").
- **Reagent, buffer, instrument, and protocol errors** (missing buffer name after molarity, `DBPS` vs `DPBS`, missing citation after *"as previously described."*, wrong kit/microscope/Act names).
- **Numerical & arithmetic discrepancies** (`n =` in legends vs Methods; cell counts not summing to reported totals; empty Grant ID columns in funding tables).
- **Semantic citation mismatches** (in-text claim or software tool citing the wrong paper—check against `citation_verifications.json` if Step 2 ran, or against reference titles in `numbered_text.txt`).

### Step 5 — Visually Inspect Every High-Res Figure Tile
List all PNG files in `./audit_bundle/figures/` and inspect **every zoomed tile image** alongside the figure's `vector_text_lines`, its caption, and every body paragraph citing that figure (from `bundle.json`). Check for:
- Typos in keys, legends, axis labels, and panel titles (missing letters, missing spaces, wrong gene/receptor names).
- Gene/transgene/cell-type mismatches between figure graphics, legends, and main text.
- Species-specific gene/protein capitalization & italicization rules (zebrafish lowercase italic genes vs human ALL-CAPS genes).
- Panel reference mismatches (does the cited panel actually show the condition/gene described in the sentence?).
- Scale bars, colorbars, and legend `n=` vs Methods `n=`.

### Step 6 — Run Grounding Verification & Generate Final Deliverables
Save your structured findings to `./audit_bundle/agent_findings.json` using the schema:

```json
{
  "findings": [
    {
      "category": "Likely errors",
      "line_start": 875,
      "line_end": 876,
      "figure_ref": null,
      "exact_quote": "cells type markers",
      "issue": "\"cells type markers\" should be \"cell type markers\"."
    }
  ]
}
```

Valid categories: `"Likely errors"`, `"Inaccurate"`, `"Figures"`, `"Small text fixes"`, `"Consistency"`, `"References"`, `"Author queries"`. Write each `issue` as one direct, plain-English line — no priority/severity labels.

Then run the grounding gate & multi-format exporter:

```bash
biomed-proof verify-report "./audit_bundle" "./audit_bundle/agent_findings.json" --export-pdf --export-docx --export-csv
```

This programmatically verifies every quote and line number, removes duplicates and author-marked items, merges deterministic and PubMed/CrossRef findings, and generates:
- `<name>_annotated.pdf` (native PDF highlights and attached comments ready for Adobe Acrobat / journal proof return)
- `<name>_annotated.docx` (findings injected as native Microsoft Word margin comments)
- `line_numbered.pdf`
- `audit_report.md` & `audit_report.csv`

### Step 7 — Present the Final Review Clearly
Present the verified findings concisely grouped into **Likely errors**, **Figures**, **Small text fixes**, **Consistency**, **References**, and **Author queries**, explicitly noting:
- Whether line numbers match the proof's existing margin numbers or the generated `line_numbered.pdf`.
- Whether online PubMed/CrossRef verification was run (or if reference checks are from text/memory and should be confirmed).
- Direct links/paths to the generated `line_numbered.pdf`, `audit_report.md`, and `_annotated.docx` files.
