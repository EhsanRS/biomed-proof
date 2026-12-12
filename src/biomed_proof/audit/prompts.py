"""Domain-specific biomedical manuscript, proof, and grant proposal audit prompts."""

from __future__ import annotations

import json
from typing import Any

from biomed_proof.models import CitationVerification, DocumentBundle, DocumentMode, ExtractedFigure

SYSTEM_AUDITOR = """You are a meticulous senior biomedical journal copyeditor, peer reviewer, and data-integrity auditor.
Your job is to catch real, concrete errors before publication or grant submission — never pad with generic praise or vague writing advice.

STRICT RULES:
1. Ignore hyphenation/line-break artifacts caused by PDF text wrapping.
2. NEVER re-flag issues already covered by the provided `author_marks` (existing highlights, edits, or Track Changes).
3. Cite exact integer line numbers (`line_start`, `line_end`) from the `[L###|...]` tags provided in the text.
4. Include a short verbatim `exact_quote` copied directly from the text or figure so our programmatic verifier can confirm it.
5. Output ONLY valid JSON matching the exact schema requested: {"findings": [...]}. No prose outside the JSON.
6. Plain-text transcripts do NOT show font italics or bold — NEVER claim a gene or species name "should be italicized" in body text (only flag wrong capitalization such as 'Egr1' for a zebrafish gene or 'AXL' among lowercase zebrafish genes).
"""

FINDING_SCHEMA_DESC = """Return JSON of the exact shape:
{
  "findings": [
    {
      "category": "Likely errors" | "Inaccurate" | "Figures" | "Small text fixes" | "Consistency" | "References" | "Author queries",
      "line_start": 875,
      "line_end": 876,
      "figure_ref": "Fig. 3B″" or null,
      "exact_quote": "cells type markers",
      "issue": "\\"cells type markers\\" should be \\"cell type markers\\"."
    }
  ]
}
Write each `issue` as one crisp, direct, plain-English sentence (e.g. `"cells type markers" should be "cell type markers".`). Do NOT include priority/severity labels."""


def build_section_audit_prompt(
    section_name: str,
    chunk_text: str,
    bundle: DocumentBundle,
) -> str:
    marks_excerpt = [
        {
            "line": m.line_start,
            "type": m.mark_type,
            "covered": m.covered_text[:100],
            "comment": m.comment[:120],
        }
        for m in bundle.author_marks[:40]
    ]
    organism_rules = {
        "zebrafish": "Zebrafish nomenclature: genes/mRNA are lowercase (e.g. csf1ra, egr1); proteins and protein-signalling pathways are Title Case (e.g. Csf1ra, Egr1, Sema3e-Plxnd1, Hbegfa-Cd44b) — do NOT flag Title-case protein pathway names as wrong gene casing, and do NOT comment on italics in plain text.",
        "mouse": "Mouse nomenclature: genes Title Case (e.g. Csf1r, Egr1); proteins ALL CAPS (CSF1R, EGR1). Do NOT comment on italics in plain text.",
        "human": "Human nomenclature: genes and proteins ALL CAPS (e.g. CSF1R, EGR1). Do NOT comment on italics in plain text.",
    }.get(bundle.detected_organism, "Check species-appropriate gene vs protein capitalization consistency. Do NOT comment on italics in plain text.")

    mode_extra = ""
    if bundle.mode == DocumentMode.GRANT:
        mode_extra = (
            "GRANT PROPOSAL CHECKS: Check Specific Aims alignment, statistical power / sample-size justification, "
            "Sex as a Biological Variable (SABV), vertebrate animal/human ethics compliance, and authentication of key biological resources."
        )

    return f"""Audit the following biomedical {bundle.mode.value} section: **{section_name}**.

Document metadata:
- Detected model organism: {bundle.detected_organism} ({organism_rules})
- Predominant English spelling: {bundle.spelling_preference}
- Existing author marks to SKIP (and propagate style decisions from): {json.dumps(marks_excerpt, ensure_ascii=False)}
{mode_extra}

Check carefully for:
1. **Likely errors**: missing words or reagents (e.g. '10 mM' with no chemical name), wrong reagent typos ('DBPS' vs 'DPBS'), garbled edits, missing punctuation breaking sentences, missing citations after 'as previously described', wrong software/kit names, wrong legal Act names. Pay extra attention to lines tagged `RED_COPYEDIT` (journal copyeditor changes that may have introduced wording or gene-symbol errors).
2. **Inaccurate**: biological, factual, or methodological inaccuracies (e.g. calling protease inhibitors 'proteases', contradictory mutant descriptions, citing the wrong paper for a claim or software tool, overstated causal language).
3. **Small text fixes**: typos, grammar/agreement ('data was' vs 'data were', missing articles), awkward word order, instrument/software capitalization, US vs UK spelling drift.
4. **Consistency**: cluster names, transgene notations, gene-program names, abbreviations, hyphenation, units.

{FINDING_SCHEMA_DESC}

--- NUMBERED TEXT ({section_name}) ---
{chunk_text}
"""


def _extract_document_naming_inventory(bundle: DocumentBundle) -> dict[str, Any]:
    """Build a compact ground-truth naming inventory (transgenes, cell/niche labels, UK/US spelling)
    from body text so figure VLM passes immediately spot figure-vs-text mismatches.
    """
    import re
    from collections import Counter

    tg_counts: Counter[str] = Counter()
    tg_lines: dict[str, list[str]] = {}
    cell_terms: Counter[str] = Counter()
    tg_re = re.compile(r"\bTg\([^)]{2,45}\)")
    cell_re = re.compile(
        r"\b(?:[A-Za-z0-9]+(?:-like)?\s+cells?|microniches?|niches?|haem\w*|heme\w*|outflow\s+tract)\b",
        re.I,
    )
    for ln in bundle.lines:
        if ln.section == "References":
            continue
        for m in tg_re.finditer(ln.text):
            val = m.group(0)
            tg_counts[val] += 1
            tg_lines.setdefault(val, [])
            if len(tg_lines[val]) < 3:
                tg_lines[val].append(ln.line_id)
        for m in cell_re.finditer(ln.text):
            tok = re.sub(r"\s+", " ", m.group(0)).strip()
            cell_terms[tok] += 1

    return {
        "transgenes_in_text": [
            f"{tg} (x{cnt}, e.g. {', '.join(tg_lines[tg])})"
            for tg, cnt in tg_counts.most_common(12)
        ],
        "frequent_cell_and_domain_terms": [
            f"{term} (x{cnt})" for term, cnt in cell_terms.most_common(25)
        ],
    }


def build_figure_audit_prompt(
    figure: ExtractedFigure,
    bundle: DocumentBundle,
    tile_region_note: str = "",
) -> str:
    line_map = {ln.line_no: ln for ln in bundle.lines}
    citing_snippets: list[str] = []
    for lno in figure.citing_line_nos[:24]:
        # Include +/- 2 line context around each citation so full scientific claims are visible
        ctx = [
            f"[{line_map[k].line_id}] {line_map[k].text}"
            for k in range(lno - 2, lno + 3)
            if k in line_map
        ]
        if ctx:
            citing_snippets.append(" ".join(ctx))

    methods_n = [
        item
        for item in bundle.preflight_index.get("sample_size_ledger", [])
        if item.get("section") == "Methods"
    ][:25]

    inventory = _extract_document_naming_inventory(bundle)
    vec_text = "\n".join(figure.vector_text_lines[:260]) if figure.vector_text_lines else "(raster figure — zoom in and read EVERY visible label carefully from the attached high-resolution tile images)"
    region_hdr = f" — Region: {tile_region_note}" if tile_region_note else ""

    return f"""Carefully inspect the attached high-resolution zoomed image tile(s) of **{figure.label}** (Page {figure.page}{region_hdr}) and read EVERY visible word, gene symbol, transgene, axis label, color-key entry, and plot title. Cross-check against the figure legend, citing body text, document naming inventory, and Methods.

Document organism: {bundle.detected_organism} | Spelling preference: {bundle.spelling_preference}
Document naming inventory (ground truth from body text): {json.dumps(inventory, ensure_ascii=False)}

CHECK SPECIFICALLY FOR (scan panel-by-panel from left to right, top to bottom):
1. **Typos, truncations & missing spaces inside the figure**: axis labels, keys/legends (e.g. missing letters like 'Outflow ract', clipped text like 'ury epicardium', wrong gene/receptor digit like 'IL16R' vs 'IL6R', missing spaces like 'Epicardium1'), scale bars, colorbar labels.
2. **Gene / transgene / cell-type / spelling mismatches between figure and body text/legend**:
   - Gene symbol mismatches (e.g. 'ccl39.3' in figure vs 'ccl39.5' in text, or misspelled 'tnfsf1a' vs 'tnfrsf1a').
   - Wrong species capitalization inside the figure (for zebrafish: flag any ALL-CAPS gene like 'AXL' among lowercase zebrafish genes).
   - Cell-type & spelling mismatches against the inventory above (e.g. 'NK-cells' vs 'NK-like cells'; 'Heme' when text uses UK 'haem'; 'Tg(mpeg1.1-EGFP)' vs 'Tg(mpeg1:GFP)' in Methods/legend).
3. **Panel reference mismatches**: Does each panel cited in the body text below actually show the condition/gene described (e.g., citing homeostatic Fig. 3D instead of regenerating Fig. 3E, or citing Fig. 4F'/F'' for a gene not plotted in those panels)?
4. **Sample size (`n=`) and condition discrepancies** between the figure legend and Methods.
5. **Plot title accuracy** (e.g. title says 'niches' when the figure and legend describe 'microniches').

TINY-FONT RASTER OCR CAUTION: Do NOT invent single-letter typos inside tiny/blurry 4–5pt heatmap or dotplot gene lists (e.g. misreading `k` as `n` in `mertka` or `ly` as `loy` in `Phagolysosomal`). Only report a spelling typo inside a raster figure when the erroneous characters are unmistakably crisp at zoom; if slightly ambiguous, explicitly add "(verify at full resolution)".

All findings about the figure image/key/title itself should use `"category": "Figures"` and `"figure_ref": "{figure.label}"` (use `"Likely errors"` if a body-text sentence cites the wrong panel number).

{FINDING_SCHEMA_DESC}

--- FIGURE LEGEND ({figure.label}, lines L{figure.caption_line_start or '?'}–L{figure.caption_line_end or '?'}) ---
{figure.caption_text or '(no caption extracted)'}

--- EXTRACTED PDF VECTOR TEXT INSIDE FIGURE BOX ---
{vec_text}

--- BODY TEXT PARAGRAPHS CITING {figure.label} ---
{chr(10).join(citing_snippets) or '(no body citations found)'}

--- METHODS SAMPLE-SIZE LEDGER (for n= cross-checking) ---
{json.dumps(methods_n, ensure_ascii=False)}
"""


def build_cross_section_prompt(bundle: DocumentBundle) -> str:
    """Build a compact whole-document digest to detect cross-section scientific contradictions."""
    by_sec: dict[str, list[str]] = {}
    for ln in bundle.lines:
        if ln.section == "References":
            continue
        by_sec.setdefault(ln.section, []).append(f"[{ln.line_id}] {ln.text}")

    # Generous section budgets (modern open-source models have 128K-262K context) so middle Results/Methods
    # contradictions (e.g. null vs hypomorphic mutant descriptions, cell-count sums, panel refs) are never truncated
    digest_parts: list[str] = []
    for sec, sec_lines in by_sec.items():
        budget = 700 if sec in {"Results", "Methods"} else 260
        if len(sec_lines) > budget:
            half = budget // 2
            selected = sec_lines[:half] + ["... [middle lines omitted for cross-section digest] ..."] + sec_lines[-half:]
        else:
            selected = sec_lines
        digest_parts.append(f"=== {sec} ===\n" + "\n".join(selected))

    tables_summary = [
        {"table_id": t.table_id, "page": t.page, "headers": t.headers, "empty_columns": t.empty_columns, "sample_rows": t.rows[:4]}
        for t in bundle.tables[:10]
    ]

    mode_prompt = (
        "Also verify Specific Aims vs Research Strategy alignment, sample sizes/power, SABV, and budget/resource consistency."
        if bundle.mode == DocumentMode.GRANT
        else "Compare Abstract, Introduction, Results, Discussion, Methods, and Funding/Tables for biological, numerical, or methodological contradictions."
    )

    return f"""Perform a **cross-section scientific consistency audit** across this biomedical {bundle.mode.value}.
{mode_prompt}

Specifically hunt for:
1. **Contradictory biological claims** (e.g., describing a mutant as a complete null/lacking functional receptor in one section and hypomorphic in another).
2. **Numerical & arithmetic mismatches** (e.g., cell counts in Methods not summing to Results total without explanation; differing `n=` values between Abstract, Results, Legends, and Methods).
3. **Missing Grant IDs / Funding / Ethics / Accession details** (e.g., Grant IDs listed in text but missing from Funding table; missing IRB/IACUC approval numbers; promised GEO/GitHub links still private/missing).
4. **Inconsistent transgene / reagent / cluster / gene-programme naming across sections**.

{FINDING_SCHEMA_DESC}

--- SAMPLE-SIZE LEDGER ---
{json.dumps(bundle.preflight_index.get("sample_size_ledger", [])[:60], ensure_ascii=False)}

--- TABLES SUMMARY ---
{json.dumps(tables_summary, ensure_ascii=False)}

--- CROSS-SECTION DOCUMENT DIGEST ---
{chr(10).join(digest_parts)}
"""


def build_citation_semantic_prompt(
    bundle: DocumentBundle,
    verifications: list[CitationVerification],
) -> str:
    """Check whether in-text citations actually match the topic/content of the cited reference."""
    # Gather in-text sentences containing citations (Author et al., YYYY)
    import re

    # Match single-author, two-author, and et al. citations — including ones that wrap across a line break!
    cite_pat = re.compile(
        r"[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'\-]+\s*(?:et\s+al\.|and\s+[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'\-]+)?,\s*(?:19|20)\d{2}"
    )
    non_ref = [ln for ln in bundle.lines if ln.section != "References"]
    in_text_cites: list[str] = []
    covered_indices: set[int] = set()

    for idx, ln in enumerate(non_ref):
        pair_txt = ln.text + (" " + non_ref[idx + 1].text if idx + 1 < len(non_ref) else "")
        if cite_pat.search(ln.text) or (
            idx + 1 < len(non_ref)
            and cite_pat.search(pair_txt)
            and not cite_pat.search(non_ref[idx + 1].text)
        ):
            if idx in covered_indices:
                continue
            lo = max(0, idx - 2)
            hi = min(len(non_ref), idx + 3)
            for k in range(lo, hi):
                covered_indices.add(k)
            ctx_lines = [f"[{non_ref[k].line_id}] {non_ref[k].text}" for k in range(lo, hi)]
            in_text_cites.append(f"({ln.section}) " + " ".join(ctx_lines))

    ver_map = {v.ref_id: v for v in verifications}
    ref_blocks: list[str] = []
    for r in bundle.references[:160]:
        v = ver_map.get(r.ref_id)
        extra = ""
        if v and v.status in {"matched", "discrepancy"}:
            extra = (
                f" | API_VERIFIED: title='{v.matched_title}', year={v.matched_year}, "
                f"journal='{v.matched_journal}', authors={v.matched_authors[:8]}"
            )
            if v.matched_abstract:
                extra += f", abstract='{v.matched_abstract[:240]}...'"
        ref_blocks.append(f"[{r.ref_id}|L{r.line_start}-L{r.line_end}] {r.raw_text}{extra}")

    return f"""Perform a **semantic citation & reference-list accuracy audit**.

Check carefully for:
1. **Wrong paper cited for a claim or software tool** (category="Likely errors"):
   - Compare EVERY in-text citation context below against the ACTUAL title/topic of that cited reference in the Reference List!
   - Flag cases where the cited paper is about a different organ/pathway/tool than the sentence claims (e.g. citing a cell-segmentation paper for Plotly/Dash, a proteomics paper for a single-cell RNA R package, a cardiac paper under "Beyond the heart… gut… lung", or an unrelated gene paper for a ligand-receptor guidance pathway).
   - Also flag obvious duplicate citations in the same sentence or implausible archive years (e.g. a future year on an older Zenodo record).
2. **Bibliographic errors in the Reference list** (category="References"):
   - Wrong/transposed author names or initials (compare closely against `API_VERIFIED` `authors`!), wrong publication year, journal vs bioRxiv preprint mismatch, malformed page ranges/e-locators, capitalization errors ('mexican' -> 'Mexican'), missing punctuation.
   - Note whether each reference issue is confirmed by `API_VERIFIED` metadata or needs manual confirmation.

{FINDING_SCHEMA_DESC}

--- IN-TEXT CITATION CONTEXTS (±2 lines around each citation) ---
{chr(10).join(in_text_cites[:160])}

--- REFERENCE LIST (with optional PubMed/CrossRef metadata) ---
{chr(10).join(ref_blocks)}
"""
