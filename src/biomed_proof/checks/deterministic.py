"""Deterministic zero-hallucination pre-flight indexer and consistency checks
for biomedical manuscripts, journal proofs, and grant proposals.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from biomed_proof.models import (
    DocumentBundle,
    Finding,
    FindingCategory,
    Severity,
    TextLine,
    VerificationStatus,
)

# UK vs US spelling pairs common in biomedical papers
UK_US_PAIRS: list[tuple[str, str]] = [
    ("anaesthetised", "anesthetized"),
    ("anaesthetised", "anesthetised"),
    ("anaesthesia", "anesthesia"),
    ("haem", "heme"),
    ("haematopoietic", "hematopoietic"),
    ("orthologues", "orthologs"),
    ("orthologue", "ortholog"),
    ("normalised", "normalized"),
    ("normalisation", "normalization"),
    ("deparaffinised", "deparaffinized"),
    ("polarisation", "polarization"),
    ("characterised", "characterized"),
    ("localised", "localized"),
    ("colocalising", "colocalizing"),
    ("colocalised", "colocalized"),
    ("labelled", "labeled"),
    ("labelling", "labeling"),
    ("tumour", "tumor"),
    ("tumours", "tumors"),
    ("colour", "color"),
    ("analyse", "analyze"),
    ("analysed", "analyzed"),
    ("programme", "program"),
    ("programmes", "programs"),
    ("fibre", "fiber"),
    ("centre", "center"),
    ("neighbour", "neighbor"),
    ("neighbours", "neighbors"),
    ("modelling", "modeling"),
]

# Known biomedical software / reagent canonical capitalizations
CANONICAL_TERMS: dict[str, str] = {
    "github": "GitHub",
    "numpy": "NumPy",
    "anndata": "AnnData",
    "omnipath": "OmniPath",
    "biomartserver": "BioMart",
    "novaseq": "NovaSeq",
    "scipy": "SciPy",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "scanpy": "Scanpy",
    "seurat": "Seurat",
    "cellranger": "Cell Ranger",
    "zen blue": "ZEN Blue",
    "nf-kb": "NF-κB",
}

# Variant term families to check for internal consistency
CONSISTENCY_GROUPS: list[tuple[str, list[str]]] = [
    ("cardio-immune vs cardiac-immune", ["cardio-immune", "cardiac-immune"]),
    ("time point vs timepoint", ["time point", "timepoint"]),
    ("sub-population vs subpopulation", ["sub-population", "subpopulation"]),
    ("cryo-injured vs cryoinjured", ["cryo-injured", "cryoinjured"]),
    ("heat map vs heatmap", ["heat map", "heatmap"]),
    ("scRNA-seq vs scRNAseq", ["scRNA-seq", "scRNAseq"]),
    ("Next GEM vs NextGEM", ["Next GEM", "NextGEM"]),
    ("data was vs data were", ["data was", "data were"]),
    ("focused vs focussed", ["focused", "focussed"]),
    ("10× vs 10X", ["10×", "10X"]),
]

ORGANISM_MARKERS: dict[str, list[str]] = {
    "zebrafish": ["zebrafish", "danio rerio", "dpf", "hpf", "mpeg1", "cryoinjur"],
    "mouse": ["mus musculus", "c57bl/6", "mice", "murine", "balb/c"],
    "human": ["homo sapiens", "patients", "clinical cohort", "irb", "biobank"],
    "rat": ["rattus norvegicus", "wistar", "sprague-dawley"],
    "drosophila": ["drosophila", "melanogaster"],
}


def _detect_organism(full_text_lower: str) -> str:
    scores: dict[str, int] = {}
    for org, markers in ORGANISM_MARKERS.items():
        scores[org] = sum(len(re.findall(re.escape(m), full_text_lower)) for m in markers)
    best = max(scores.items(), key=lambda kv: kv[1])
    return best[0] if best[1] >= 2 else "unknown"


def _detect_spelling_preference(lines: list[TextLine]) -> tuple[str, list[dict[str, Any]]]:
    uk_hits: list[tuple[int, str, str]] = []
    us_hits: list[tuple[int, str, str]] = []
    for ln in lines:
        if ln.section == "References":
            continue
        low = ln.text.lower()
        for uk, us in UK_US_PAIRS:
            if uk == us:
                continue
            if re.search(rf"\b{re.escape(uk)}\b", low):
                uk_hits.append((ln.line_no, uk, ln.text))
            if re.search(rf"\b{re.escape(us)}\b", low):
                us_hits.append((ln.line_no, us, ln.text))

    if not uk_hits and not us_hits:
        return "unknown", []
    if len(uk_hits) > len(us_hits) * 1.5:
        pref = "UK"
        drift = [{"line_no": l, "word": w, "expected_style": "UK"} for l, w, _ in us_hits]
    elif len(us_hits) > len(uk_hits) * 1.5:
        pref = "US"
        drift = [{"line_no": l, "word": w, "expected_style": "US"} for l, w, _ in uk_hits]
    else:
        pref = "mixed"
        drift = (
            [{"line_no": l, "word": w, "expected_style": "consistent UK/US"} for l, w, _ in uk_hits[:8]]
            + [{"line_no": l, "word": w, "expected_style": "consistent UK/US"} for l, w, _ in us_hits[:8]]
        )
    return pref, drift


def _extract_abbreviations(lines: list[TextLine]) -> dict[str, Any]:
    """Track defined abbreviations and flag undefined or multiply-defined ones."""
    def_pat = re.compile(r"([A-Za-z][A-Za-z0-9\-\s]{3,60}?)\s*\(([A-Z][A-Za-z0-9\-]{1,10})\)")
    use_pat = re.compile(r"\b([A-Z]{2,8})\b")
    common_ignore = {
        "DNA", "RNA", "PCR", "PBS", "BSA", "GFP", "RFP", "EGFP", "DAPI", "USA", "UK",
        "NIH", "BHF", "MRC", "ERC", "ANOVA", "SD", "SEM", "IQR", "URL", "DOI", "GEO",
        "PDF", "FIG", "TABLE", "UMAP", "PCA", "FDR", "GO", "KEGG", "QC", "WT", "KO",
        "II", "III", "IV", "VI", "ORCID", "AQ", "NCBI", "EBI",
    }

    definitions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    first_use: dict[str, int] = {}
    counts: Counter[str] = Counter()

    for ln in lines:
        if ln.section in {"References", "Title & Front Matter"}:
            continue
        for m in def_pat.finditer(ln.text):
            abbr = m.group(2)
            definitions[abbr].append({"line_no": ln.line_no, "expansion": m.group(1).strip()})
        for m in use_pat.finditer(ln.text):
            tok = m.group(1)
            if tok in common_ignore:
                continue
            counts[tok] += 1
            first_use.setdefault(tok, ln.line_no)

    undefined = [
        {"abbr": abbr, "first_line": first_use[abbr], "count": cnt}
        for abbr, cnt in counts.most_common(40)
        if cnt >= 2 and abbr not in definitions
    ]
    used_before_defined = []
    for abbr, defs in definitions.items():
        first_def_line = min(d["line_no"] for d in defs)
        if abbr in first_use and first_use[abbr] < first_def_line:
            used_before_defined.append(
                {"abbr": abbr, "first_use_line": first_use[abbr], "defined_line": first_def_line}
            )
    return {
        "defined_count": len(definitions),
        "undefined_repeated": undefined[:20],
        "used_before_defined": used_before_defined[:15],
    }


def _extract_sample_size_ledger(lines: list[TextLine]) -> list[dict[str, Any]]:
    """Extract all n = ..., cell counts, and cohort sizes by section for cross-section checks."""
    n_pat = re.compile(r"\b(n\s*=\s*\d+(?:\s*[-–]\s*\d+)?(?:\s+[a-zA-Z\-]+){0,4})", re.I)
    cells_pat = re.compile(r"\b(\d{3,6}\s+(?:high[- ]quality\s+)?cells)\b", re.I)
    ledger: list[dict[str, Any]] = []
    for ln in lines:
        if ln.section == "References":
            continue
        for m in n_pat.finditer(ln.text):
            ledger.append({"line_no": ln.line_no, "section": ln.section, "match": m.group(1), "context": ln.text[:160]})
        for m in cells_pat.finditer(ln.text):
            ledger.append({"line_no": ln.line_no, "section": ln.section, "match": m.group(1), "context": ln.text[:160]})
    return ledger[:120]


def _extract_consistency_conflicts(bundle: DocumentBundle) -> list[dict[str, Any]]:
    """Detect inconsistent spellings, hyphenations, case variants, and unit styles."""
    conflicts: list[dict[str, Any]] = []

    body_lines = [ln for ln in bundle.lines if ln.section != "References"]

    # 1. Predefined consistency groups
    for label, variants in CONSISTENCY_GROUPS:
        found: dict[str, list[int]] = {}
        for var in variants:
            pat = re.compile(rf"(?<!\w){re.escape(var)}(?!\w)")
            hits = [ln.line_no for ln in body_lines if pat.search(ln.text)]
            if hits:
                found[var] = hits[:12]
        if len(found) >= 2:
            conflicts.append({"group": label, "variants": found})

    # 2. Case-variant detection for CamelCase/mixed-case biomedical tools & packages (e.g. Cell2location)
    word_variants: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for ln in body_lines:
        for tok in re.findall(r"\b[A-Za-z][A-Za-z0-9\-]{3,28}\b", ln.text):
            if any(c.isupper() for c in tok[1:]) or tok.lower() in CANONICAL_TERMS:
                word_variants[tok.lower()][tok].append(ln.line_no)

    for low_key, case_map in word_variants.items():
        if len(case_map) >= 2:
            # Skip normal sentence-start capitalization ("Method" vs "method")
            non_title = {k for k in case_map if k != k.capitalize() and k != k.lower()}
            if non_title or low_key in CANONICAL_TERMS:
                conflicts.append(
                    {
                        "group": f"Case variants for '{low_key}'",
                        "variants": {k: v[:8] for k, v in case_map.items()},
                    }
                )

    # 3. Unit consistency: ml vs mL
    ml_lower = [ln.line_no for ln in body_lines if re.search(r"\b\d+(?:\.\d+)?\s*(?:mg/|µg/|ug/)?ml\b", ln.text)]
    ml_upper = [ln.line_no for ln in body_lines if re.search(r"\b\d+(?:\.\d+)?\s*(?:mg/|µg/|ug/)?mL\b", ln.text)]
    if ml_lower and ml_upper:
        conflicts.append({"group": "ml vs mL units", "variants": {"ml": ml_lower[:10], "mL": ml_upper[:10]}})

    # 4. Panel range style: "Fig. 5A-B" vs "Fig. 5A,B"
    hyphen_panels = [ln.line_no for ln in body_lines if re.search(r"Fig\.\s*S?\d+[A-Z]\s*-\s*[A-Z]", ln.text)]
    comma_panels = [ln.line_no for ln in body_lines if re.search(r"Fig\.\s*S?\d+[A-Z],[A-Z]", ln.text)]
    if hyphen_panels and comma_panels:
        conflicts.append(
            {
                "group": "Panel range punctuation (hyphen vs comma)",
                "variants": {"hyphen (e.g. Fig. 5A-B)": hyphen_panels[:8], "comma (e.g. Fig. 5A,B)": comma_panels[:8]},
            }
        )

    return conflicts


def build_preflight_index(bundle: DocumentBundle) -> dict[str, Any]:
    """Build the full deterministic preflight index saved to `preflight_index.json`."""
    full_text = "\n".join(ln.text for ln in bundle.lines if ln.section != "References")
    organism = _detect_organism(full_text.lower())
    spelling_pref, spelling_drift = _detect_spelling_preference(bundle.lines)
    abbreviations = _extract_abbreviations(bundle.lines)
    sample_ledger = _extract_sample_size_ledger(bundle.lines)
    consistency = _extract_consistency_conflicts(bundle)

    # Check figures vs captions
    fig_summary = [
        {
            "figure_id": f.figure_id,
            "label": f.label,
            "page": f.page,
            "tile_count": len(f.tiles),
            "vector_token_count": len(f.vector_text_tokens),
            "citing_line_count": len(f.citing_line_nos),
        }
        for f in bundle.figures
    ]

    empty_table_cols = [
        {"table_id": t.table_id, "page": t.page, "empty_columns": t.empty_columns}
        for t in bundle.tables
        if t.empty_columns
    ]

    unanswered_aqs = [aq.aq_id for aq in bundle.author_queries if not aq.has_reply]

    return {
        "detected_organism": organism,
        "spelling_preference": spelling_pref,
        "spelling_drift": spelling_drift[:30],
        "abbreviations": abbreviations,
        "sample_size_ledger": sample_ledger,
        "consistency_conflicts": consistency,
        "figures_summary": fig_summary,
        "empty_table_columns": empty_table_cols,
        "author_marks_count": len(bundle.author_marks),
        "author_queries_total": len(bundle.author_queries),
        "unanswered_author_queries": unanswered_aqs,
        "reference_count": len(bundle.references),
    }


def run_deterministic_findings(bundle: DocumentBundle) -> list[Finding]:
    """Generate high-confidence deterministic findings before any LLM call."""
    findings: list[Finding] = []
    idx = 0

    def _add(
        category: FindingCategory,
        severity: Severity,
        issue: str,
        suggested_fix: str = "",
        line_start: int | None = None,
        line_end: int | None = None,
        page: int | None = None,
        figure_ref: str | None = None,
        exact_quote: str = "",
    ) -> None:
        nonlocal idx
        idx += 1
        findings.append(
            Finding(
                id=f"DET-{idx:03d}",
                category=category,
                severity=severity,
                line_start=line_start,
                line_end=line_end or line_start,
                page=page,
                figure_ref=figure_ref,
                exact_quote=exact_quote,
                issue=issue,
                suggested_fix=suggested_fix,
                verification_status=VerificationStatus.DETERMINISTIC,
                source_pass="deterministic",
            )
        )

    for ln in bundle.lines:
        txt = ln.text
        is_ref = ln.section == "References"

        # 1. Common biomedical reagent / formatting typos (handles 1×DBPS, 1xDBPS, DBPS)
        if re.search(r"(?:^|[^A-Za-z]|[0-9][x×])DBPS\b", txt):
            _add(
                FindingCategory.LIKELY_ERRORS,
                Severity.HIGH,
                "Possible buffer typo: 'DBPS' instead of 'DPBS' (Dulbecco's PBS).",
                "Change 'DBPS' to 'DPBS'.",
                line_start=ln.line_no,
                page=ln.page,
                exact_quote="DBPS",
            )

        # Bare molarity before slash/comma with missing chemical name, e.g. "1×HBSS/10 mM/0.25% BSA"
        m_molar = re.search(r"(\d+(?:\.\d+)?\s*[mnµu]M\s*/)", txt)
        if m_molar and not is_ref:
            _add(
                FindingCategory.LIKELY_ERRORS,
                Severity.HIGH,
                f"Concentration '{m_molar.group(1).strip()}' appears to be missing a reagent/buffer name (e.g., HEPES).",
                "Specify the reagent name after the concentration.",
                line_start=ln.line_no,
                page=ln.page,
                exact_quote=m_molar.group(1).strip(),
            )

        # Stray degree sign on non-temperature count (e.g., "top 30° of")
        m_deg = re.search(r"\b(top\s+\d+°|\d+°\s+of\b)", txt, re.I)
        if m_deg and not is_ref:
            _add(
                FindingCategory.LIKELY_ERRORS,
                Severity.HIGH,
                f"Stray degree symbol in '{m_deg.group(1)}' (likely missing a noun such as 'genes' or 'features').",
                "Remove the stray degree sign and supply the intended noun.",
                line_start=ln.line_no,
                page=ln.page,
                exact_quote=m_deg.group(1),
            )

        # Leftover template token "undefined"
        if re.search(r"\bundefined\b", txt) and not is_ref:
            _add(
                FindingCategory.LIKELY_ERRORS,
                Severity.HIGH,
                "Leftover template artifact 'undefined' appears in the text.",
                "Remove or replace 'undefined' with the intended attribution/value.",
                line_start=ln.line_no,
                page=ln.page,
                exact_quote="undefined",
            )

        # "as previously described." with no citation
        if re.search(r"as\s+previously\s+described\s*\.", txt, re.I) and not is_ref:
            _add(
                FindingCategory.LIKELY_ERRORS,
                Severity.HIGH,
                "Statement 'as previously described.' has no accompanying citation.",
                "Add the reference for the previously described protocol.",
                line_start=ln.line_no,
                page=ln.page,
                exact_quote="as previously described.",
            )

        # Non-chronological multi-year citation for same author (e.g., "Author et al., 2019, 2016")
        m_yr = re.search(r"([A-Z][A-Za-zÀ-ÖØ-öø-ÿ'\-]+\s+et\s+al\.,\s*)((?:19|20)\d{2}),\s*((?:19|20)\d{2})", txt)
        if m_yr and int(m_yr.group(2)) > int(m_yr.group(3)) and not is_ref:
            _add(
                FindingCategory.SMALL_TEXT_FIXES,
                Severity.LOW,
                f"Citation years appear out of chronological order: '{m_yr.group(0)}'.",
                f"Reorder to '{m_yr.group(1)}{m_yr.group(3)}, {m_yr.group(2)}'.",
                line_start=ln.line_no,
                page=ln.page,
                exact_quote=m_yr.group(0),
            )

        # Duplicate identical author-year citation on the same line
        if not is_ref:
            cites = re.findall(r"[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'\-]+\s+et\s+al\.,\s*(?:19|20)\d{2}", txt)
            dup_cites = [c for c, cnt in Counter(cites).items() if cnt >= 2]
            for dc in dup_cites:
                _add(
                    FindingCategory.SMALL_TEXT_FIXES,
                    Severity.LOW,
                    f"Duplicate citation '{dc}' appears twice in close proximity.",
                    "Remove the redundant citation.",
                    line_start=ln.line_no,
                    page=ln.page,
                    exact_quote=dc,
                )

        # Canonical software/reagent capitalization check (ignore URLs like https://github.com/...)
        if not is_ref:
            txt_no_urls = re.sub(r"https?://\S+", "", txt)
            for low_term, canonical in CANONICAL_TERMS.items():
                m_c = re.search(rf"(?<!\w)({re.escape(low_term)})(?!\w)", txt_no_urls, re.I)
                if m_c and m_c.group(1) != canonical:
                    _add(
                        FindingCategory.CONSISTENCY,
                        Severity.LOW,
                        f"Non-standard capitalization/symbol '{m_c.group(1)}'.",
                        f"Use standard form '{canonical}'.",
                        line_start=ln.line_no,
                        page=ln.page,
                        exact_quote=m_c.group(1),
                    )

        # Reference formatting checks (stray period before word, malformed e-locator)
        if is_ref:
            m_dot = re.search(r"(?:\s|^)(\.[A-Za-z]{2,})", txt)
            if m_dot and not re.match(r"^\.e\d+", m_dot.group(1), re.I):
                _add(
                    FindingCategory.REFERENCES,
                    Severity.LOW,
                    f"Possible stray leading full stop in reference: '{m_dot.group(1)}'.",
                    f"Remove stray leading period before '{m_dot.group(1)[1:]}'.",
                    line_start=ln.line_no,
                    page=ln.page,
                    exact_quote=m_dot.group(1),
                )
            m_eloc = re.search(r"(\d{3,5})-(\d{3,5})\.e\1\b", txt)
            if m_eloc:
                _add(
                    FindingCategory.REFERENCES,
                    Severity.MEDIUM,
                    f"Likely malformed e-locator '{m_eloc.group(0)}' (repeats start page {m_eloc.group(1)} after '.e').",
                    "Verify the exact e-locator (e.g., '.e6') against the published article.",
                    line_start=ln.line_no,
                    page=ln.page,
                    exact_quote=m_eloc.group(0),
                )

    # 2. Empty table columns (e.g., Funding table missing Grant IDs)
    for tbl in bundle.tables:
        if tbl.empty_columns:
            _add(
                FindingCategory.LIKELY_ERRORS,
                Severity.HIGH,
                f"Table {tbl.table_id} (p.{tbl.page}) has completely empty column(s): {', '.join(tbl.empty_columns)}.",
                "Populate the missing column values (e.g., Grant IDs) before final submission.",
                page=tbl.page,
            )

    # 3. UK vs US spelling drift from preflight
    pref = bundle.preflight_index.get("spelling_preference", "unknown")
    drift_items = bundle.preflight_index.get("spelling_drift", [])
    if pref in {"UK", "US"} and drift_items:
        grouped_words: dict[str, list[int]] = defaultdict(list)
        for d in drift_items:
            grouped_words[d["word"]].append(d["line_no"])
        for word, lnos in list(grouped_words.items())[:12]:
            line_str = ", ".join(f"L{n}" for n in lnos[:6])
            _add(
                FindingCategory.CONSISTENCY,
                Severity.LOW,
                f"Spelling variant '{word}' ({line_str}) conflicts with the document's predominant {pref} English style.",
                f"Standardize '{word}' to {pref} spelling for consistency.",
                line_start=lnos[0],
                exact_quote=word,
            )

    # 4. Global consistency conflicts from preflight
    for conflict in bundle.preflight_index.get("consistency_conflicts", []):
        grp = conflict["group"]
        var_desc = "; ".join(
            f"'{k}' ({', '.join(f'L{n}' for n in v[:4])})"
            for k, v in conflict["variants"].items()
        )
        first_line = next(iter(conflict["variants"].values()))[0]
        _add(
            FindingCategory.CONSISTENCY,
            Severity.LOW,
            f"Inconsistent usage ({grp}): {var_desc}.",
            "Standardize to a single consistent form throughout text and figures.",
            line_start=first_line,
        )

    # 5. Author-mark style propagation (e.g., if author changed 'l' -> 'L' or 'ml' -> 'mL')
    ml_fix_marked = any(
        ("ml" in (m.covered_text + " " + m.comment).lower() or " l" in (m.covered_text + " " + m.comment).lower())
        and ("mL" in m.comment or "L" in m.comment)
        for m in bundle.author_marks
    )
    if ml_fix_marked:
        marked_lines = {m.line_start for m in bundle.author_marks if m.line_start is not None}
        for ln in bundle.lines:
            if ln.section == "References" or ln.line_no in marked_lines:
                continue
            m_ml = re.search(r"\b(\d+(?:\.\d+)?\s*(?:mg/|µg/|ug/)?ml)\b", ln.text)
            if m_ml:
                _add(
                    FindingCategory.CONSISTENCY,
                    Severity.MEDIUM,
                    f"Based on your existing unit mark ('l' → 'L'), '{m_ml.group(1)}' also uses lowercase 'ml'.",
                    f"Update '{m_ml.group(1)}' to uppercase 'mL' for consistency with your other proof marks.",
                    line_start=ln.line_no,
                    page=ln.page,
                    exact_quote=m_ml.group(1),
                )

    # 6. Unanswered Author Queries
    unanswered = [aq for aq in bundle.author_queries if not aq.has_reply]
    if unanswered:
        ids = ", ".join(aq.aq_id for aq in unanswered)
        _add(
            FindingCategory.AUTHOR_QUERIES,
            Severity.HIGH,
            f"Unanswered journal Author Queries detected: {ids}.",
            "Provide explicit responses to each unanswered Author Query before returning the proof.",
            page=unanswered[0].page,
        )

    return findings
