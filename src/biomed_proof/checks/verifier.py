"""Anti-hallucination quote/line-number grounding gate, author-mark filter, and deduplicator."""

from __future__ import annotations

import re

from rapidfuzz import fuzz

from biomed_proof.models import (
    DocumentBundle,
    Finding,
    FindingCategory,
    Severity,
    VerificationStatus,
)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def _is_already_marked_by_author(finding: Finding, bundle: DocumentBundle) -> bool:
    """Return True if an existing PDF annotation or Word Track Change clearly covers this exact issue."""
    if not bundle.author_marks:
        return False
    f_quote = _norm(finding.exact_quote)
    if not f_quote or len(f_quote) < 4:
        return False

    for mark in bundle.author_marks:
        # Don't suppress propagation findings that explicitly cite an author mark
        if "existing unit mark" in finding.issue.lower() or "your marks" in finding.issue.lower():
            return False
        m_cov = _norm(mark.covered_text)
        if not m_cov:
            continue
        # Same line neighborhood AND overlapping text
        line_close = (
            finding.line_start is not None
            and mark.line_start is not None
            and abs(finding.line_start - mark.line_start) <= 2
        )
        if line_close and (f_quote in m_cov or m_cov in f_quote or fuzz.partial_ratio(f_quote, m_cov) >= 88):
            return True
    return False


def verify_and_deduplicate_findings(
    findings: list[Finding],
    bundle: DocumentBundle,
    drop_author_marked: bool = True,
) -> list[Finding]:
    """Ground every finding against the parsed DocumentBundle, re-anchor slight line drift,
    attach `.docx` paragraph indices for Word comment export, drop author-marked duplicates,
    and deduplicate overlapping findings across passes.
    """
    line_map = {ln.line_no: ln for ln in bundle.lines}
    all_lines = bundle.lines

    # Index figure vector text for figure-finding grounding
    fig_text_map: dict[str, str] = {}
    for fig in bundle.figures:
        joined = " ".join(fig.vector_text_lines + fig.vector_text_tokens + [fig.caption_text])
        fig_text_map[fig.label.lower()] = _norm(joined)

    verified: list[Finding] = []
    for f in findings:
        f_copy = f.model_copy(deep=True)

        # Skip issues already explicitly marked by the author
        if drop_author_marked and _is_already_marked_by_author(f_copy, bundle):
            continue

        # Drop LLM false-positive "should be italicized" claims on plain-text body lines
        # (plain text does not carry PDF font italic flags; only figures/capitalization are verifiable)
        if (
            f_copy.verification_status not in {VerificationStatus.DETERMINISTIC, VerificationStatus.VERIFIED_API}
            and not f_copy.figure_ref
            and re.search(r"\b(should|must|needs?\s+to)\s+be\s+italici[sz]ed\b", f_copy.issue, re.I)
        ):
            continue

        # Already deterministically or API-verified findings still get page & docx_para_idx enriched
        if f_copy.verification_status in {VerificationStatus.DETERMINISTIC, VerificationStatus.VERIFIED_API}:
            if f_copy.line_start in line_map:
                ln = line_map[f_copy.line_start]
                f_copy.page = f_copy.page or ln.page
                f_copy.docx_para_idx = ln.docx_para_idx
            verified.append(f_copy)
            continue

        quote_norm = _norm(f_copy.exact_quote)

        # Figure finding grounding
        if f_copy.category == FindingCategory.FIGURES and quote_norm:
            matched_fig = False
            for fig_lbl, fig_blob in fig_text_map.items():
                if quote_norm in fig_blob or fuzz.partial_ratio(quote_norm, fig_blob) >= 85:
                    f_copy.verification_status = VerificationStatus.VERIFIED_FIGURE
                    matched_fig = True
                    break
            # For raster figures (no embedded PDF vector text), trust VLM visual inspection of an existing figure
            if not matched_fig and f_copy.figure_ref:
                ref_low = f_copy.figure_ref.lower()
                for fig in bundle.figures:
                    if not fig.vector_text_lines and fig.label.lower() in ref_low:
                        f_copy.verification_status = VerificationStatus.VERIFIED_FIGURE
                        f_copy.page = f_copy.page or fig.page
                        matched_fig = True
                        break
            if matched_fig:
                if f_copy.line_start in line_map:
                    f_copy.page = f_copy.page or line_map[f_copy.line_start].page
                    f_copy.docx_para_idx = line_map[f_copy.line_start].docx_para_idx
                verified.append(f_copy)
                continue

        # Text quote grounding against claimed line window (+/- 5 lines), then whole doc search
        if quote_norm and len(quote_norm) >= 3:
            grounded = False
            # 1. Check claimed line window first
            if f_copy.line_start is not None:
                window = [
                    ln
                    for ln in all_lines
                    if (f_copy.line_start - 5) <= ln.line_no <= ((f_copy.line_end or f_copy.line_start) + 5)
                ]
                for ln in window:
                    if quote_norm in _norm(ln.text):
                        f_copy.line_start = ln.line_no
                        f_copy.line_end = ln.line_no
                        f_copy.page = ln.page
                        f_copy.docx_para_idx = ln.docx_para_idx
                        f_copy.verification_status = VerificationStatus.VERIFIED_EXACT
                        grounded = True
                        break
                if not grounded and window:
                    best_ln = max(window, key=lambda ln: fuzz.partial_ratio(quote_norm, _norm(ln.text)))
                    if fuzz.partial_ratio(quote_norm, _norm(best_ln.text)) >= 84:
                        f_copy.line_start = best_ln.line_no
                        f_copy.line_end = best_ln.line_no
                        f_copy.page = best_ln.page
                        f_copy.docx_para_idx = best_ln.docx_para_idx
                        f_copy.verification_status = VerificationStatus.VERIFIED_FUZZY
                        grounded = True

            # 2. Global re-anchoring if claimed line was off or missing
            if not grounded:
                for ln in all_lines:
                    if quote_norm in _norm(ln.text):
                        f_copy.line_start = ln.line_no
                        f_copy.line_end = ln.line_no
                        f_copy.page = ln.page
                        f_copy.docx_para_idx = ln.docx_para_idx
                        f_copy.verification_status = VerificationStatus.VERIFIED_EXACT
                        grounded = True
                        break

            if not grounded:
                f_copy.verification_status = VerificationStatus.UNVERIFIED
                if f_copy.line_start in line_map:
                    f_copy.page = f_copy.page or line_map[f_copy.line_start].page
                    f_copy.docx_para_idx = line_map[f_copy.line_start].docx_para_idx
        else:
            if f_copy.line_start in line_map:
                ln = line_map[f_copy.line_start]
                f_copy.page = f_copy.page or ln.page
                f_copy.docx_para_idx = ln.docx_para_idx

        verified.append(f_copy)

    # Deduplicate findings with same/adjacent line and high issue similarity
    deduped: list[Finding] = []
    for cand in verified:
        is_dup = False
        for existing in deduped:
            same_line = (
                cand.line_start is not None
                and existing.line_start is not None
                and abs(cand.line_start - existing.line_start) <= 1
            )
            same_fig = cand.figure_ref and existing.figure_ref and cand.figure_ref.lower() == existing.figure_ref.lower()
            same_consistency_term = (
                cand.category == FindingCategory.CONSISTENCY
                and existing.category == FindingCategory.CONSISTENCY
                and cand.exact_quote
                and existing.exact_quote
                and cand.exact_quote.strip().lower() == existing.exact_quote.strip().lower()
            )
            if same_consistency_term:
                is_dup = True
                # Prefer the explicit "X" should be "Y" phrasing over generic vs-count phrasing
                if "should be" in cand.issue.lower() and "should be" not in existing.issue.lower():
                    existing.issue = cand.issue
                    existing.line_start = cand.line_start
                    existing.line_end = cand.line_end
                break
            # Merge deterministic + LLM duplicates targeting the exact same line & overlapping quote
            # (also merge cross-category duplicates between Small text fixes and Consistency, e.g. Novaseq/NextGEM)
            c_q = _norm(cand.exact_quote)
            e_q = _norm(existing.exact_quote)
            same_or_paired_cat = (
                cand.category == existing.category
                or {cand.category, existing.category} == {FindingCategory.SMALL_TEXT_FIXES, FindingCategory.CONSISTENCY}
            )
            same_quote_on_line = (
                same_line
                and same_or_paired_cat
                and len(c_q) >= 4
                and len(e_q) >= 4
                and (c_q in e_q or e_q in c_q or fuzz.ratio(c_q, e_q) >= 82)
            )
            if same_quote_on_line:
                is_dup = True
                break
            if (same_line or same_fig) and fuzz.token_set_ratio(cand.issue.lower(), existing.issue.lower()) >= 72:
                is_dup = True
                # Keep higher-severity or better-verified version
                if cand.severity == Severity.HIGH and existing.severity != Severity.HIGH:
                    existing.severity = Severity.HIGH
                break
        if not is_dup:
            deduped.append(cand)

    # Sort deterministically by category order, then line number (no priority/severity clutter)
    cat_order = {
        FindingCategory.LIKELY_ERRORS: 0,
        FindingCategory.INACCURATE: 1,
        FindingCategory.FIGURES: 2,
        FindingCategory.SMALL_TEXT_FIXES: 3,
        FindingCategory.CONSISTENCY: 4,
        FindingCategory.REFERENCES: 5,
        FindingCategory.AUTHOR_QUERIES: 6,
    }
    deduped.sort(
        key=lambda f: (
            cat_order.get(f.category, 9),
            f.line_start if f.line_start is not None else 999999,
        )
    )
    for i, f in enumerate(deduped, start=1):
        f.id = f"F{i:03d}"
    return deduped
