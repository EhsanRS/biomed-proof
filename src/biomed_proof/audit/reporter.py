"""Multi-format report exporters: Markdown, CSV, JSON, and native Word (.docx) margin comments."""

from __future__ import annotations

import csv
import re
import shutil
from pathlib import Path

import pymupdf as fitz
from docx import Document
from rapidfuzz import fuzz

from biomed_proof.models import (
    AuditReport,
    DocumentBundle,
    Finding,
    FindingCategory,
    VerificationStatus,
)

# XML 1.0 forbids control characters below 0x20 except tab (0x09), LF (0x0A), CR (0x0D)
_ILLEGAL_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def _xml_safe(text: str) -> str:
    return _ILLEGAL_XML_CHARS_RE.sub("", text or "")


def _format_loc(f: Finding) -> str:
    parts: list[str] = []
    if f.figure_ref:
        parts.append(f.figure_ref)
    if f.line_start is not None and f.line_start > 0:
        if f.line_end and f.line_end != f.line_start:
            parts.append(f"L{f.line_start}–{f.line_end}")
        else:
            parts.append(f"L{f.line_start}")
    elif f.page is not None:
        parts.append(f"p.{f.page}")
    return ", ".join(parts) if parts else "General"


def _format_note(f: Finding) -> str:
    """Return a clean, direct single-line note without verbose boilerplate."""
    issue = (f.issue or "").strip()
    fix = (f.suggested_fix or "").strip()
    if fix and fix.lower() not in issue.lower():
        sep = " " if issue.endswith((".", "!", "?")) else ". "
        return f"{issue}{sep}{fix}"
    return issue


def export_markdown(report: AuditReport, out_path: Path | None = None) -> str:
    """Render a clean, direct biomedical audit report in Markdown (no priority/severity clutter)."""
    ln_note = (
        "Line numbers are the proof's margin numbers."
        if report.has_existing_line_numbers
        else "Line numbers match the generated `line_numbered.pdf`."
    )
    ref_note = (
        "References were checked against CrossRef and PubMed (metadata only)."
        if report.online_ref_check_enabled
        else "Reference details were not looked up online; confirm before changing."
    )

    lines: list[str] = [
        f"# {report.source_file}",
        "",
        f"{ln_note} {ref_note}",
        "",
    ]

    grouped: dict[FindingCategory, list[Finding]] = {cat: [] for cat in FindingCategory}
    for f in report.findings:
        grouped[f.category].append(f)

    for cat in FindingCategory:
        items = grouped[cat]
        if not items:
            continue
        lines.append(f"## {cat.value}")
        lines.append("")
        for f in items:
            loc = _format_loc(f)
            note = _format_note(f)
            suffix = " *(confirm manually)*" if f.verification_status == VerificationStatus.UNVERIFIED else ""
            lines.append(f"- **{loc}:** {note}{suffix}")
        lines.append("")

    if not report.findings:
        lines.append("_No issues detected._\n")

    md = "\n".join(lines).strip() + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
    return md


def export_csv(report: AuditReport, out_path: Path) -> Path:
    """Export findings as a clean structured CSV spreadsheet."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "Category",
                "Location",
                "Page",
                "Figure",
                "Note",
                "Exact Quote",
                "Status",
            ]
        )
        for f in report.findings:
            writer.writerow(
                [
                    f.category.value,
                    _format_loc(f),
                    f.page or "",
                    f.figure_ref or "",
                    _format_note(f),
                    f.exact_quote,
                    f.verification_status.value,
                ]
            )
    return out_path


def _build_base_docx_from_bundle(bundle: DocumentBundle) -> Document:
    """When input was a PDF, create a clean line-numbered Word Document for native margin comments."""
    doc = Document()
    doc.add_heading(_xml_safe(f"Annotated Audit Copy — {Path(bundle.source_path).name}"), level=1)
    doc.add_paragraph(
        "Generated from PDF input with canonical line numbers so each audit finding appears as a native Word margin comment."
    )
    last_section = None
    for ln in bundle.lines:
        if ln.section != last_section:
            doc.add_heading(_xml_safe(ln.section), level=2)
            last_section = ln.section
        doc.add_paragraph(_xml_safe(f"[{ln.line_id}] {ln.text}"))
    return doc


def _match_finding_to_paragraph_index(
    finding: Finding,
    para_texts: list[str],
    bundle: DocumentBundle,
) -> int:
    """Locate the best paragraph index in `doc.paragraphs` for anchoring a Word comment."""
    # 1. Direct paragraph index preserved during .docx ingestion
    if (
        bundle.source_format == "docx"
        and finding.docx_para_idx is not None
        and 0 <= finding.docx_para_idx < len(para_texts)
        and para_texts[finding.docx_para_idx].strip()
    ):
        return finding.docx_para_idx

    # 2. If generated from PDF, match `[L###]` prefix directly
    if bundle.source_format == "pdf" and finding.line_start is not None:
        tag = f"[L{finding.line_start}]"
        for idx, pt in enumerate(para_texts):
            if pt.startswith(tag):
                return idx

    # 3. Exact or fuzzy match on exact_quote (or line text)
    probe = finding.exact_quote.strip().lower()
    if not probe and finding.line_start is not None:
        line_map = {ln.line_no: ln.text for ln in bundle.lines}
        probe = line_map.get(finding.line_start, "").strip().lower()[:120]

    if probe and len(probe) >= 4:
        for idx, pt in enumerate(para_texts):
            if probe in pt.lower():
                return idx
        best_idx = 0
        best_score = 0.0
        for idx, pt in enumerate(para_texts):
            if not pt.strip():
                continue
            sc = fuzz.partial_ratio(probe, pt.lower())
            if sc > best_score:
                best_score = sc
                best_idx = idx
        if best_score >= 72.0:
            return best_idx

    # Fallback: first non-empty paragraph (general document-level comment)
    for idx, pt in enumerate(para_texts):
        if pt.strip():
            return idx
    return 0


def export_annotated_docx(
    bundle: DocumentBundle,
    report: AuditReport,
    out_docx_path: Path,
    comment_author: str = "biomed-proof",
) -> Path:
    """Export a Microsoft Word-compliant `.docx` with every finding added as a native margin comment.

    Uses `python-docx >= 1.2.0`'s official `Document.add_comment()` (backed by `lxml`) so all
    OOXML namespaces, `[Content_Types].xml`, relationships, existing formatting, figures, tables,
    and existing author comments remain 100% valid in Microsoft Word, LibreOffice, and Google Docs.
    """
    out_docx_path.parent.mkdir(parents=True, exist_ok=True)

    if bundle.source_format == "docx" and Path(bundle.source_path).exists():
        temp_copy = out_docx_path.with_suffix(".tmp_orig.docx")
        shutil.copy2(bundle.source_path, temp_copy)
        try:
            doc = Document(str(temp_copy))
        finally:
            temp_copy.unlink(missing_ok=True)
    else:
        doc = _build_base_docx_from_bundle(bundle)

    paragraphs = list(doc.paragraphs)
    if not paragraphs:
        paragraphs = [doc.add_paragraph("Audit Findings")]
    para_texts = [p.text for p in paragraphs]

    for f in report.findings:
        p_idx = _match_finding_to_paragraph_index(f, para_texts, bundle)
        target_p = paragraphs[min(p_idx, len(paragraphs) - 1)]

        # `add_comment` requires at least one Run in the target paragraph
        runs = list(target_p.runs)
        if not runs:
            runs = [target_p.add_run(target_p.text or " ")]

        loc = _format_loc(f)
        comment_lines = [
            f"[{f.category.value} · {loc}]",
            _format_note(f),
        ]
        if f.verification_status == VerificationStatus.UNVERIFIED:
            comment_lines.append("(confirm manually)")

        comment_body = _xml_safe("\n".join(comment_lines))
        doc.add_comment(
            runs=runs,
            text=comment_body,
            author=_xml_safe(comment_author),
            initials="BP",
        )

    doc.save(str(out_docx_path))
    return out_docx_path


# Category highlight/annotation colors (RGB 0..1) matching editorial proofing conventions
_PDF_ANNOT_COLORS: dict[FindingCategory, tuple[float, float, float]] = {
    FindingCategory.LIKELY_ERRORS: (0.94, 0.32, 0.32),     # proofreader red/coral
    FindingCategory.INACCURATE: (0.86, 0.22, 0.42),        # crimson
    FindingCategory.FIGURES: (0.96, 0.65, 0.16),           # amber
    FindingCategory.SMALL_TEXT_FIXES: (0.30, 0.62, 0.94),  # editorial blue
    FindingCategory.CONSISTENCY: (0.95, 0.84, 0.25),       # highlight yellow
    FindingCategory.REFERENCES: (0.18, 0.74, 0.64),        # teal
    FindingCategory.AUTHOR_QUERIES: (0.64, 0.42, 0.92),    # violet
}


def _normalize_fig_key_simple(label: str | None) -> str:
    if not label:
        return ""
    m = re.search(r"(s?\d+)", label, re.I)
    if not m:
        return label.strip().lower()
    is_supp = "supp" in label.lower() or "extended" in label.lower() or m.group(1).lower().startswith("s")
    num = m.group(1).lower().lstrip("s")
    return f"figs{num}" if is_supp else f"fig{num}"


def _find_best_line_and_quads(
    doc: fitz.Document,
    f: Finding,
    lines_by_page_no: dict[tuple[int, int], list],
    lines_by_no: dict[int, list],
) -> tuple[int | None, list | None, fitz.Rect | None]:
    """Locate the exact PDF page and highlight quads for a text finding.

    Searches candidate lines matching (page, line_no) and +/- 2 neighboring lines, prioritizing
    lines that actually contain `f.exact_quote` so duplicate line numbers or slight margin-number
    offsets never misplace a highlight.
    """
    if f.line_start is None or f.line_start <= 0:
        return None, None, None

    probe = (f.exact_quote or "").strip()
    l_end = f.line_end if (f.line_end and f.line_end >= f.line_start) else f.line_start

    # Gather candidate TextLine objects around [line_start..line_end], preferring exact page match
    candidates: list = []
    for delta in (0, -1, 1, -2, 2):
        for target_no in range(f.line_start + delta, l_end + delta + 1):
            if f.page is not None:
                candidates.extend(lines_by_page_no.get((f.page, target_no), []))
            candidates.extend(lines_by_no.get(target_no, []))

    # Deduplicate preserving priority order
    seen: set[int] = set()
    uniq_candidates = []
    for c in candidates:
        key = id(c)
        if key not in seen:
            seen.add(key)
            uniq_candidates.append(c)

    if not uniq_candidates:
        return None, None, None

    # 1. If we have an exact_quote, first try candidate lines whose text actually contains it
    if len(probe) >= 2:
        probe_low = probe.lower()
        ordered = sorted(
            uniq_candidates,
            key=lambda ln: (
                0 if probe_low in ln.text.lower() else 1,
                0 if (f.page is not None and ln.page == f.page) else 1,
                abs(ln.line_no - f.line_start),
            ),
        )
        for ln in ordered:
            if not (1 <= ln.page <= len(doc)):
                continue
            page = doc[ln.page - 1]
            x0, y0, x1, y1 = ln.bbox
            if x1 <= x0 or y1 <= y0:
                continue
            # Generous clip around the line (handles superscripts/italic overhang)
            clip = fitz.Rect(max(0.0, x0 - 12.0), max(0.0, y0 - 8.0), min(float(page.rect.width), x1 + 12.0), min(float(page.rect.height), y1 + 8.0))
            quads = page.search_for(probe, clip=clip, quads=True) or []
            if not quads and len(probe) > 28:
                quads = page.search_for(probe[:28].strip(), clip=clip, quads=True) or []
            if quads:
                return ln.page, quads, None

        # Broader vertical band (+/- 30pt on the primary candidate page/column) for wrapped quotes
        primary = ordered[0]
        if 1 <= primary.page <= len(doc):
            page = doc[primary.page - 1]
            pw, ph = float(page.rect.width), float(page.rect.height)
            col_x0 = 0.0 if primary.column in (0, 1) else pw * 0.45
            col_x1 = pw * 0.55 if primary.column == 1 else pw
            band = fitz.Rect(col_x0, max(0.0, primary.bbox[1] - 32.0), col_x1, min(ph, primary.bbox[3] + 32.0))
            quads = page.search_for(probe, clip=band, quads=True) or []
            if not quads and len(probe) > 24:
                quads = page.search_for(probe[:24].strip(), clip=band, quads=True) or []
            if quads:
                return primary.page, quads, None

    # 2. Fallback (e.g., no exact_quote): highlight the exact target line (preferring matching page)
    exact_line_matches = [
        ln for ln in uniq_candidates
        if ln.line_no == f.line_start and (f.page is None or ln.page == f.page)
    ] or uniq_candidates
    # Prefer the widest text line (avoids highlighting a tiny 2-char superscript fragment)
    best_ln = max(exact_line_matches, key=lambda ln: ln.bbox[2] - ln.bbox[0])
    if 1 <= best_ln.page <= len(doc):
        x0, y0, x1, y1 = best_ln.bbox
        if x1 > x0 and y1 > y0:
            return best_ln.page, None, fitz.Rect(x0, y0, x1, y1)
    return None, None, None


def export_annotated_pdf(
    bundle: DocumentBundle,
    report: AuditReport,
    out_pdf_path: Path,
    comment_author: str = "biomed-proof",
) -> Path | None:
    """Export a native annotated PDF with color-coded highlights and attached margin comments
    compatible with Adobe Acrobat, macOS Preview, Edge, and journal proof return workflows.
    """
    src_pdf_str = (
        bundle.rendered_pdf_path
        if bundle.has_existing_line_numbers and bundle.rendered_pdf_path
        else (bundle.line_numbered_pdf_path or bundle.rendered_pdf_path)
    )
    if not src_pdf_str or not Path(src_pdf_str).exists():
        return None

    out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(src_pdf_str)

    # Multi-value maps so duplicate line numbers across pages/fragments NEVER overwrite each other
    lines_by_page_no: dict[tuple[int, int], list] = {}
    lines_by_no: dict[int, list] = {}
    for ln in bundle.lines:
        if ln.line_no <= 0:
            continue
        lines_by_page_no.setdefault((ln.page, ln.line_no), []).append(ln)
        lines_by_no.setdefault(ln.line_no, []).append(ln)

    fig_map = {_normalize_fig_key_simple(fig.label): fig for fig in bundle.figures}
    pin_counts_by_page: dict[int, int] = {}

    try:
        for f in report.findings:
            color = _PDF_ANNOT_COLORS.get(f.category, (0.95, 0.84, 0.25))
            loc = _format_loc(f)
            body_lines = [
                f"[{f.category.value} · {loc}]",
                _format_note(f),
            ]
            if f.verification_status == VerificationStatus.UNVERIFIED:
                body_lines.append("(confirm manually)")
            comment_body = "\n".join(body_lines)

            annot = None

            # 1. Exact text highlight via multi-line quote-verified lookup
            pg_num, quads, fallback_rect = _find_best_line_and_quads(doc, f, lines_by_page_no, lines_by_no)
            if pg_num is not None:
                page = doc[pg_num - 1]
                if quads:
                    annot = page.add_highlight_annot(quads)
                elif fallback_rect is not None:
                    annot = page.add_highlight_annot(fallback_rect)

            # 2. Figure finding (highlight vector label if selectable, else sticky-note on figure edge)
            if annot is None and f.figure_ref:
                fig = fig_map.get(_normalize_fig_key_simple(f.figure_ref))
                if fig is not None and 1 <= fig.page <= len(doc):
                    page = doc[fig.page - 1]
                    fig_rect = fitz.Rect(*fig.bbox)
                    probe = (f.exact_quote or "").strip()
                    f_quads = (
                        page.search_for(probe, clip=fig_rect, quads=True)
                        if len(probe) >= 2 and fig_rect.width > 10 and fig_rect.height > 10
                        else []
                    )
                    if f_quads:
                        annot = page.add_highlight_annot(f_quads)
                    else:
                        slot = pin_counts_by_page.get(fig.page, 0)
                        pin_counts_by_page[fig.page] = slot + 1
                        px = min(float(page.rect.width) - 28.0, max(24.0, fig_rect.x1 - 12.0))
                        py = min(float(page.rect.height) - 36.0, max(36.0, fig_rect.y0 + 16.0 + slot * 24.0))
                        annot = page.add_text_annot(fitz.Point(px, py), comment_body, icon="Comment")

            # 3. Page-level / Table / AQ fallback: anchored near Grant ID or staggered in top-right margin
            if annot is None:
                pg = f.page if (f.page and 1 <= f.page <= len(doc)) else 1
                page = doc[pg - 1]
                anchor_pt = None
                if "table" in f.issue.lower() or "grant id" in f.issue.lower():
                    hits = page.search_for("Grant ID") or page.search_for("Funding details")
                    if hits:
                        anchor_pt = fitz.Point(min(float(page.rect.width) - 28.0, hits[0].x1 + 10.0), hits[0].y0)
                if anchor_pt is None:
                    slot = pin_counts_by_page.get(pg, 0)
                    pin_counts_by_page[pg] = slot + 1
                    anchor_pt = fitz.Point(float(page.rect.width) - 28.0, 48.0 + slot * 26.0)
                annot = page.add_text_annot(anchor_pt, comment_body, icon="Comment")

            if annot is not None:
                annot.set_colors(stroke=color)
                annot.set_info(
                    title=comment_author,
                    subject=f.category.value,
                    content=comment_body,
                )
                if annot.type and annot.type[1] == "Highlight":
                    annot.set_opacity(0.45)
                annot.update()

        doc.save(str(out_pdf_path), garbage=3, deflate=True)
    finally:
        doc.close()

    return out_pdf_path
