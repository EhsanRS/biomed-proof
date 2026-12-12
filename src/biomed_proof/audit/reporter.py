"""Multi-format report exporters: Markdown, CSV, JSON, and native Word (.docx) margin comments."""

from __future__ import annotations

import csv
import re
import shutil
from pathlib import Path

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
    if f.line_start is not None:
        if f.line_end and f.line_end != f.line_start:
            parts.append(f"L{f.line_start}–L{f.line_end}")
        else:
            parts.append(f"L{f.line_start}")
    elif f.page is not None:
        parts.append(f"p.{f.page}")
    return ", ".join(parts) if parts else "General"


def export_markdown(report: AuditReport, out_path: Path | None = None) -> str:
    """Render a clean, scannable biomedical audit report in Markdown."""
    ln_note = (
        "Line numbers match the document's existing margin line numbers."
        if report.has_existing_line_numbers
        else "Line numbers match the generated `line_numbered.pdf` reference document."
    )
    ref_note = (
        "References were verified online (metadata-only) against CrossRef and PubMed."
        if report.online_ref_check_enabled
        else "Online PubMed/CrossRef reference lookup was OFF; verify bibliographic details before editing."
    )

    lines: list[str] = [
        f"# Biomedical Audit Report — `{report.source_file}`",
        "",
        f"- **Mode:** {report.mode.value} | **Backend:** `{report.backend_used}` | **Model:** `{report.model_used}`",
        f"- **Overview:** {report.summary}",
        f"- **Notes:** {ln_note} {ref_note}",
        "",
    ]

    grouped: dict[FindingCategory, list[Finding]] = {cat: [] for cat in FindingCategory}
    for f in report.findings:
        grouped[f.category].append(f)

    for cat in FindingCategory:
        items = grouped[cat]
        if not items:
            continue
        lines.append(f"## {cat.value} ({len(items)})")
        lines.append("")
        for f in items:
            loc = _format_loc(f)
            badge = ""
            if f.verification_status == VerificationStatus.UNVERIFIED:
                badge = " *(confirm manually)*"
            elif f.verification_status == VerificationStatus.VERIFIED_API:
                badge = " *(PubMed/CrossRef verified)*"
            fix_str = f" **Suggestion:** {f.suggested_fix}" if f.suggested_fix else ""
            lines.append(f"- **{loc}:** {f.issue}{fix_str}{badge}")
        lines.append("")

    if not report.findings:
        lines.append("_No issues detected._\n")

    md = "\n".join(lines).strip() + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
    return md


def export_csv(report: AuditReport, out_path: Path) -> Path:
    """Export findings as a structured CSV spreadsheet."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "ID",
                "Category",
                "Severity",
                "Location",
                "Page",
                "Figure",
                "Exact Quote",
                "Issue",
                "Suggested Fix",
                "Verification",
                "Source Pass",
            ]
        )
        for f in report.findings:
            writer.writerow(
                [
                    f.id,
                    f.category.value,
                    f.severity.value,
                    _format_loc(f),
                    f.page or "",
                    f.figure_ref or "",
                    f.exact_quote,
                    f.issue,
                    f.suggested_fix,
                    f.verification_status.value,
                    f.source_pass,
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
            f"[{f.category.value} | {f.severity.value.upper()} | {loc}]",
            f.issue,
        ]
        if f.suggested_fix:
            comment_lines.append(f"Suggested fix: {f.suggested_fix}")
        if f.verification_status == VerificationStatus.UNVERIFIED:
            comment_lines.append("(Note: confirm manually)")

        comment_body = _xml_safe("\n".join(comment_lines))
        doc.add_comment(
            runs=runs,
            text=comment_body,
            author=_xml_safe(comment_author),
            initials="BP",
        )

    doc.save(str(out_docx_path))
    return out_docx_path
