"""Unified ingestion pipeline producing a self-contained audit bundle directory."""

from __future__ import annotations

import json
from pathlib import Path

from biomed_proof.checks.deterministic import build_preflight_index
from biomed_proof.ingest.annot_extractor import extract_author_queries, extract_pdf_annotations
from biomed_proof.ingest.docx_parser import (
    align_lines_to_docx_paragraphs,
    build_synthetic_lines_from_docx,
    convert_docx_to_pdf,
    extract_docx_embedded_figures,
    extract_docx_structure,
)
from biomed_proof.ingest.figure_cropper import extract_pdf_figures
from biomed_proof.ingest.pdf_parser import parse_pdf, stamp_line_numbered_pdf
from biomed_proof.models import DocumentBundle, DocumentMode


def prepare_document(
    input_path: str | Path,
    out_dir: str | Path,
    mode: DocumentMode = DocumentMode.MANUSCRIPT,
    dpi: int = 250,
    stamp_pdf: bool = True,
) -> DocumentBundle:
    """Ingest a .pdf or .docx document and write a complete normalized audit bundle to `out_dir`.

    Outputs inside `out_dir`:
      - bundle.json             Full structured DocumentBundle
      - numbered_text.txt       Line-numbered text grouped by page/column/section for LLM/Skill reading
      - author_marks.json       Existing PDF annotations / Word comments / Track Changes / AQs
      - preflight_index.json    Deterministic checks (consistency, acronyms, stats, refs, tables)
      - figures/                250-DPI cropped & overlapping figure tiles + vector text dumps
      - line_numbered.pdf       Downloadable reference PDF with margin line numbers stamped
    """
    src = Path(input_path).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    figures_dir = out / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    ext = src.suffix.lower()
    if ext not in {".pdf", ".docx"}:
        raise ValueError(f"Unsupported file format '{ext}'. Expected .pdf or .docx.")

    source_format = "pdf" if ext == ".pdf" else "docx"
    rendered_pdf: Path | None = None
    docx_paragraphs = []
    author_marks = []

    if source_format == "pdf":
        rendered_pdf = src
        lines, tables, references, cols_per_page, has_existing_ln, page_count = parse_pdf(src)
        author_marks = extract_pdf_annotations(src, lines)
        figures = extract_pdf_figures(src, lines, figures_dir, dpi=dpi)
    else:
        docx_paragraphs, docx_tables, docx_marks = extract_docx_structure(src)
        author_marks.extend(docx_marks)
        converted_pdf = convert_docx_to_pdf(src, out / "_converted")
        if converted_pdf and converted_pdf.exists():
            rendered_pdf = converted_pdf
            lines, pdf_tables, references, cols_per_page, has_existing_ln, page_count = parse_pdf(converted_pdf)
            align_lines_to_docx_paragraphs(lines, docx_paragraphs)
            tables = docx_tables or pdf_tables
            figures = extract_pdf_figures(converted_pdf, lines, figures_dir, dpi=dpi)
            # Supplement with raw word/media figures if none were detected visually
            if not figures:
                figures = extract_docx_embedded_figures(src, figures_dir, lines)
        else:
            # Graceful fallback when LibreOffice is not installed
            lines, references = build_synthetic_lines_from_docx(docx_paragraphs)
            tables = docx_tables
            cols_per_page = {ln.page: 1 for ln in lines}
            has_existing_ln = False
            page_count = max((ln.page for ln in lines), default=1)
            figures = extract_docx_embedded_figures(src, figures_dir, lines)

    author_queries = extract_author_queries(lines, author_marks)

    line_numbered_pdf_path: str | None = None
    if stamp_pdf and rendered_pdf and rendered_pdf.exists():
        stamped = stamp_line_numbered_pdf(
            rendered_pdf,
            out / "line_numbered.pdf",
            lines,
            has_existing_line_numbers=has_existing_ln,
        )
        line_numbered_pdf_path = str(stamped)

    bundle = DocumentBundle(
        source_path=str(src),
        source_format=source_format,
        rendered_pdf_path=str(rendered_pdf) if rendered_pdf else None,
        line_numbered_pdf_path=line_numbered_pdf_path,
        mode=mode,
        page_count=page_count,
        has_existing_line_numbers=has_existing_ln,
        detected_columns_per_page=cols_per_page,
        lines=lines,
        tables=tables,
        figures=figures,
        author_marks=author_marks,
        author_queries=author_queries,
        references=references,
        docx_paragraphs=docx_paragraphs,
    )

    preflight = build_preflight_index(bundle)
    bundle.preflight_index = preflight
    bundle.detected_organism = preflight.get("detected_organism", "unknown")
    bundle.spelling_preference = preflight.get("spelling_preference", "unknown")

    # Persist all bundle artifacts for Agent Skills, CLI inspection, and audit passes
    (out / "bundle.json").write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
    (out / "numbered_text.txt").write_text(render_numbered_text(bundle), encoding="utf-8")
    (out / "author_marks.json").write_text(
        json.dumps(
            {
                "author_marks": [m.model_dump() for m in bundle.author_marks],
                "author_queries": [aq.model_dump() for aq in bundle.author_queries],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (out / "preflight_index.json").write_text(
        json.dumps(preflight, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return bundle


def render_numbered_text(bundle: DocumentBundle) -> str:
    """Format canonical line-numbered text with page/column/section headers for LLMs."""
    out_lines: list[str] = []
    last_page = None
    last_section = None
    for ln in bundle.lines:
        if ln.page != last_page:
            cols = bundle.detected_columns_per_page.get(ln.page, 1)
            out_lines.append(f"\n=== PAGE {ln.page} ({cols}-column layout) ===")
            last_page = ln.page
        if ln.section != last_section:
            out_lines.append(f"--- SECTION: {ln.section} ---")
            last_section = ln.section
        col_tag = f"C{ln.column}" if ln.column in (1, 2) else "FW"
        extras: list[str] = []
        if ln.inline_aq_markers:
            extras.append(",".join(ln.inline_aq_markers))
        if ln.has_copyedit_red:
            extras.append("RED_COPYEDIT")
        extra_str = ("|" + "|".join(extras)) if extras else ""
        out_lines.append(f"[{ln.line_id}|P{ln.page}:{col_tag}{extra_str}] {ln.text}")
    return "\n".join(out_lines).lstrip()
