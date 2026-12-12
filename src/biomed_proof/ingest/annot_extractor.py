"""Extract existing PDF annotations (highlights, comments, strikeouts, ink marks)
and journal proof Author Queries (AQ1, AQ2, ...) with reply status.
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf as fitz

from biomed_proof.models import AuthorMark, AuthorQuery, TextLine

_AQ_HEADER_RE = re.compile(r"\b(AQ\s*\d+)\b[:.\s-]*(.*)", re.I)
_REPLY_MARKER_RE = re.compile(r"(?:author(?:'s)?\s*(?:reply|response)|reply|response)\s*[:\-]\s*(.+)", re.I)


def _nearest_line_range(
    page_num: int,
    rect: fitz.Rect,
    lines_by_page: dict[int, list[TextLine]],
) -> tuple[int | None, int | None, str]:
    page_lines = lines_by_page.get(page_num, [])
    if not page_lines:
        return None, None, ""
    overlapping = [
        ln
        for ln in page_lines
        if ln.bbox[3] >= rect.y0 - 3.0
        and ln.bbox[1] <= rect.y1 + 3.0
        and ln.bbox[2] >= rect.x0 - 12.0
        and ln.bbox[0] <= rect.x1 + 12.0
    ]
    if overlapping:
        return (
            min(ln.line_no for ln in overlapping),
            max(ln.line_no for ln in overlapping),
            " ".join(ln.text for ln in overlapping)[:240],
        )
    # Fallback to closest vertical line on same page
    y_mid = (rect.y0 + rect.y1) / 2.0
    closest = min(page_lines, key=lambda ln: abs(((ln.bbox[1] + ln.bbox[3]) / 2.0) - y_mid))
    return closest.line_no, closest.line_no, closest.text[:240]


def extract_pdf_annotations(pdf_path: Path, lines: list[TextLine]) -> list[AuthorMark]:
    """Extract PDF annotations so the auditor skips already-marked fixes and propagates style choices."""
    lines_by_page: dict[int, list[TextLine]] = {}
    for ln in lines:
        lines_by_page.setdefault(ln.page, []).append(ln)

    marks: list[AuthorMark] = []
    doc = fitz.open(str(pdf_path))
    try:
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            annots = page.annots()
            if not annots:
                continue
            for annot in annots:
                atype = annot.type[1] if annot.type else "Unknown"
                if atype in {"Link", "Widget", "Popup"}:
                    continue
                rect = annot.rect
                info = annot.info or {}
                comment = (info.get("content") or "").strip()
                author = (info.get("title") or "").strip()

                # Extract exact text covered by the annotation rectangle
                covered = page.get_text("text", clip=rect).strip()
                covered = re.sub(r"\s+", " ", covered)
                l_start, l_end, fallback_text = _nearest_line_range(page_idx + 1, rect, lines_by_page)
                if not covered:
                    covered = fallback_text

                marks.append(
                    AuthorMark(
                        mark_id=f"PM{len(marks) + 1}",
                        source="pdf_annot",
                        mark_type=atype,
                        page=page_idx + 1,
                        line_start=l_start,
                        line_end=l_end,
                        covered_text=covered[:300],
                        comment=comment[:500],
                        author=author,
                    )
                )

            # Also capture filled PDF form widgets (common on journal proof AQ reply sheets)
            for widget in page.widgets() or []:
                val = str(getattr(widget, "field_value", "") or "").strip()
                if not val or val.lower() in {"off", "no", "false"}:
                    continue
                rect = widget.rect
                l_start, l_end, fallback_text = _nearest_line_range(page_idx + 1, rect, lines_by_page)
                marks.append(
                    AuthorMark(
                        mark_id=f"PM{len(marks) + 1}",
                        source="pdf_widget",
                        mark_type="FormReply",
                        page=page_idx + 1,
                        line_start=l_start,
                        line_end=l_end,
                        covered_text=fallback_text[:300],
                        comment=val[:500],
                        author="",
                    )
                )
    finally:
        doc.close()
    return marks


def extract_author_queries(
    lines: list[TextLine],
    author_marks: list[AuthorMark],
) -> list[AuthorQuery]:
    """Detect journal proof Author Queries (AQ1, AQ2, ...) from both inline text and outer-margin
    `inline_aq_markers`, and check whether each AQ has a typed reply.
    """
    aq_map: dict[str, AuthorQuery] = {}

    for idx, ln in enumerate(lines):
        # Identify AQ IDs attached via margin markers OR inline text
        found_ids: list[tuple[str, str]] = []
        for aq_id in ln.inline_aq_markers:
            found_ids.append((aq_id.upper(), ln.text.strip()))
        m = _AQ_HEADER_RE.search(ln.text)
        if m:
            aq_id = re.sub(r"\s+", "", m.group(1).upper())
            if all(existing_id != aq_id for existing_id, _ in found_ids):
                found_ids.append((aq_id, m.group(2).strip()))

        if not found_ids:
            continue

        for aq_id, first_snippet in found_ids:
            snippet_parts = [first_snippet] if first_snippet else []
            # On Author Queries summary pages (usually pages 1-2 or section == Author Queries),
            # collect continuation lines until the next AQ marker.
            if ln.section == "Author Queries" or ln.page <= 2:
                for nxt in lines[idx + 1 : idx + 7]:
                    if nxt.page != ln.page or nxt.inline_aq_markers or _AQ_HEADER_RE.search(nxt.text):
                        break
                    snippet_parts.append(nxt.text.strip())
            full_q = " ".join(snippet_parts).strip()

            reply = ""
            m_rep = _REPLY_MARKER_RE.search(full_q)
            if m_rep:
                reply = m_rep.group(1).strip()

            # Check PDF annotations near this AQ line/page for typed author replies
            for mark in author_marks:
                if mark.page == ln.page and mark.comment:
                    if (
                        mark.line_start is not None
                        and abs(mark.line_start - ln.line_no) <= 4
                    ) or (aq_id.lower() in mark.comment.lower()):
                        reply = (reply + " | " + mark.comment).strip(" |")

            existing = aq_map.get(aq_id)
            # Prefer the Author Queries summary page entry (pages 1-2 / Author Queries section)
            is_summary = ln.section == "Author Queries" or ln.page <= 2
            existing_is_summary = existing is not None and existing.page <= 2
            if (
                existing is None
                or (is_summary and not existing_is_summary)
                or (is_summary == existing_is_summary and len(full_q) > len(existing.query_text))
            ):
                aq_map[aq_id] = AuthorQuery(
                    aq_id=aq_id,
                    page=ln.page,
                    line_ref=ln.line_id,
                    query_text=full_q[:600],
                    author_reply=reply,
                    has_reply=bool(reply.strip()),
                )
            elif reply and not existing.has_reply:
                existing.author_reply = reply
                existing.has_reply = True

    def _aq_sort_key(aq: AuthorQuery) -> int:
        digits = re.sub(r"\D", "", aq.aq_id)
        return int(digits) if digits else 9999

    return sorted(aq_map.values(), key=_aq_sort_key)
