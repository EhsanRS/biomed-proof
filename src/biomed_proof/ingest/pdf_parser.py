"""PDF parser with two-column layout detection, existing margin line-number detection,
section segmentation, table extraction, and line-numbered reference PDF stamping.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz
import pdfplumber

from biomed_proof.models import ExtractedTable, ReferenceEntry, TextLine

# Common section heading patterns in biomedical manuscripts, proofs, and grant proposals
SECTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^(?:abstract|summary)\b", re.I), "Abstract"),
    (re.compile(r"^(?:specific\s+aims)\b", re.I), "Specific Aims"),
    (re.compile(r"^(?:significance|innovation)\b", re.I), "Significance & Innovation"),
    (re.compile(r"^(?:research\s+strategy|approach)\b", re.I), "Research Strategy"),
    (re.compile(r"^(?:introduction|background)\b", re.I), "Introduction"),
    (re.compile(r"^(?:results(?:\s+and\s+discussion)?)\b", re.I), "Results"),
    (re.compile(r"^(?:discussion)\b", re.I), "Discussion"),
    (re.compile(r"^(?:materials?\s+and\s+methods?|methods?|star\s+methods?|experimental\s+procedures?)\b", re.I), "Methods"),
    (re.compile(r"^(?:acknowledgements?|acknowledgments?)\b", re.I), "Acknowledgements"),
    (re.compile(r"^(?:funding|competing\s+interests?|author\s+contributions?|data\s+availability)\b", re.I), "Declarations & Funding"),
    (re.compile(r"^(?:references|bibliography|literature\s+cited)\b", re.I), "References"),
    (re.compile(r"^(?:figure\s+legends?|supplementary\s+(?:information|materials|figures))\b", re.I), "Figures & Supplements"),
    (re.compile(r"^(?:author\s+queries|queries\s+to\s+author)\b", re.I), "Author Queries"),
]

_INT_RE = re.compile(r"^\d{1,5}$")
_MARGIN_AQ_RE = re.compile(r"^AQ\s*\d{1,3}$", re.I)
_DOI_RE = re.compile(r"\b10\.\d{4,9}/[^\s,;)\]]+", re.I)
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2}[a-z]?)\b")


def _is_red_copyedit_color(color_int: int) -> bool:
    """Return True for red-highlighted journal copyeditor text (e.g. #C00000 / #FF0000)."""
    r = (color_int >> 16) & 0xFF
    g = (color_int >> 8) & 0xFF
    b = color_int & 0xFF
    return r >= 160 and g <= 85 and b <= 85


@dataclass
class _RawLine:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    font_size: float
    is_bold: bool
    page_width: float
    page_height: float
    red_spans: list[str] | None = None
    had_leading_space: bool = False
    had_trailing_space: bool = False

    @property
    def y_mid(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def x_mid(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)


def _extract_raw_lines(doc: fitz.Document) -> list[list[_RawLine]]:
    """Extract raw visual text lines per page from a PyMuPDF document."""
    pages_lines: list[list[_RawLine]] = []
    for page_idx in range(len(doc)):
        page = doc[page_idx]
        pw, ph = float(page.rect.width), float(page.rect.height)
        page_dict = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)
        raw_lines: list[_RawLine] = []

        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = [s for s in line.get("spans", []) if str(s.get("text", "")).strip()]
                if not spans:
                    continue
                # Split spans on large horizontal gaps (>14pt) or margin-to-body boundaries so
                # margin line numbers (e.g. '181'), margin AQs ('AQ6'), and body text on the
                # same baseline never get glued together by PyMuPDF.
                spans.sort(key=lambda s: float(s.get("bbox", (0, 0, 0, 0))[0]))
                groups: list[list[dict]] = [[spans[0]]]
                for sp in spans[1:]:
                    prev_b = groups[-1][-1].get("bbox", (0, 0, 0, 0))
                    cur_b = sp.get("bbox", (0, 0, 0, 0))
                    gap = float(cur_b[0]) - float(prev_b[2])
                    prev_txt = str(groups[-1][-1].get("text", "")).strip()
                    prev_in_margin = (float(prev_b[2]) < pw * 0.12) or (float(prev_b[0]) > pw * 0.88)
                    cur_in_margin = (float(cur_b[2]) < pw * 0.12) or (float(cur_b[0]) > pw * 0.88)
                    is_margin_token = bool(_INT_RE.match(prev_txt) or _MARGIN_AQ_RE.match(prev_txt))
                    if gap > 14.0 or (prev_in_margin != cur_in_margin) or (prev_in_margin and is_margin_token and gap > 2.0):
                        groups.append([sp])
                    else:
                        groups[-1].append(sp)

                for grp in groups:
                    # Preserve single spaces between adjacent body spans
                    parts: list[str] = []
                    for i, s in enumerate(grp):
                        stxt = str(s.get("text", ""))
                        if i > 0:
                            pb = grp[i - 1].get("bbox", (0, 0, 0, 0))
                            cb = s.get("bbox", (0, 0, 0, 0))
                            if float(cb[0]) - float(pb[2]) > 1.2 and not parts[-1].endswith(" ") and not stxt.startswith(" "):
                                parts.append(" ")
                        parts.append(stxt)
                    raw_joined = "".join(parts)
                    text = raw_joined.strip()
                    if not text:
                        continue
                    had_leading_space = raw_joined[:1].isspace()
                    had_trailing_space = raw_joined[-1:].isspace()
                    x0 = min(float(s.get("bbox", (0, 0, 0, 0))[0]) for s in grp)
                    y0 = min(float(s.get("bbox", (0, 0, 0, 0))[1]) for s in grp)
                    x1 = max(float(s.get("bbox", (0, 0, 0, 0))[2]) for s in grp)
                    y1 = max(float(s.get("bbox", (0, 0, 0, 0))[3]) for s in grp)
                    sizes = [float(s.get("size", 10.0)) for s in grp]
                    avg_size = sum(sizes) / len(sizes) if sizes else 10.0
                    is_bold = any(
                        ("bold" in str(s.get("font", "")).lower()) or (int(s.get("flags", 0)) & 16)
                        for s in grp
                    )
                    red_spans = [
                        str(s.get("text", "")).strip()
                        for s in grp
                        if str(s.get("text", "")).strip() and _is_red_copyedit_color(int(s.get("color", 0)))
                    ]
                    raw_lines.append(
                        _RawLine(
                            page=page_idx + 1,
                            x0=x0,
                            y0=y0,
                            x1=x1,
                            y1=y1,
                            text=text,
                            font_size=avg_size,
                            is_bold=is_bold,
                            page_width=pw,
                            page_height=ph,
                            red_spans=red_spans,
                            had_leading_space=had_leading_space,
                            had_trailing_space=had_trailing_space,
                        )
                    )
        pages_lines.append(raw_lines)
    return pages_lines


def _detect_running_headers_footers(pages_lines: list[list[_RawLine]]) -> set[tuple[int, int]]:
    """Return (page_idx, line_idx) of repeating running headers/footers to exclude from line numbering."""
    if len(pages_lines) < 3:
        return set()

    norm_counts: Counter[str] = Counter()
    candidates: list[tuple[int, int, str]] = []

    for p_idx, lines in enumerate(pages_lines):
        for l_idx, ln in enumerate(lines):
            in_top = ln.y0 < ln.page_height * 0.075
            in_bottom = ln.y1 > ln.page_height * 0.925
            if not (in_top or in_bottom):
                continue
            # Normalize digits so "Page 3" and "Page 4" collapse
            norm = re.sub(r"\d+", "#", ln.text).strip().lower()
            if len(norm) <= 120:
                norm_counts[norm] += 1
                candidates.append((p_idx, l_idx, norm))

    threshold = max(2, int(len(pages_lines) * 0.4))
    excluded: set[tuple[int, int]] = set()
    for p_idx, l_idx, norm in candidates:
        if norm_counts[norm] >= threshold:
            excluded.add((p_idx, l_idx))
    return excluded


def _extract_margin_line_numbers(
    lines: list[_RawLine],
    page_width: float,
) -> tuple[list[_RawLine], list[_RawLine]]:
    """Separate existing journal-proof margin line numbers from body text lines.

    Looks in left margin (<10% width), right margin (>90% width), and center gutter
    (46%..54% width) for narrow integer tokens forming a monotonically increasing sequence.
    """
    margin_candidates: list[tuple[int, str, _RawLine]] = []
    for idx, ln in enumerate(lines):
        if not _INT_RE.match(ln.text):
            continue
        if ln.width > page_width * 0.07:
            continue
        val = int(ln.text)
        if val <= 0 or val > 50000:
            continue
        rel_x = ln.x_mid / page_width if page_width else 0.5
        if rel_x < 0.11:
            band = "left"
        elif rel_x > 0.89:
            band = "right"
        elif 0.45 <= rel_x <= 0.55:
            band = "center"
        else:
            continue
        margin_candidates.append((idx, band, ln))

    if len(margin_candidates) < 2:
        return [], lines

    # Validate monotonicity per band (top-to-bottom)
    valid_indices: set[int] = set()
    for band in ("left", "right", "center"):
        band_items = sorted(
            [(idx, ln) for idx, b, ln in margin_candidates if b == band],
            key=lambda item: item[1].y_mid,
        )
        if len(band_items) < 2:
            continue
        vals = [int(ln.text) for _, ln in band_items]
        diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
        positive_diffs = [d for d in diffs if 1 <= d <= 10]
        if len(positive_diffs) >= max(1, int(len(diffs) * 0.7)):
            for idx, _ in band_items:
                valid_indices.add(idx)

    if not valid_indices:
        return [], lines

    margin_nums = [lines[i] for i in range(len(lines)) if i in valid_indices]
    body_lines = [lines[i] for i in range(len(lines)) if i not in valid_indices]
    return margin_nums, body_lines


def _extract_margin_aq_markers(
    lines: list[_RawLine],
    page_width: float,
) -> tuple[list[_RawLine], list[_RawLine]]:
    """Strip standalone margin Author Query markers (e.g. 'AQ6' printed in outer left/right margins)
    so they attach as metadata to body lines instead of polluting body text or line numbering.
    """
    aq_markers: list[_RawLine] = []
    body: list[_RawLine] = []
    for ln in lines:
        rel_x = ln.x_mid / page_width if page_width else 0.5
        if _MARGIN_AQ_RE.match(ln.text.strip()) and (rel_x < 0.12 or rel_x > 0.88) and ln.width < page_width * 0.10:
            aq_markers.append(ln)
        else:
            body.append(ln)
    return aq_markers, body


def _attach_margin_aqs(
    page_text_lines: list[TextLine],
    aq_markers: list[_RawLine],
    page_width: float,
) -> None:
    """Attach each outer-margin AQ marker to the closest body line on the corresponding side."""
    if not aq_markers or not page_text_lines:
        return
    for aq in aq_markers:
        aq_id = re.sub(r"\s+", "", aq.text.strip().upper())
        on_right = aq.x_mid >= page_width * 0.5
        side_pool = [
            ln for ln in page_text_lines
            if (on_right and ln.column in (0, 2)) or (not on_right and ln.column in (0, 1))
        ] or page_text_lines
        closest = min(side_pool, key=lambda ln: abs(((ln.bbox[1] + ln.bbox[3]) / 2.0) - aq.y_mid))
        if aq_id not in closest.inline_aq_markers:
            closest.inline_aq_markers.append(aq_id)


def _find_two_column_gutter(lines: list[_RawLine], page_width: float) -> float | None:
    """Detect whether a page has a two-column layout and return the gutter x-coordinate.

    Uses a 1D horizontal coverage projection across the central 38%..62% band of the page,
    ignoring very short lines (<12% page width) and full-width spanning lines (>62% page width).
    """
    if len(lines) < 6 or page_width <= 0:
        return None

    col_like = [ln for ln in lines if 0.08 * page_width <= ln.width <= 0.55 * page_width]
    if len(col_like) < 6:
        return None

    left_candidates = [ln for ln in col_like if ln.x1 <= 0.53 * page_width]
    right_candidates = [ln for ln in col_like if ln.x0 >= 0.47 * page_width]
    if len(left_candidates) < 3 or len(right_candidates) < 3:
        return None

    # Check vertical overlap between left and right columns so we don't confuse
    # an indented bottom block with two side-by-side columns
    left_y = (min(l.y0 for l in left_candidates), max(l.y1 for l in left_candidates))
    right_y = (min(r.y0 for r in right_candidates), max(r.y1 for r in right_candidates))
    overlap = min(left_y[1], right_y[1]) - max(left_y[0], right_y[0])
    if overlap < 30.0:
        return None

    # Find widest empty gutter between 40% and 60% of page width
    start_x = int(page_width * 0.40)
    end_x = int(page_width * 0.60)
    occupied = [0] * (end_x - start_x + 1)
    for ln in col_like:
        a = max(start_x, int(ln.x0))
        b = min(end_x, int(ln.x1))
        for x in range(a, b + 1):
            occupied[x - start_x] += 1

    # Find longest contiguous zero-occupancy (or near-zero <=1 noise) run
    best_run = (0, 0)  # (length, center_x)
    cur_start = None
    for i, cnt in enumerate(occupied):
        if cnt == 0:
            if cur_start is None:
                cur_start = i
        else:
            if cur_start is not None:
                run_len = i - cur_start
                if run_len > best_run[0]:
                    best_run = (run_len, start_x + (cur_start + i) / 2.0)
                cur_start = None
    if cur_start is not None:
        run_len = len(occupied) - cur_start
        if run_len > best_run[0]:
            best_run = (run_len, start_x + (cur_start + len(occupied)) / 2.0)

    # Require at least a 6pt vertical whitespace gutter
    if best_run[0] >= 6:
        return float(best_run[1])
    return None


def _order_page_lines(
    body_lines: list[_RawLine],
    page_width: float,
) -> tuple[list[tuple[_RawLine, int, int]], int]:
    """Order lines on a page into true reading order, handling mixed full-width & two-column zones.

    Returns:
        (ordered_items, detected_column_count)
        where each item is (raw_line, column_id [0=full, 1=left, 2=right], zone_index).
    """
    def _merge_same_baseline_fragments(col_lines: list[_RawLine]) -> list[_RawLine]:
        """Merge micro-fragments (e.g. superscript 'gl22', italic words, or prime symbols) that sit
        on the same visual baseline within a single column so they never split into duplicate line numbers.
        """
        if len(col_lines) <= 1:
            return col_lines
        srt = sorted(col_lines, key=lambda l: (round(l.y_mid, 1), l.x0))
        merged: list[_RawLine] = [srt[0]]
        for ln in srt[1:]:
            prev = merged[-1]
            # Same visual line if y_mid within 4.5pt and horizontally non-overlapping (or adjacent)
            if abs(ln.y_mid - prev.y_mid) <= 4.5 and ln.x0 >= prev.x0 - 2.0:
                gap = ln.x0 - prev.x1
                needs_space = (
                    (prev.had_trailing_space or ln.had_leading_space or gap > 1.2)
                    and not prev.text.endswith(" ")
                    and not ln.text.startswith(" ")
                )
                sep = " " if needs_space else ""
                combined_red = list(prev.red_spans or []) + list(ln.red_spans or [])
                merged[-1] = _RawLine(
                    page=prev.page,
                    x0=min(prev.x0, ln.x0),
                    y0=min(prev.y0, ln.y0),
                    x1=max(prev.x1, ln.x1),
                    y1=max(prev.y1, ln.y1),
                    text=(prev.text + sep + ln.text).strip(),
                    font_size=max(prev.font_size, ln.font_size),
                    is_bold=prev.is_bold or ln.is_bold,
                    page_width=prev.page_width,
                    page_height=prev.page_height,
                    red_spans=combined_red,
                    had_leading_space=prev.had_leading_space,
                    had_trailing_space=ln.had_trailing_space,
                )
            else:
                merged.append(ln)
        return merged

    if not body_lines:
        return [], 1

    gutter_x = _find_two_column_gutter(body_lines, page_width)
    if gutter_x is None:
        sorted_lines = _merge_same_baseline_fragments(body_lines)
        return [(ln, 0, 0) for ln in sorted_lines], 1

    # Classify each line as full-width (spans across gutter), left (col 1), or right (col 2)
    classified: list[tuple[_RawLine, int]] = []
    for ln in body_lines:
        if ln.x0 < gutter_x - 4.0 and ln.x1 > gutter_x + 4.0:
            classified.append((ln, 0))
        elif ln.x_mid < gutter_x:
            classified.append((ln, 1))
        else:
            classified.append((ln, 2))

    # Segment vertically into zones separated by full-width lines (e.g. top title/figure,
    # middle 2-col body, bottom full-width table/figure legend).
    full_lines = sorted([ln for ln, col in classified if col == 0], key=lambda l: l.y0)
    col_lines = [(ln, col) for ln, col in classified if col != 0]

    # Group contiguous full-width lines into vertical bands
    full_bands: list[tuple[float, float, list[_RawLine]]] = []
    for fl in full_lines:
        if full_bands and fl.y0 - full_bands[-1][1] < 24.0:
            prev_y0, prev_y1, prev_list = full_bands[-1]
            prev_list.append(fl)
            full_bands[-1] = (prev_y0, max(prev_y1, fl.y1), prev_list)
        else:
            full_bands.append((fl.y0, fl.y1, [fl]))

    # Build alternating vertical intervals (column-zone, full-band, column-zone, ...)
    ordered: list[tuple[_RawLine, int, int]] = []
    zone_idx = 0
    cursor_y = -1e9

    for band_y0, band_y1, band_lines in full_bands:
        # Column lines strictly above this full-width band
        above = [(ln, col) for ln, col in col_lines if cursor_y <= ln.y_mid < band_y0]
        if above:
            left = _merge_same_baseline_fragments([ln for ln, c in above if c == 1])
            right = _merge_same_baseline_fragments([ln for ln, c in above if c == 2])
            for ln in left:
                ordered.append((ln, 1, zone_idx))
            for ln in right:
                ordered.append((ln, 2, zone_idx))
            zone_idx += 1

        # Full-width band itself
        for ln in _merge_same_baseline_fragments(band_lines):
            ordered.append((ln, 0, zone_idx))
        zone_idx += 1
        cursor_y = band_y1

    # Remaining column lines below the last full-width band
    below = [(ln, col) for ln, col in col_lines if ln.y_mid >= cursor_y]
    if below:
        left = _merge_same_baseline_fragments([ln for ln, c in below if c == 1])
        right = _merge_same_baseline_fragments([ln for ln, c in below if c == 2])
        for ln in left:
            ordered.append((ln, 1, zone_idx))
        for ln in right:
            ordered.append((ln, 2, zone_idx))

    return ordered, 2


def _assign_proof_line_numbers(
    ordered_lines: list[tuple[_RawLine, int, int]],
    margin_nums: list[_RawLine],
    page_width: float,
) -> list[int | None]:
    """Map body lines to detected journal proof margin line numbers (interpolating 5-line steps)."""
    if not margin_nums:
        return [None] * len(ordered_lines)

    # Bucket margin numbers by side (left/center vs right)
    left_nums = sorted([m for m in margin_nums if m.x_mid < page_width * 0.55], key=lambda m: m.y_mid)
    right_nums = sorted([m for m in margin_nums if m.x_mid >= page_width * 0.45], key=lambda m: m.y_mid)

    def _lookup(ln: _RawLine, col: int) -> int | None:
        pool = right_nums if (col == 2 and right_nums) else (left_nums or right_nums)
        if not pool:
            return None
        # Direct vertical match (within 8pt)
        closest = min(pool, key=lambda m: abs(m.y_mid - ln.y_mid))
        if abs(closest.y_mid - ln.y_mid) <= 8.0:
            return int(closest.text)
        # Linear interpolation between bracketing margin numbers (e.g., 5, 10, 15)
        above = [m for m in pool if m.y_mid <= ln.y_mid]
        below = [m for m in pool if m.y_mid >= ln.y_mid]
        if above and below:
            a, b = above[-1], below[0]
            dy = b.y_mid - a.y_mid
            if dy > 1.0:
                frac = (ln.y_mid - a.y_mid) / dy
                va, vb = int(a.text), int(b.text)
                if 1 <= (vb - va) <= 10:
                    return int(round(va + frac * (vb - va)))
        return None

    return [_lookup(ln, col) for ln, col, _ in ordered_lines]


def _classify_section(text: str, current_section: str, is_heading_candidate: bool) -> str:
    clean = text.strip().rstrip(":").strip()
    if not clean or len(clean) > 70:
        return current_section
    # Once inside References, don't let paper titles starting with "Summary..." or "Methods..."
    # flip the section out of References; only explicit post-reference blocks can exit it.
    if current_section == "References":
        if re.match(r"^(?:funding\s+details|author\s+queries|queries\s+to\s+author)\b", clean, re.I):
            return "Declarations & Funding" if "funding" in clean.lower() else "Author Queries"
        return current_section
    if not is_heading_candidate and len(clean.split()) > 5:
        return current_section
    for pat, sec_name in SECTION_PATTERNS:
        if pat.match(clean):
            return sec_name
    return current_section


def _extract_tables(pdf_path: Path) -> list[ExtractedTable]:
    """Extract tables via pdfplumber (supporting both bordered grids and academic booktabs
    horizontal-rule tables) and detect empty columns (e.g., missing Grant IDs).
    """
    tables: list[ExtractedTable] = []
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            t_idx = 0
            for p_idx, page in enumerate(pdf.pages):
                raw_tables = page.extract_tables() or []
                if not raw_tables:
                    words = page.extract_words() or []
                    # Locate a "Funding details" / "Grant ID" table anchor and crop cleanly to it
                    # so body text above the table is never sucked into borderless table columns.
                    funding_anchor_y: float | None = None
                    for i, w in enumerate(words):
                        low_t = w["text"].lower()
                        if low_t == "funding" and i + 1 < len(words) and words[i + 1]["text"].lower() == "details":
                            funding_anchor_y = max(0.0, float(w["top"]) - 2.0)
                            break
                        if low_t == "s.no." or (low_t == "funder" and i + 1 < len(words) and words[i + 1]["text"].lower() == "name"):
                            funding_anchor_y = max(0.0, float(w["top"]) - 6.0)
                            break

                    if funding_anchor_y is not None:
                        sub = page.crop((page.width * 0.06, funding_anchor_y, page.width * 0.94, page.height * 0.92))
                        sub_lines = [ln.strip() for ln in (sub.extract_text() or "").splitlines() if ln.strip()]
                        # Parse clean funding table header + rows when "Grant ID" header is present
                        hdr_idx = next((i for i, l in enumerate(sub_lines) if "funder name" in l.lower() and "grant id" in l.lower()), None)
                        if hdr_idx is not None:
                            data_lines = [l for l in sub_lines[hdr_idx + 1 :] if re.match(r"^\d+\s+", l)]
                            if data_lines:
                                t_idx += 1
                                parsed_rows: list[list[str]] = []
                                for dl in data_lines:
                                    # Extract S.No., Funder name, Funder ID URL, and optional Grant ID after URL
                                    m_row = re.match(r"^(\d+)\s+(.+?)\s+(https?://\S+)\s*(.*)$", dl)
                                    if m_row:
                                        parsed_rows.append([m_row.group(1), m_row.group(2), m_row.group(3), m_row.group(4).strip()])
                                    else:
                                        parsed_rows.append([dl, "", "", ""])
                                headers = ["S.No.", "Funder name", "Funder ID", "Grant ID"]
                                empty_cols = [
                                    headers[c_i]
                                    for c_i in range(len(headers))
                                    if all(not r[c_i].strip() for r in parsed_rows)
                                ]
                                tables.append(
                                    ExtractedTable(
                                        table_id=f"T{t_idx}",
                                        page=p_idx + 1,
                                        caption="Funding details",
                                        headers=headers,
                                        rows=parsed_rows,
                                        empty_columns=empty_cols,
                                    )
                                )
                                continue
                for raw in raw_tables:
                    cleaned_rows = [
                        [("" if cell is None else re.sub(r"\s+", " ", str(cell)).strip()) for cell in row]
                        for row in raw
                        if row and any(c and str(c).strip() for c in row)
                    ]
                    if len(cleaned_rows) < 2:
                        continue
                    t_idx += 1
                    headers = cleaned_rows[0]
                    data_rows = cleaned_rows[1:]
                    empty_cols: list[str] = []
                    for c_i, h in enumerate(headers):
                        col_vals = [r[c_i] for r in data_rows if c_i < len(r)]
                        if h.strip() and all(not v.strip() for v in col_vals):
                            empty_cols.append(h.strip())
                    tables.append(
                        ExtractedTable(
                            table_id=f"T{t_idx}",
                            page=p_idx + 1,
                            headers=headers,
                            rows=data_rows,
                            empty_columns=empty_cols,
                        )
                    )
    except Exception:
        # Never crash ingestion on a quirky PDF table stream
        pass
    return tables


def parse_references(lines: list[TextLine]) -> list[ReferenceEntry]:
    """Parse individual bibliographic entries from lines tagged under the References section."""
    ref_lines = [ln for ln in lines if ln.section == "References"]
    if not ref_lines:
        return []

    # Skip the "References" heading line itself
    if ref_lines and re.match(r"^(?:references|bibliography|literature\s+cited)\s*$", ref_lines[0].text, re.I):
        ref_lines = ref_lines[1:]

    entries: list[ReferenceEntry] = []
    cur_lines: list[TextLine] = []

    # Detect entry boundaries: numbered refs ("1. Author..." / "[1] Author...") or hanging-indent / surname start
    numbered_pat = re.compile(r"^(?:\[\d+\]|\d+\.)\s+\S")
    author_start_pat = re.compile(r"^[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ'\-]+,\s+[A-Z]\.")

    is_numbered = sum(1 for ln in ref_lines if numbered_pat.match(ln.text)) >= max(3, len(ref_lines) // 10)

    def _flush() -> None:
        if not cur_lines:
            return
        raw = " ".join(l.text for l in cur_lines)
        raw = re.sub(r"-\s+", "-", raw)
        raw = re.sub(r"\s+", " ", raw).strip()
        # Rejoin DOIs broken across PDF line wraps (e.g. "doi:10. 1038/ s41467-..." or "doi:10.1073/pnas. 2524705123")
        raw_for_doi = re.sub(r"(10\.)\s+(\d{4,9}/)", r"\1\2", raw)
        raw_for_doi = re.sub(r"(10\.\d{4,9}/[^\s,;)\]]*?)\.\s+([A-Za-z0-9])", r"\1.\2", raw_for_doi)
        raw_for_doi = re.sub(r"(10\.\d{4,9}/[^\s,;)\]]*?/)\s+([A-Za-z0-9])", r"\1\2", raw_for_doi)
        raw_for_doi = re.sub(r"(10\.\d{4,9}/[^\s,;)\]]*?-)\s+([A-Za-z0-9])", r"\1\2", raw_for_doi)
        if len(raw) < 15:
            return
        doi_m = _DOI_RE.search(raw_for_doi)
        yr_m = _YEAR_RE.search(raw)
        first_author = ""
        m_auth = re.match(r"^(?:\[\d+\]\s*|\d+\.\s*)?([A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'\-\s]{1,35}?)(?:,|\set\s+al\.|\s\()", raw)
        if m_auth:
            first_author = m_auth.group(1).strip()
        entries.append(
            ReferenceEntry(
                ref_id=f"R{len(entries) + 1}",
                line_start=cur_lines[0].line_no,
                line_end=cur_lines[-1].line_no,
                raw_text=raw,
                first_author=first_author,
                year=yr_m.group(1) if yr_m else "",
                doi=doi_m.group(0).rstrip(".") if doi_m else None,
            )
        )

    for idx, ln in enumerate(ref_lines):
        starts_new = False
        if not cur_lines:
            starts_new = False
        elif is_numbered:
            starts_new = bool(numbered_pat.match(ln.text))
        else:
            # Hanging indent check OR author-comma-initial start after a sentence end
            prev = cur_lines[-1]
            same_col = prev.page == ln.page and prev.column == ln.column
            outdented = same_col and (prev.bbox[0] - ln.bbox[0] > 6.0)
            prev_ended = prev.text.rstrip().endswith(".") or bool(_DOI_RE.search(prev.text))
            if outdented or (author_start_pat.match(ln.text) and prev_ended):
                starts_new = True

        if starts_new:
            _flush()
            cur_lines = [ln]
        else:
            cur_lines.append(ln)

    _flush()
    return entries


def parse_pdf(pdf_path: Path) -> tuple[
    list[TextLine],
    list[ExtractedTable],
    list[ReferenceEntry],
    dict[int, int],
    bool,
    int,
]:
    """Parse a PDF into ordered TextLines, Tables, References, column map, and line-number metadata."""
    doc = fitz.open(str(pdf_path))
    page_count = len(doc)
    pages_lines = _extract_raw_lines(doc)
    excluded_hf = _detect_running_headers_footers(pages_lines)

    # Determine median body font size to spot headings
    all_sizes = [ln.font_size for pl in pages_lines for ln in pl]
    median_size = sorted(all_sizes)[len(all_sizes) // 2] if all_sizes else 10.0

    # Check across document whether existing proof margin line numbers are present
    page_margin_splits: list[tuple[list[_RawLine], list[_RawLine], list[_RawLine]]] = []
    pages_with_margin_nums = 0
    for p_idx, raw_lines in enumerate(pages_lines):
        filtered = [ln for l_idx, ln in enumerate(raw_lines) if (p_idx, l_idx) not in excluded_hf]
        pw = float(doc[p_idx].rect.width)
        m_nums, body_after_nums = _extract_margin_line_numbers(filtered, pw)
        m_aqs, body = _extract_margin_aq_markers(body_after_nums, pw)
        if len(m_nums) >= 3:
            pages_with_margin_nums += 1
        page_margin_splits.append((m_nums, m_aqs, body))

    has_existing_line_numbers = pages_with_margin_nums >= max(1, int(page_count * 0.25))
    first_numbered_page_idx = next(
        (i for i, (m_nums, _aqs, _b) in enumerate(page_margin_splits) if len(m_nums) >= 2),
        0,
    )

    text_lines: list[TextLine] = []
    columns_per_page: dict[int, int] = {}
    current_section = "Title & Front Matter"
    seq_line_no = 0
    last_proof_no = 0

    for p_idx, (m_nums, m_aqs, body) in enumerate(page_margin_splits):
        pw = float(doc[p_idx].rect.width)
        ordered, col_count = _order_page_lines(body, pw)
        columns_per_page[p_idx + 1] = col_count

        is_pre_article_cover = has_existing_line_numbers and p_idx < first_numbered_page_idx
        proof_nos = (
            _assign_proof_line_numbers(ordered, m_nums, pw)
            if (has_existing_line_numbers and not is_pre_article_cover)
            else [None] * len(ordered)
        )

        page_created: list[TextLine] = []
        for idx_on_page, ((raw_ln, col, zone_idx), p_no) in enumerate(zip(ordered, proof_nos), start=1):
            seq_line_no += 1
            if is_pre_article_cover:
                # Use negative non-colliding synthetic line_no for unnumbered AQ cover pages
                # so cover lines never collide with article margin lines L1..L65.
                line_no = -((p_idx + 1) * 1000 + idx_on_page)
                line_id = f"P{p_idx + 1}:C{idx_on_page}"
            elif has_existing_line_numbers:
                if p_no is not None:
                    line_no = p_no
                    last_proof_no = p_no
                else:
                    last_proof_no += 1
                    line_no = last_proof_no
                line_id = f"L{line_no}"
            else:
                line_no = seq_line_no
                line_id = f"L{line_no}"

            is_heading = raw_ln.is_bold or raw_ln.font_size >= median_size * 1.12
            if is_pre_article_cover:
                current_section = "Author Queries"
            else:
                if current_section == "Author Queries" and p_idx == first_numbered_page_idx:
                    current_section = "Title & Front Matter"
                current_section = _classify_section(raw_ln.text, current_section, is_heading)
            red_spans = raw_ln.red_spans or []

            tline = TextLine(
                line_id=line_id,
                line_no=line_no,
                proof_line_no=p_no,
                page=p_idx + 1,
                column=col,
                zone_index=zone_idx,
                bbox=(raw_ln.x0, raw_ln.y0, raw_ln.x1, raw_ln.y1),
                text=raw_ln.text,
                section=current_section,
                has_copyedit_red=bool(red_spans),
                copyedit_red_spans=red_spans,
            )
            page_created.append(tline)

        _attach_margin_aqs(page_created, m_aqs, pw)
        text_lines.extend(page_created)

    doc.close()

    tables = _extract_tables(pdf_path)
    references = parse_references(text_lines)
    return text_lines, tables, references, columns_per_page, has_existing_line_numbers, page_count


def stamp_line_numbered_pdf(
    source_pdf_path: Path,
    output_pdf_path: Path,
    lines: list[TextLine],
    has_existing_line_numbers: bool = False,
) -> Path:
    """Create a reference PDF with crisp margin line numbers stamped next to each line.

    For two-column pages, Column 1 is stamped in the left margin and Column 2 in the right margin.
    If the PDF already has proof margin line numbers, stamps subtle blue index tags only on lines
    without a visible margin number (or copies cleanly if already fully numbered).
    """
    doc = fitz.open(str(source_pdf_path))
    lines_by_page: dict[int, list[TextLine]] = {}
    for ln in lines:
        lines_by_page.setdefault(ln.page, []).append(ln)

    for page_num, page_lines in lines_by_page.items():
        if page_num < 1 or page_num > len(doc):
            continue
        page = doc[page_num - 1]
        pw = float(page.rect.width)
        for ln in page_lines:
            if has_existing_line_numbers and ln.proof_line_no is not None:
                continue
            x0, y0, x1, y1 = ln.bbox
            if y1 <= y0:
                continue
            label = str(ln.line_no)
            baseline_y = y1 - 1.5
            # Left margin for full-width & Column 1; right margin for Column 2
            if ln.column == 2:
                stamp_x = min(pw - 26.0, max(x1 + 6.0, pw - 34.0))
            else:
                stamp_x = max(6.0, min(x0 - 26.0, 12.0))

            page.insert_text(
                fitz.Point(stamp_x, baseline_y),
                label,
                fontsize=6.5,
                fontname="helv",
                color=(0.15, 0.35, 0.75),
                overlay=True,
            )

    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_pdf_path), garbage=3, deflate=True)
    doc.close()
    return output_pdf_path
