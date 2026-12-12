"""High-resolution PDF figure & image extractor with overlapping smart tiling
and embedded PDF vector-text extraction.
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf as fitz
from PIL import Image

from biomed_proof.models import ExtractedFigure, FigureTile, TextLine

_CAPTION_START_RE = re.compile(
    r"^((?:Supplementary\s+|Extended\s+Data\s+)?Fig(?:ure)?\.?\s*S?\d+[A-Z]?)\b[.:]?\s*",
    re.I,
)
_FIG_CITE_RE = re.compile(
    r"\b((?:Supplementary\s+|Extended\s+Data\s+)?Fig(?:ure|s)?\.?\s*S?\d+(?:\s*[A-Za-z][′']?(?:\s*[-–,]\s*[A-Za-z][′']?)*)?)",
    re.I,
)


def _normalize_fig_key(label: str) -> str:
    """Normalize 'Figure 3', 'Fig. 3D', 'Supplementary Fig. S6E' -> 'fig3' or 'figs6'."""
    m = re.search(r"(S?\d+)", label, re.I)
    if not m:
        return label.lower().strip()
    is_supp = "supp" in label.lower() or "extended" in label.lower() or m.group(1).upper().startswith("S")
    num = m.group(1).upper().lstrip("S")
    return f"figs{num}" if is_supp else f"fig{num}"


def _find_figure_captions(lines: list[TextLine]) -> dict[int, list[tuple[str, int, int, str, tuple[float, float, float, float]]]]:
    """Group figure captions by page: (label, line_start, line_end, caption_text, caption_bbox)."""
    by_page: dict[int, list[tuple[str, int, int, str, tuple[float, float, float, float]]]] = {}
    i = 0
    while i < len(lines):
        ln = lines[i]
        m = _CAPTION_START_RE.match(ln.text.strip())
        if not m:
            i += 1
            continue
        # Ensure this looks like a caption rather than a sentence fragment starting with "Fig. 2 shows..."
        rest = ln.text.strip()[m.end() :]
        if re.match(r"^(?:shows?|demonstrates?|illustrates?|depicts?|summarises?|summarizes?)\b", rest, re.I):
            i += 1
            continue

        label = m.group(1).strip()
        cap_lines = [ln]
        j = i + 1
        while j < len(lines) and lines[j].page == ln.page:
            nxt = lines[j]
            if _CAPTION_START_RE.match(nxt.text.strip()):
                break
            # Stop if vertical jump > 26pt or section changed abruptly
            prev = cap_lines[-1]
            if nxt.column == prev.column and (nxt.bbox[1] - prev.bbox[3]) > 24.0:
                break
            if len(cap_lines) >= 25:
                break
            cap_lines.append(nxt)
            j += 1

        cap_text = " ".join(c.text for c in cap_lines)
        bbox = (
            min(c.bbox[0] for c in cap_lines),
            min(c.bbox[1] for c in cap_lines),
            max(c.bbox[2] for c in cap_lines),
            max(c.bbox[3] for c in cap_lines),
        )
        by_page.setdefault(ln.page, []).append(
            (label, cap_lines[0].line_no, cap_lines[-1].line_no, cap_text, bbox)
        )
        i = j
    return by_page


def _compute_visual_figure_regions(page: fitz.Page) -> list[fitz.Rect]:
    """Detect bounding boxes of raster images and dense vector plots on a PDF page."""
    pw, ph = float(page.rect.width), float(page.rect.height)
    page_area = pw * ph
    rects: list[fitz.Rect] = []

    # 1. Embedded raster image rectangles
    for img_info in page.get_images(full=True):
        xref = img_info[0]
        try:
            for r in page.get_image_rects(xref):
                if r.width >= 60 and r.height >= 60 and (r.width * r.height) / page_area >= 0.015:
                    rects.append(r)
        except Exception:
            continue

    # 2. Vector graphics/plots (drawings)
    try:
        drawings = page.get_drawings()
        if len(drawings) >= 15:
            d_rects = [
                fitz.Rect(d["rect"])
                for d in drawings
                if d.get("rect")
                and d["rect"].y0 > ph * 0.05
                and d["rect"].y1 < ph * 0.94
                and d["rect"].width < pw * 0.96
                and d["rect"].height < ph * 0.90
            ]
            if d_rects:
                # Merge nearby vector drawing primitives into plot regions
                merged_draw = _merge_rects(d_rects, margin=18.0)
                for mr in merged_draw:
                    if mr.width >= 100 and mr.height >= 80 and (mr.width * mr.height) / page_area >= 0.04:
                        rects.append(mr)
    except Exception:
        pass

    if not rects:
        return []
    return _merge_rects(rects, margin=22.0)


def _merge_rects(rects: list[fitz.Rect], margin: float = 18.0) -> list[fitz.Rect]:
    """Iteratively merge overlapping or adjacent rectangles within `margin` points."""
    merged = [fitz.Rect(r) for r in rects]
    changed = True
    while changed:
        changed = False
        out: list[fitz.Rect] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            cur = fitz.Rect(merged[i])
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                expanded = fitz.Rect(
                    cur.x0 - margin, cur.y0 - margin, cur.x1 + margin, cur.y1 + margin
                )
                if expanded.intersects(merged[j]):
                    cur.include_rect(merged[j])
                    used[j] = True
                    changed = True
            out.append(cur)
        merged = out
    return sorted(merged, key=lambda r: (round(r.y0, 1), round(r.x0, 1)))


def _extract_vector_text_in_rect(page: fitz.Page, rect: fitz.Rect) -> tuple[list[str], list[str]]:
    """Extract selectable vector text inside a figure box (axis labels, gene names, panel keys),
    filtering out pure numeric tick marks so gene/legend labels are never crowded out.
    """
    tokens: list[str] = []
    lines_out: list[str] = []
    seen_lines: set[str] = set()
    pure_num_re = re.compile(r"^[\s\-+±.,0-9%eE×x]+$")
    try:
        d = page.get_text("dict", clip=rect)
        for b in d.get("blocks", []):
            if b.get("type") != 0:
                continue
            for ln in b.get("lines", []):
                txt = "".join(s.get("text", "") for s in ln.get("spans", [])).strip()
                if not txt or pure_num_re.match(txt):
                    continue
                if txt not in seen_lines:
                    seen_lines.add(txt)
                    lines_out.append(txt)
                for tok in re.split(r"[\s,;()]+", txt):
                    tok = tok.strip()
                    if len(tok) >= 2 and not pure_num_re.match(tok):
                        tokens.append(tok)
    except Exception:
        pass
    # Deduplicate preserving order
    seen_t: set[str] = set()
    uniq_tokens = [t for t in tokens if not (t in seen_t or seen_t.add(t))]
    return uniq_tokens, lines_out


def _render_and_tile_figure(
    page: fitz.Page,
    clip_rect: fitz.Rect,
    out_dir: Path,
    fig_id: str,
    page_num: int,
    dpi: int = 250,
    overlap_px: int = 90,
) -> list[FigureTile]:
    """Render a figure region at high DPI and split into overlapping tiles for crisp VLM reading."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Pad clip slightly without exceeding page bounds
    padded = fitz.Rect(
        max(0.0, clip_rect.x0 - 8.0),
        max(0.0, clip_rect.y0 - 8.0),
        min(float(page.rect.width), clip_rect.x1 + 8.0),
        min(float(page.rect.height), clip_rect.y1 + 8.0),
    )
    pix = page.get_pixmap(clip=padded, dpi=dpi, alpha=False)
    full_path = out_dir / f"{fig_id}_p{page_num}_full.png"
    pix.save(str(full_path))

    tiles: list[FigureTile] = []
    with Image.open(full_path) as im:
        w, h = im.size
        # Always keep the full overview if compact, else generate overlapping zoomed tiles
        if h <= 1150 and w <= 1550:
            tiles.append(
                FigureTile(
                    tile_id=f"{fig_id}_p{page_num}_full",
                    figure_id=fig_id,
                    page=page_num,
                    tile_index=0,
                    region_label="full",
                    bbox=(padded.x0, padded.y0, padded.x1, padded.y1),
                    image_path=str(full_path),
                    width=w,
                    height=h,
                )
            )
            return tiles

        mid_y = h // 2
        if w > 1550 and h > 1550:
            mid_x = w // 2
            splits = [
                ("q1_top_left", (0, 0, min(w, mid_x + overlap_px), min(h, mid_y + overlap_px))),
                ("q2_top_right", (max(0, mid_x - overlap_px), 0, w, min(h, mid_y + overlap_px))),
                ("q3_bottom_left", (0, max(0, mid_y - overlap_px), min(w, mid_x + overlap_px), h)),
                ("q4_bottom_right", (max(0, mid_x - overlap_px), max(0, mid_y - overlap_px), w, h)),
            ]
        else:
            splits = [
                ("top", (0, 0, w, min(h, mid_y + overlap_px))),
                ("bottom", (0, max(0, mid_y - overlap_px), w, h)),
            ]

        for idx, (region_label, box) in enumerate(splits):
            crop = im.crop(box)
            tile_path = out_dir / f"{fig_id}_p{page_num}_{region_label}.png"
            crop.save(str(tile_path))
            tiles.append(
                FigureTile(
                    tile_id=f"{fig_id}_p{page_num}_{region_label}",
                    figure_id=fig_id,
                    page=page_num,
                    tile_index=idx,
                    region_label=region_label,
                    bbox=(padded.x0, padded.y0, padded.x1, padded.y1),
                    image_path=str(tile_path),
                    width=crop.width,
                    height=crop.height,
                )
            )
    return tiles


def _is_stub_caption(text: str) -> bool:
    low = (text or "").strip().lower()
    return (
        "see next page for legend" in low
        or "see previous page for legend" in low
        or "legend on next page" in low
        or len(low) < 45
    )


def extract_pdf_figures(
    pdf_path: Path,
    lines: list[TextLine],
    out_dir: Path,
    dpi: int = 250,
) -> list[ExtractedFigure]:
    """Detect all figures in a PDF, crop high-res overlapping tiles, extract embedded vector text,
    and link each figure to its full caption (including cross-page legends like 'See next page
    for legend') and citing body lines.
    """
    captions_by_page = _find_figure_captions(lines)

    # Build a global lookup of the longest full caption per normalized figure key (e.g. 'fig1')
    # so journal proofs with "Fig. 1. See next page for legend." automatically pull the full
    # legend from page N+1!
    best_caption_by_key: dict[str, tuple[str, int, int, str]] = {}
    for _pg, caps in captions_by_page.items():
        for label, l_start, l_end, cap_text, _bbox in caps:
            key = _normalize_fig_key(label)
            existing = best_caption_by_key.get(key)
            if existing is None:
                best_caption_by_key[key] = (label, l_start, l_end, cap_text)
            else:
                # Prefer non-stub captions, then longer captions
                ex_stub = _is_stub_caption(existing[3])
                cur_stub = _is_stub_caption(cap_text)
                if (ex_stub and not cur_stub) or (ex_stub == cur_stub and len(cap_text) > len(existing[3])):
                    best_caption_by_key[key] = (label, l_start, l_end, cap_text)

    # Pre-index citing lines by normalized figure key (e.g. 'fig3', 'figs6')
    citations_map: dict[str, list[int]] = {}
    for ln in lines:
        for m in _FIG_CITE_RE.finditer(ln.text):
            key = _normalize_fig_key(m.group(1))
            citations_map.setdefault(key, [])
            if ln.line_no not in citations_map[key]:
                citations_map[key].append(ln.line_no)

    figures: list[ExtractedFigure] = []
    doc = fitz.open(str(pdf_path))
    try:
        for page_idx in range(len(doc)):
            page_num = page_idx + 1
            page = doc[page_idx]
            pw, ph = float(page.rect.width), float(page.rect.height)
            regions = _compute_visual_figure_regions(page)
            page_caps = captions_by_page.get(page_num, [])

            if not regions and not page_caps:
                continue

            # Only synthesize a visual region from a caption if this page actually looks like
            # a figure page (not a legend-only page whose figure lives on the previous page)
            if not regions and page_caps:
                for label, l_start, l_end, cap_text, cap_bbox in page_caps:
                    if cap_bbox[1] > ph * 0.35 and _is_stub_caption(cap_text):
                        regions.append(
                            fitz.Rect(pw * 0.04, ph * 0.05, pw * 0.96, max(ph * 0.15, cap_bbox[1] - 4.0))
                        )

            # Match each visual region to the closest caption on the same page
            used_caps: set[int] = set()
            for r_i, rect in enumerate(regions):
                matched_cap = None
                best_dist = 1e9
                for c_i, cap in enumerate(page_caps):
                    if c_i in used_caps:
                        continue
                    cap_y0 = cap[4][1]
                    dist = abs(cap_y0 - rect.y1)
                    if dist < best_dist:
                        best_dist = dist
                        matched_cap = (c_i, cap)

                if matched_cap is not None:
                    c_i, (label, l_start, l_end, cap_text, _) = matched_cap
                    used_caps.add(c_i)
                else:
                    label = f"Page {page_num} Visual {r_i + 1}"
                    l_start = l_end = None
                    cap_text = ""

                fig_key = _normalize_fig_key(label)
                # Upgrade stub ("See next page for legend") captions to the full cross-page legend
                if fig_key in best_caption_by_key and (_is_stub_caption(cap_text) or not cap_text):
                    _full_lbl, full_start, full_end, full_text = best_caption_by_key[fig_key]
                    if len(full_text) > len(cap_text):
                        cap_text = full_text
                        l_start = full_start
                        l_end = full_end

                fig_id = f"fig_{len(figures) + 1}_{re.sub(r'[^a-z0-9]+', '_', fig_key)}"
                vec_tokens, vec_lines = _extract_vector_text_in_rect(page, rect)
                tiles = _render_and_tile_figure(page, rect, out_dir, fig_id, page_num, dpi=dpi)

                figures.append(
                    ExtractedFigure(
                        figure_id=fig_id,
                        label=label,
                        page=page_num,
                        bbox=(rect.x0, rect.y0, rect.x1, rect.y1),
                        caption_text=cap_text,
                        caption_line_start=l_start,
                        caption_line_end=l_end,
                        vector_text_tokens=vec_tokens,
                        vector_text_lines=vec_lines,
                        tiles=tiles,
                        citing_line_nos=citations_map.get(fig_key, []),
                    )
                )
    finally:
        doc.close()

    return figures
