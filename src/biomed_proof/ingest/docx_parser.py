"""Word (.docx) parser with Track Changes / Comments extraction, LibreOffice PDF bridge,
fallback synthetic line numbering, and paragraph-to-line alignment for native Word comment export.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import textwrap
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from docx import Document
from PIL import Image
from rapidfuzz import fuzz

from biomed_proof.ingest.pdf_parser import _classify_section, parse_references
from biomed_proof.models import (
    AuthorMark,
    DocxParagraphRecord,
    ExtractedFigure,
    ExtractedTable,
    FigureTile,
    ReferenceEntry,
    TextLine,
)

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W_PREFIX = f"{{{W_NS}}}"


def find_libreoffice() -> str | None:
    """Locate headless LibreOffice (`soffice`) if installed on the system."""
    for candidate in (
        "soffice",
        "libreoffice",
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        "/Applications/LibreOffice.app/Contents/MacOS/soffice",
    ):
        found = shutil.which(candidate)
        if found:
            return found
        if Path(candidate).exists():
            return candidate
    return None


def convert_docx_to_pdf(docx_path: Path, out_dir: Path) -> Path | None:
    """Convert .docx to .pdf via headless LibreOffice for exact visual layout & line numbers."""
    soffice = find_libreoffice()
    if not soffice:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [
                soffice,
                "--headless",
                "--norestore",
                "--convert-to",
                "pdf",
                "--outdir",
                str(out_dir),
                str(docx_path),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
        expected = out_dir / f"{docx_path.stem}.pdf"
        if expected.exists():
            return expected
    except Exception:
        return None
    return None


def extract_docx_structure(
    docx_path: Path,
) -> tuple[list[DocxParagraphRecord], list[ExtractedTable], list[AuthorMark]]:
    """Extract paragraphs, tables, existing Word comments, and Track Changes from a .docx file."""
    doc = Document(str(docx_path))

    paragraphs: list[DocxParagraphRecord] = []
    for idx, para in enumerate(doc.paragraphs):
        txt = para.text.strip()
        style = para.style.name if para.style else ""
        paragraphs.append(DocxParagraphRecord(para_idx=idx, style=style, text=txt))

    tables: list[ExtractedTable] = []
    for t_i, tbl in enumerate(doc.tables):
        rows_data: list[list[str]] = []
        for row in tbl.rows:
            rows_data.append([re.sub(r"\s+", " ", cell.text).strip() for cell in row.cells])
        if len(rows_data) < 2:
            continue
        headers = rows_data[0]
        body_rows = rows_data[1:]
        empty_cols: list[str] = []
        for c_i, h in enumerate(headers):
            vals = [r[c_i] for r in body_rows if c_i < len(r)]
            if h.strip() and all(not v.strip() for v in vals):
                empty_cols.append(h.strip())
        tables.append(
            ExtractedTable(
                table_id=f"T{t_i + 1}",
                page=1,
                headers=headers,
                rows=body_rows,
                empty_columns=empty_cols,
            )
        )

    marks = _extract_docx_xml_marks(docx_path)
    return paragraphs, tables, marks


def _extract_docx_xml_marks(docx_path: Path) -> list[AuthorMark]:
    """Parse word/comments.xml and Track Changes (<w:ins>, <w:del>) from the .docx archive."""
    marks: list[AuthorMark] = []
    try:
        with zipfile.ZipFile(str(docx_path), "r") as zf:
            names = set(zf.namelist())

            # 1. Existing Word comments
            comments_meta: dict[str, tuple[str, str]] = {}
            if "word/comments.xml" in names:
                c_root = ET.fromstring(zf.read("word/comments.xml"))
                for c_el in c_root.findall(f"{W_PREFIX}comment"):
                    cid = c_el.attrib.get(f"{W_PREFIX}id", "")
                    author = c_el.attrib.get(f"{W_PREFIX}author", "")
                    c_text = "".join(t.text or "" for t in c_el.iter(f"{W_PREFIX}t")).strip()
                    comments_meta[cid] = (author, c_text)

            if "word/document.xml" in names:
                d_root = ET.fromstring(zf.read("word/document.xml"))

                # Collect commented text spans
                active_cids: set[str] = set()
                comment_spans: dict[str, list[str]] = {cid: [] for cid in comments_meta}
                for el in d_root.iter():
                    if el.tag == f"{W_PREFIX}commentRangeStart":
                        cid = el.attrib.get(f"{W_PREFIX}id", "")
                        if cid in comments_meta:
                            active_cids.add(cid)
                    elif el.tag == f"{W_PREFIX}commentRangeEnd":
                        cid = el.attrib.get(f"{W_PREFIX}id", "")
                        active_cids.discard(cid)
                    elif el.tag == f"{W_PREFIX}t" and active_cids and el.text:
                        for cid in active_cids:
                            comment_spans[cid].append(el.text)

                for cid, (author, c_text) in comments_meta.items():
                    covered = "".join(comment_spans.get(cid, [])).strip()
                    marks.append(
                        AuthorMark(
                            mark_id=f"WC{len(marks) + 1}",
                            source="docx_comment",
                            mark_type="Comment",
                            covered_text=covered[:300],
                            comment=c_text[:500],
                            author=author,
                        )
                    )

                # 2. Track Changes insertions (<w:ins>) and deletions (<w:del>)
                for ins in d_root.iter(f"{W_PREFIX}ins"):
                    txt = "".join(t.text or "" for t in ins.iter(f"{W_PREFIX}t")).strip()
                    if txt:
                        marks.append(
                            AuthorMark(
                                mark_id=f"WTI{len(marks) + 1}",
                                source="docx_insert",
                                mark_type="TrackChangeInsert",
                                covered_text=txt[:300],
                                author=ins.attrib.get(f"{W_PREFIX}author", ""),
                            )
                        )
                for dele in d_root.iter(f"{W_PREFIX}del"):
                    txt = "".join(t.text or "" for t in dele.iter(f"{W_PREFIX}delText")).strip()
                    if txt:
                        marks.append(
                            AuthorMark(
                                mark_id=f"WTD{len(marks) + 1}",
                                source="docx_delete",
                                mark_type="TrackChangeDelete",
                                covered_text=txt[:300],
                                author=dele.attrib.get(f"{W_PREFIX}author", ""),
                            )
                        )
    except Exception:
        pass
    return marks


def extract_docx_embedded_figures(
    docx_path: Path,
    figures_dir: Path,
    lines: list[TextLine],
) -> list[ExtractedFigure]:
    """Extract embedded images directly from word/media/* (used as fallback or high-res supplement)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    figures: list[ExtractedFigure] = []

    caption_lines = [
        ln
        for ln in lines
        if re.match(r"^(?:fig\.?|figure|supplementary\s+fig\.?|extended\s+data\s+fig\.?)\s*s?\d+", ln.text, re.I)
    ]

    try:
        with zipfile.ZipFile(str(docx_path), "r") as zf:
            media_files = sorted(
                n
                for n in zf.namelist()
                if n.startswith("word/media/")
                and n.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"))
            )
            for idx, mpath in enumerate(media_files):
                ext = Path(mpath).suffix.lower()
                raw_out = figures_dir / f"docx_fig_{idx + 1}{ext}"
                raw_out.write_bytes(zf.read(mpath))
                try:
                    with Image.open(raw_out) as im:
                        w, h = im.size
                        # Convert non-PNG images to PNG for universal VLM compatibility
                        if ext != ".png":
                            png_out = figures_dir / f"docx_fig_{idx + 1}.png"
                            im.convert("RGB").save(png_out)
                            raw_out.unlink(missing_ok=True)
                            raw_out = png_out
                except Exception:
                    continue

                if w < 120 or h < 120:
                    # Skip tiny icons/bullets
                    raw_out.unlink(missing_ok=True)
                    continue

                cap = caption_lines[idx] if idx < len(caption_lines) else None
                fig_id = f"Fig{idx + 1}"
                label = f"Fig. {idx + 1}"
                if cap:
                    m_lbl = re.match(
                        r"^((?:Supplementary\s+|Extended\s+Data\s+)?Fig(?:ure)?\.?\s*S?\d+[A-Z]?)",
                        cap.text,
                        re.I,
                    )
                    if m_lbl:
                        label = m_lbl.group(1)

                tiles = _tile_image_if_large(raw_out, figures_dir, fig_id, page=cap.page if cap else 1)
                figures.append(
                    ExtractedFigure(
                        figure_id=fig_id,
                        label=label,
                        page=cap.page if cap else 1,
                        caption_text=cap.text if cap else "",
                        caption_line_start=cap.line_no if cap else None,
                        caption_line_end=cap.line_no if cap else None,
                        tiles=tiles,
                    )
                )
    except Exception:
        pass
    return figures


def _tile_image_if_large(
    img_path: Path,
    out_dir: Path,
    fig_id: str,
    page: int,
) -> list[FigureTile]:
    """Split large images into overlapping tiles so VLMs can read fine-print axis/gene labels."""
    tiles: list[FigureTile] = []
    with Image.open(img_path) as im:
        w, h = im.size
        # Always include full image if moderately sized; tile if tall/dense
        if h <= 1150 and w <= 1600:
            tiles.append(
                FigureTile(
                    tile_id=f"{fig_id}_full",
                    figure_id=fig_id,
                    page=page,
                    tile_index=0,
                    region_label="full",
                    image_path=str(img_path),
                    width=w,
                    height=h,
                )
            )
            return tiles

        overlap = 80
        mid_y = h // 2
        if w > 1600 and h > 1600:
            mid_x = w // 2
            boxes = [
                ("top_left", (0, 0, min(w, mid_x + overlap), min(h, mid_y + overlap))),
                ("top_right", (max(0, mid_x - overlap), 0, w, min(h, mid_y + overlap))),
                ("bottom_left", (0, max(0, mid_y - overlap), min(w, mid_x + overlap), h)),
                ("bottom_right", (max(0, mid_x - overlap), max(0, mid_y - overlap), w, h)),
            ]
        else:
            boxes = [
                ("top", (0, 0, w, min(h, mid_y + overlap))),
                ("bottom", (0, max(0, mid_y - overlap), w, h)),
            ]

        for t_i, (region_label, box) in enumerate(boxes):
            cropped = im.crop(box)
            out_path = out_dir / f"{img_path.stem}_{region_label}.png"
            cropped.save(out_path)
            tiles.append(
                FigureTile(
                    tile_id=f"{fig_id}_{region_label}",
                    figure_id=fig_id,
                    page=page,
                    tile_index=t_i,
                    region_label=region_label,
                    image_path=str(out_path),
                    width=cropped.width,
                    height=cropped.height,
                )
            )
    return tiles


def build_synthetic_lines_from_docx(
    paragraphs: list[DocxParagraphRecord],
    wrap_width: int = 92,
) -> tuple[list[TextLine], list[ReferenceEntry]]:
    """Fallback when LibreOffice is unavailable: wrap paragraphs into deterministic numbered lines."""
    lines: list[TextLine] = []
    current_section = "Title & Front Matter"
    line_no = 0
    lines_per_page = 46

    for p in paragraphs:
        if not p.text:
            continue
        is_heading = p.style.lower().startswith("heading") or len(p.text) <= 55
        current_section = _classify_section(p.text, current_section, is_heading)

        wrapped = textwrap.wrap(p.text, width=wrap_width, break_long_words=False) or [p.text]
        for wline in wrapped:
            line_no += 1
            page_est = (line_no - 1) // lines_per_page + 1
            lines.append(
                TextLine(
                    line_id=f"L{line_no}",
                    line_no=line_no,
                    page=page_est,
                    column=0,
                    text=wline,
                    section=current_section,
                    docx_para_idx=p.para_idx,
                )
            )

    refs = parse_references(lines)
    return lines, refs


def align_lines_to_docx_paragraphs(
    lines: list[TextLine],
    paragraphs: list[DocxParagraphRecord],
) -> None:
    """Attach `docx_para_idx` onto PDF-extracted lines (from LibreOffice) via fuzzy alignment."""
    non_empty = [p for p in paragraphs if p.text.strip()]
    if not non_empty:
        return

    cursor = 0
    for ln in lines:
        if ln.docx_para_idx is not None:
            continue
        probe = ln.text.strip()
        if len(probe) < 6:
            continue
        # Search a rolling window ahead (and slight backtrack) for fast O(N) alignment
        win_start = max(0, cursor - 2)
        win_end = min(len(non_empty), cursor + 15)
        best_idx: int | None = None
        best_score = 0.0
        for j in range(win_start, win_end):
            p_text = non_empty[j].text
            if probe.lower() in p_text.lower():
                best_idx = j
                best_score = 100.0
                break
            score = fuzz.partial_ratio(probe.lower(), p_text.lower())
            if score > best_score:
                best_score = score
                best_idx = j
        if best_idx is not None and best_score >= 78.0:
            ln.docx_para_idx = non_empty[best_idx].para_idx
            cursor = best_idx
