"""Comprehensive end-to-end tests for biomed-proof:
- Two-column & mixed-zone PDF layout detection + reading order + line-numbered PDF stamping
- Journal proof existing margin line-number preservation + PDF annotations + Author Queries
- High-resolution figure cropping + PDF vector text extraction
- Word (.docx) ingestion + Track Changes/Comments + native Word margin comments export
- Deterministic biomedical checks + grounding verifier + pluggable VLM orchestrator + skill installer
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pymupdf as fitz
from docx import Document
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from biomed_proof.audit.orchestrator import run_full_audit
from biomed_proof.audit.reporter import (
    export_annotated_docx,
    export_annotated_pdf,
    export_csv,
    export_markdown,
)
from biomed_proof.checks.deterministic import run_deterministic_findings
from biomed_proof.cli import app as cli_app
from biomed_proof.ingest.pipeline import prepare_document
from biomed_proof.models import DocumentMode, FindingCategory, ModelConfig, VerificationStatus

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _make_two_column_pdf(path: Path) -> Path:
    """Create a realistic mixed-zone PDF: full-width title, two-column body, full-width footer."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)  # US Letter

    # Full-width title spanning across x=50..560
    page.insert_text((55, 60), "Cardiac Macrophage Remodelling in Adult Zebrafish Heart Regeneration", fontsize=13)
    page.insert_text((55, 80), "Abstract: Here we characterise cardio-immune and cardiac-immune interactions.", fontsize=9.5)

    # Left column (x=55..285)
    left_lines = [
        "Introduction",
        "LEFT_COL_LINE_1 Zebrafish hearts regenerate robustly.",
        "LEFT_COL_LINE_2 Cells were anaesthetised and washed.",
        "LEFT_COL_LINE_3 Buffer: 1xHBSS/10 mM/0.25% BSA.",
        "LEFT_COL_LINE_4 Rinse with 1xDBPS prior to sorting.",
        "LEFT_COL_LINE_5 Top 30° of each macrophage state.",
        "LEFT_COL_LINE_6 Data was normalized in Numpy and Github.",
    ]
    y = 130
    for txt in left_lines:
        page.insert_text((55, y), txt, fontsize=9)
        y += 16

    # Right column (x=320..585)
    right_lines = [
        "Methods",
        "RIGHT_COL_LINE_1 AFOG staining was performed as previously described.",
        "RIGHT_COL_LINE_2 FACS icon by Helicase 11 undefined.",
        "RIGHT_COL_LINE_3 Cited in Marín-Juez et al., 2019, 2016.",
        "RIGHT_COL_LINE_4 Data were analysed using 50 ml tubes and 10 mL.",
        "RIGHT_COL_LINE_5 Using 10× Chromium and 10X reagents.",
        "RIGHT_COL_LINE_6 See Fig. 1A-B and Fig. 2C,D (cryo-injured/cryoinjured).",
    ]
    y = 130
    for txt in right_lines:
        page.insert_text((320, y), txt, fontsize=8)
        y += 16

    # Full-width footer section below columns
    page.insert_text(
        (55, 310),
        "Funding Note: Supported by British Heart Foundation fellowship FS/IBSRF/21/25088 across zebrafish cohorts.",
        fontsize=9,
    )

    doc.save(str(path))
    doc.close()
    return path


def _make_journal_proof_pdf_with_figure_and_annots(path: Path, tmp_dir: Path) -> Path:
    """Create a realistic journal proof PDF with existing margin line numbers, PDF annotations,
    a raster+vector figure (with seeded typos), a funding table with empty Grant IDs, references, and AQs.
    """
    # Create a crisp synthetic figure PNG to embed
    fig_png = tmp_dir / "synth_fig.png"
    im = Image.new("RGB", (600, 420), (245, 248, 252))
    draw = ImageDraw.Draw(im)
    draw.rectangle((20, 20, 280, 380), outline=(40, 80, 140), width=3)
    draw.rectangle((310, 20, 580, 380), outline=(140, 60, 60), width=3)
    im.save(fig_png)

    doc = fitz.open()

    # Page 1: Numbered body text (L100..L112) + PDF annotations
    p1 = doc.new_page(width=612, height=792)
    p1_lines = [
        (100, "Results"),
        (101, "Zebrafish macrophages express ccl39.5 and il6r during regeneration (Fig. 1A,B)."),
        (102, "Mutant fish lack functional Csf1ra receptors in homeostatic hearts."),
        (103, "We observed haem synthesis and anaesthetised larvae with 0.1 mg/ml tricaine."),
        (104, "Samples were washed in 1×DBPS and 50 ml PBS prior to imaging."),
        (105, "Already marked typo: single cell sequencing was performed."),
        (106, "Discussion"),
        (107, "The csf1ra allele is hypomorphic rather than a full null."),
        (108, "References"),
        (109, "Sanz-Morejón, A. (2019). Cardiac macrophages in zebrafish. Dev Cell 50, 1296-1306.e1296."),
        (110, "Harris, C. R. (2020). Array programming .in situ with NumPy. Nature 585, 357-362."),
    ]
    y = 80
    for lno, txt in p1_lines:
        # Existing journal proof margin line number on the left margin
        p1.insert_text((18, y), str(lno), fontsize=8)
        p1.insert_text((72, y), txt, fontsize=9.5)
        if lno == 103:
            # Author mark changing ml -> mL on L103 (should propagate to L104!)
            annot = p1.add_highlight_annot(fitz.Rect(295, y - 10, 360, y + 3))
            annot.set_info(content="Change ml to mL", title="Author")
            annot.update()
        if lno == 105:
            # Author already marked "single cell"
            annot = p1.add_highlight_annot(fitz.Rect(160, y - 10, 260, y + 3))
            annot.set_info(content="Hyphenate single-cell", title="Author")
            annot.update()
        y += 20

    # Page 2: Embedded Figure 1 with vector text overlays containing classic bugs + Caption
    p2 = doc.new_page(width=612, height=792)
    fig_rect = fitz.Rect(60, 60, 550, 400)
    p2.insert_image(fig_rect, filename=str(fig_png))
    # Overlay vector text inside the figure box (just like publisher PDFs!)
    p2.insert_text((85, 110), "A   Tg(mpeg1.1-EGFP)", fontsize=10)
    p2.insert_text((85, 140), "Key: IL16R   Outflow ract   Epicardium1", fontsize=9)
    p2.insert_text((340, 110), "B   ccl39.3   AXL   NK-cells", fontsize=10)

    p2.insert_text((18, 430), "200", fontsize=8)
    p2.insert_text((72, 430), "Fig. 1. Macrophage heterogeneity in zebrafish hearts (n=1 heart homeostatic).", fontsize=9.5)

    # Funding table with an empty "Grant ID" column (drawn with crisp borders for pdfplumber)
    tx0, ty0, col_w, row_h = 72, 480, 200, 24
    for r in range(3):
        for c in range(2):
            rect = fitz.Rect(tx0 + c * col_w, ty0 + r * row_h, tx0 + (c + 1) * col_w, ty0 + (r + 1) * row_h)
            p2.draw_rect(rect, color=(0, 0, 0), width=0.8)
    p2.insert_text((tx0 + 6, ty0 + 16), "Funder", fontsize=9)
    p2.insert_text((tx0 + col_w + 6, ty0 + 16), "Grant ID", fontsize=9)
    p2.insert_text((tx0 + 6, ty0 + row_h + 16), "British Heart Foundation", fontsize=9)
    p2.insert_text((tx0 + 6, ty0 + 2 * row_h + 16), "Wellcome Trust", fontsize=9)

    # Page 3: Author Queries page
    p3 = doc.new_page(width=612, height=792)
    p3.insert_text((18, 80), "300", fontsize=8)
    p3.insert_text((72, 80), "Author Queries", fontsize=11)
    p3.insert_text((18, 105), "301", fontsize=8)
    p3.insert_text((72, 105), "AQ1: Please confirm author affiliations. Author reply: Confirmed.", fontsize=9.5)
    p3.insert_text((18, 130), "302", fontsize=8)
    p3.insert_text((72, 130), "AQ6: Please verify mfap4 gene symbol formatting at line 101.", fontsize=9.5)

    doc.save(str(path))
    doc.close()
    return path


def _make_sample_docx(path: Path, tmp_dir: Path) -> Path:
    """Create a realistic .docx manuscript with an embedded figure and an existing Word comment."""
    img_path = tmp_dir / "docx_plot.png"
    im = Image.new("RGB", (500, 320), (235, 245, 235))
    im.save(img_path)

    doc = Document()
    doc.add_heading("Biomedical Grant Proposal: Macrophage Signalling", level=1)
    doc.add_heading("Specific Aims", level=2)
    doc.add_paragraph("Aim 1: We will test 1×DBPS buffer washes in n = 12 zebrafish per group.")
    doc.add_paragraph("AFOG staining was performed as previously described.")
    doc.add_picture(str(img_path))
    doc.add_paragraph("Fig. 1. Preliminary macrophage counts (n = 12 per group).")
    doc.save(str(path))
    return path


def test_two_column_layout_reading_order_and_pdf_stamping(tmp_path: Path) -> None:
    pdf_path = _make_two_column_pdf(tmp_path / "two_col.pdf")
    out_dir = tmp_path / "bundle_2col"
    bundle = prepare_document(pdf_path, out_dir, mode=DocumentMode.MANUSCRIPT, dpi=180, stamp_pdf=True)

    # Column detection
    assert bundle.detected_columns_per_page[1] == 2
    assert bundle.has_existing_line_numbers is False
    assert bundle.line_numbered_pdf_path is not None
    assert Path(bundle.line_numbered_pdf_path).exists()

    # Verify strict reading order: Title (col 0) -> ALL LEFT_COL -> ALL RIGHT_COL -> Funding Note (col 0)
    texts = [ln.text for ln in bundle.lines]
    left_indices = [i for i, t in enumerate(texts) if "LEFT_COL_LINE_" in t]
    right_indices = [i for i, t in enumerate(texts) if "RIGHT_COL_LINE_" in t]
    footer_idx = next(i for i, t in enumerate(texts) if "Funding Note:" in t)
    title_idx = next(i for i, t in enumerate(texts) if "Cardiac Macrophage Remodelling" in t)

    assert title_idx < min(left_indices)
    assert max(left_indices) < min(right_indices)
    assert max(right_indices) < footer_idx

    # Deterministic findings catch all seeded errors
    det = run_deterministic_findings(bundle)
    issues_blob = " | ".join(f"{f.issue} {f.suggested_fix}" for f in det)
    assert "DBPS" in issues_blob
    assert "10 mM/" in issues_blob
    assert "30°" in issues_blob
    assert "undefined" in issues_blob
    assert "as previously described" in issues_blob
    assert "chronological order" in issues_blob
    assert "NumPy" in issues_blob
    assert "GitHub" in issues_blob


def test_journal_proof_margin_numbers_figures_annotations_and_aqs(tmp_path: Path) -> None:
    pdf_path = _make_journal_proof_pdf_with_figure_and_annots(tmp_path / "proof.pdf", tmp_path)
    out_dir = tmp_path / "bundle_proof"
    bundle = prepare_document(pdf_path, out_dir, mode=DocumentMode.PROOF, dpi=200, stamp_pdf=True)

    # 1. Existing journal proof margin line numbers preserved
    assert bundle.has_existing_line_numbers is True
    line_nos = {ln.line_no for ln in bundle.lines}
    assert 100 in line_nos and 104 in line_nos and 109 in line_nos

    # 2. PDF annotations extracted
    assert len(bundle.author_marks) >= 2
    assert any("ml to mL" in m.comment for m in bundle.author_marks)

    # 3. High-res figure extracted with BOTH PNG tile AND vector text labels
    assert len(bundle.figures) >= 1
    fig1 = bundle.figures[0]
    assert len(fig1.tiles) >= 1
    assert Path(fig1.tiles[0].image_path).exists()
    vec_blob = " ".join(fig1.vector_text_lines)
    assert "Outflow ract" in vec_blob
    assert "IL16R" in vec_blob
    assert "ccl39.3" in vec_blob

    # 4. Funding table empty Grant ID column detected
    assert any("Grant ID" in t.empty_columns for t in bundle.tables)

    # 5. Author Queries: AQ1 replied, AQ6 unanswered
    aq_by_id = {aq.aq_id: aq for aq in bundle.author_queries}
    assert "AQ1" in aq_by_id and aq_by_id["AQ1"].has_reply is True
    assert "AQ6" in aq_by_id and aq_by_id["AQ6"].has_reply is False

    # 6. Deterministic findings include author-mark ml->mL propagation, empty Grant ID, .in, .e1296, AQ6
    det = run_deterministic_findings(bundle)
    blob = " | ".join(f.issue for f in det)
    assert "existing unit mark" in blob
    assert "Grant ID" in blob
    assert ".in" in blob
    assert "1296-1306.e1296" in blob
    assert "AQ6" in blob


def test_orchestrator_grounding_and_native_word_comments_export(tmp_path: Path) -> None:
    docx_path = _make_sample_docx(tmp_path / "proposal.docx", tmp_path)
    out_dir = tmp_path / "bundle_docx"
    bundle = prepare_document(docx_path, out_dir, mode=DocumentMode.GRANT, dpi=180)

    # Mock pluggable VLM returning grounded, off-by-1, and unverified findings
    class _MockVLMRunner:
        def generate(self, prompt: str, image_paths: list[str] | None = None) -> str:
            if "Specific Aims" in prompt or "cross-section" in prompt.lower():
                return json.dumps(
                    {
                        "findings": [
                            {
                                "category": "Likely errors",
                                "severity": "high",
                                "line_start": 4,
                                "line_end": 4,
                                "figure_ref": None,
                                "exact_quote": "n = 12 zebrafish per group",
                                "issue": "Verify power calculation justifying n = 12 per group.",
                                "suggested_fix": "Add explicit statistical power calculation in Approach.",
                            },
                            {
                                "category": "Small text fixes",
                                "severity": "low",
                                "line_start": 2,
                                "line_end": 2,
                                "figure_ref": None,
                                "exact_quote": "nonexistent hallucinated phrase xyz",
                                "issue": "Simulated hallucinated finding to test verifier.",
                                "suggested_fix": "N/A",
                            },
                        ]
                    }
                )
            return json.dumps({"findings": []})

    cfg = ModelConfig(backend="ollama", model_id="qwen3.5:27b")
    report = run_full_audit(
        bundle,
        model_config=cfg,
        verify_citations_online=False,
        custom_runner=_MockVLMRunner(),
    )

    # Grounding verifier should mark exact match verified and hallucinated quote unverified
    by_issue = {f.issue: f for f in report.findings}
    assert any(
        "power calculation" in k and v.verification_status in {VerificationStatus.VERIFIED_EXACT, VerificationStatus.VERIFIED_FUZZY}
        for k, v in by_issue.items()
    )
    assert any(
        "hallucinated" in k and v.verification_status == VerificationStatus.UNVERIFIED
        for k, v in by_issue.items()
    )

    # Export Markdown, CSV, and Native Word Margin Comments (.docx)
    md_path = out_dir / "report.md"
    md = export_markdown(report, md_path)
    assert "# proposal.docx" in md
    assert "| HIGH |" not in md and "| LOW |" not in md
    assert md_path.exists()

    csv_path = export_csv(report, out_dir / "report.csv")
    assert csv_path.exists()

    ann_docx = export_annotated_docx(bundle, report, out_dir / "proposal_annotated.docx")
    assert ann_docx.exists()

    # Inspect the exported .docx XML to confirm genuine, Microsoft-Word-valid OOXML comments
    reopened = Document(str(ann_docx))
    assert len(reopened.paragraphs) >= 1
    with zipfile.ZipFile(str(ann_docx), "r") as zf:
        names = set(zf.namelist())
        assert "word/comments.xml" in names
        ct_xml = zf.read("[Content_Types].xml").decode("utf-8")
        rels_xml = zf.read("word/_rels/document.xml.rels").decode("utf-8")
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        # Ensure python-docx / lxml preserved proper OOXML namespaces (never ElementTree ns0:/ns1:)
        assert "ns0:" not in ct_xml and "ns0:" not in rels_xml and "ns1:" not in doc_xml
        assert "/word/comments.xml" in ct_xml
        assert "comments.xml" in rels_xml
        c_root = ET.fromstring(zf.read("word/comments.xml"))
        comments = c_root.findall(f"{{{W_NS}}}comment")
        assert len(comments) == len(report.findings)
        d_root = ET.fromstring(zf.read("word/document.xml"))
        refs = list(d_root.iter(f"{{{W_NS}}}commentReference"))
        assert len(refs) == len(report.findings)


def test_cli_skill_installer_and_verify_report(tmp_path: Path) -> None:
    runner = CliRunner()

    # 1. Install skill to a custom directory
    skill_parent = tmp_path / "agent_skills"
    res = runner.invoke(cli_app, ["install-skill", "--dir", str(skill_parent)])
    assert res.exit_code == 0, res.output
    assert (skill_parent / "biomed-proof" / "SKILL.md").exists()
    assert (skill_parent / "biomed-proof" / "references" / "biomedical_checklist.md").exists()
    assert (skill_parent / "biomed-proof" / "references" / "grant_checklist.md").exists()

    # 2. List presets
    res_p = runner.invoke(cli_app, ["list-presets"])
    assert res_p.exit_code == 0
    assert "zerogpu:qwen3.5-27b" in res_p.output
    assert "hf:glm-5.3-flash" in res_p.output

    # 3. Prepare + verify-report end-to-end via CLI
    pdf_path = _make_two_column_pdf(tmp_path / "cli_paper.pdf")
    bdir = tmp_path / "cli_bundle"
    res_prep = runner.invoke(cli_app, ["prepare", str(pdf_path), "--out", str(bdir)])
    assert res_prep.exit_code == 0, res_prep.output
    assert (bdir / "bundle.json").exists()
    assert (bdir / "numbered_text.txt").exists()
    assert (bdir / "line_numbered.pdf").exists()

    findings_file = bdir / "agent_findings.json"
    findings_file.write_text(
        json.dumps(
            {
                "findings": [
                    {
                        "category": FindingCategory.LIKELY_ERRORS.value,
                        "severity": "high",
                        "line_start": 6,
                        "exact_quote": "1xDBPS",
                        "issue": "Buffer typo 1xDBPS should be 1xDPBS.",
                        "suggested_fix": "Change to 1xDPBS.",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res_ver = runner.invoke(cli_app, ["verify-report", str(bdir), str(findings_file)])
    assert res_ver.exit_code == 0, res_ver.output
    assert (bdir / "audit_report.md").exists()
    assert (bdir / "audit_report.csv").exists()
    assert (bdir / "cli_paper_annotated.pdf").exists()
    assert (bdir / "cli_paper_annotated.docx").exists()

    # Verify native PDF highlight & comment annotations were written onto cli_paper_annotated.pdf
    ann_doc = fitz.open(str(bdir / "cli_paper_annotated.pdf"))
    pdf_annots = [
        (a.type[1] if a.type else "", (a.info.get("content") or ""))
        for page in ann_doc
        for a in (page.annots() or [])
    ]
    ann_doc.close()
    assert len(pdf_annots) >= 1
    assert any(t == "Highlight" for t, _ in pdf_annots)
    assert any("DBPS" in c for _, c in pdf_annots)


def test_pubmed_crossref_verification_and_space_app_syntax() -> None:
    """Verify CrossRef/PubMed discrepancy logic (year, author, preprint vs journal, pages)
    and confirm space/app.py compiles cleanly.
    """
    import ast
    from biomed_proof.checks.citations_api import _evaluate_match
    from biomed_proof.models import ReferenceEntry

    ref = ReferenceEntry(
        ref_id="R1",
        line_start=2137,
        line_end=2139,
        raw_text="Korsunsky, I. et al. (2020). Fast, sensitive integration of single-cell data with Harmony. Bioinformatics 12, 1296-1306.e1296.",
        first_author="Korsunsky",
        year="2020",
        doi="10.1101/461954",
    )
    mock_cr = {
        "DOI": "10.1101/461954",
        "type": "posted-content",
        "title": ["Fast, sensitive integration of single-cell data with Harmony"],
        "publisher": "bioRxiv",
        "issued": {"date-parts": [[2018, 11, 5]]},
        "page": "1296-1306.e6",
        "author": [{"family": "Korsunsky", "given": "Ilya"}],
    }
    ver = _evaluate_match(ref, cr=mock_cr, pm=None)
    assert ver.status == "discrepancy"
    joined = " | ".join(ver.discrepancies)
    assert "2018" in joined  # Year mismatch
    assert "preprint" in joined.lower()  # bioRxiv vs Bioinformatics
    assert "1296-1306.e6" in joined  # e-locator mismatch

    # Confirm space/app.py is valid Python syntax and exposes per-pass ZeroGPUSpaceRunner + model lists
    space_app = Path(__file__).resolve().parents[1] / "space" / "app.py"
    src_text = space_app.read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    class_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    assign_names = {
        t.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    assert "ZeroGPUSpaceRunner" in class_names
    assert {"ZEROGPU_MODELS", "HF_INFERENCE_MODELS", "LOCAL_MODELS"}.issubset(assign_names)


def test_development_proof_edge_cases_cross_page_legend_margin_aq_and_red_copyedit(tmp_path: Path) -> None:
    """Regression test for real Development journal proof quirks:
    1) Cross-page figure legend ('Fig. 1. See next page for legend.' -> full legend on page N+1)
    2) Margin AQ markers ('AQ6', 'AQ10') stripped from body text and attached to nearest line
    3) Red-colored copyeditor edits tagged with has_copyedit_red + RED_COPYEDIT in numbered_text.txt
    """
    fig_png = tmp_path / "dev_fig1.png"
    Image.new("RGB", (500, 360), (240, 245, 250)).save(fig_png)

    pdf_path = tmp_path / "dev_edge_cases.pdf"
    doc = fitz.open()

    # Page 1: Body text with outer-margin AQ6 marker and red-colored copyedit text
    p1 = doc.new_page(width=612, height=792)
    p1.insert_text((18, 90), "180", fontsize=8)
    p1.insert_text((72, 90), "Results", fontsize=11)

    p1.insert_text((18, 115), "181", fontsize=8)
    p1.insert_text((36, 115), "AQ6", fontsize=8, color=(0, 0, 0))
    p1.insert_text((72, 115), "Macrophages expressed marco, ", fontsize=9.5, color=(0, 0, 0))
    p1.insert_text((215, 115), "mfap4,", fontsize=9.5, color=(0.85, 0.05, 0.05))
    p1.insert_text((255, 115), " csf1ra and mrc1b (Fig. 1C).", fontsize=9.5, color=(0, 0, 0))

    p1.insert_text((18, 140), "182", fontsize=8)
    p1.insert_text((72, 140), "Further details are shown in Fig. 1A,B.", fontsize=9.5, color=(0, 0, 0))

    # Page 2: Figure 1 with stub caption "Fig. 1. See next page for legend."
    p2 = doc.new_page(width=612, height=792)
    p2.insert_image(fitz.Rect(60, 60, 540, 380), filename=str(fig_png))
    p2.insert_text((90, 120), "Key: IL16R   Outflow ract", fontsize=10)
    p2.insert_text((18, 410), "250", fontsize=8)
    p2.insert_text((72, 410), "Fig. 1. See next page for legend.", fontsize=9.5)

    # Page 3: Full Fig. 1 legend (cross-page!)
    p3 = doc.new_page(width=612, height=792)
    p3.insert_text((18, 80), "373", fontsize=8)
    p3.insert_text(
        (72, 80),
        "Fig. 1. mpeg1.1+ immune cell populations in homeostatic and regenerating zebrafish hearts.",
        fontsize=9.5,
    )
    p3.insert_text((18, 96), "374", fontsize=8)
    p3.insert_text(
        (72, 96),
        "(A) Experimental design showing Tg(mpeg1:EGFP)gl22 reporters used for FACS and scRNA-seq.",
        fontsize=9.5,
    )

    doc.save(str(pdf_path))
    doc.close()

    out_dir = tmp_path / "dev_bundle"
    bundle = prepare_document(pdf_path, out_dir, mode=DocumentMode.PROOF, dpi=180)

    # 1) Margin AQ6 stripped from standalone body lines and attached to L181
    assert all(ln.text.strip() != "AQ6" for ln in bundle.lines)
    l181 = next(ln for ln in bundle.lines if ln.line_no == 181)
    assert "AQ6" in l181.inline_aq_markers

    # 2) Red copyeditor text detected on L181 and surfaced in numbered_text.txt
    assert l181.has_copyedit_red is True
    assert any("mfap4" in sp for sp in l181.copyedit_red_spans)
    numbered_txt = (out_dir / "numbered_text.txt").read_text(encoding="utf-8")
    assert "AQ6" in numbered_txt and "RED_COPYEDIT" in numbered_txt

    # 3) Cross-page legend resolution replaced "See next page for legend." with the full page-3 legend!
    assert len(bundle.figures) == 1
    fig1 = bundle.figures[0]
    assert "mpeg1.1+ immune cell populations" in fig1.caption_text
    assert "Tg(mpeg1:EGFP)gl22" in fig1.caption_text
    assert fig1.caption_line_start == 373
    assert fig1.caption_line_end == 374


