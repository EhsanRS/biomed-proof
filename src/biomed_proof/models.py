"""Core Pydantic data models for biomed-proof."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class DocumentMode(str, Enum):
    MANUSCRIPT = "manuscript"
    PROOF = "proof"
    GRANT = "grant"


class FindingCategory(str, Enum):
    LIKELY_ERRORS = "Likely errors"
    INACCURATE = "Inaccurate"
    FIGURES = "Figures"
    SMALL_TEXT_FIXES = "Small text fixes"
    CONSISTENCY = "Consistency"
    REFERENCES = "References"
    AUTHOR_QUERIES = "Author queries"


class Severity(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class VerificationStatus(str, Enum):
    VERIFIED_EXACT = "verified_exact"
    VERIFIED_FUZZY = "verified_fuzzy"
    VERIFIED_FIGURE = "verified_figure"
    VERIFIED_API = "verified_api"
    UNVERIFIED = "unverified"
    DETERMINISTIC = "deterministic"


class TextLine(BaseModel):
    """A single reading-order line in the normalized document."""

    line_id: str = Field(..., description="Canonical line label, e.g. L454 or L0012")
    line_no: int = Field(..., description="Integer line number (proof margin number if present, else sequential)")
    proof_line_no: int | None = Field(default=None, description="Original journal proof margin line number if detected")
    page: int = Field(..., description="1-based page number")
    column: int = Field(default=0, description="0=full-width, 1=left column, 2=right column")
    zone_index: int = Field(default=0, description="Vertical layout zone index on the page")
    bbox: tuple[float, float, float, float] = Field(default=(0.0, 0.0, 0.0, 0.0))
    text: str
    section: str = Field(default="Body")
    docx_para_idx: int | None = Field(default=None, description="Mapped paragraph index in original .docx if applicable")
    inline_aq_markers: list[str] = Field(default_factory=list, description="Margin Author Query markers attached to this line (e.g. AQ6)")
    has_copyedit_red: bool = Field(default=False, description="True if line contains red-highlighted journal copyeditor text")
    copyedit_red_spans: list[str] = Field(default_factory=list, description="Verbatim red-colored copyeditor spans on this line")


class ExtractedTable(BaseModel):
    """A table extracted from a PDF or DOCX."""

    table_id: str
    page: int
    caption: str | None = None
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    empty_columns: list[str] = Field(default_factory=list)
    line_ref: str | None = None


class AuthorMark(BaseModel):
    """An existing PDF annotation, Word comment, or Track Changes edit made by the author."""

    mark_id: str
    source: Literal["pdf_annot", "docx_comment", "docx_insert", "docx_delete"]
    mark_type: str
    page: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    covered_text: str = ""
    comment: str = ""
    author: str = ""


class AuthorQuery(BaseModel):
    """A journal proof Author Query (e.g., AQ1, AQ2) and its reply status."""

    aq_id: str
    page: int
    line_ref: str | None = None
    query_text: str
    author_reply: str = ""
    has_reply: bool = False


class FigureTile(BaseModel):
    """A high-resolution cropped image tile of a figure or figure panel."""

    tile_id: str
    figure_id: str
    page: int
    tile_index: int
    region_label: str = Field(default="full", description="e.g. top, bottom, q1..q4, full, embedded")
    bbox: tuple[float, float, float, float] = Field(default=(0.0, 0.0, 0.0, 0.0))
    image_path: str
    width: int
    height: int


class ExtractedFigure(BaseModel):
    """A figure detected in the document with zoomed tiles, vector text, and linked context."""

    figure_id: str
    label: str = Field(..., description="e.g. Fig. 1, Fig. S2, Figure 3")
    page: int
    bbox: tuple[float, float, float, float] = Field(default=(0.0, 0.0, 0.0, 0.0))
    caption_text: str = ""
    caption_line_start: int | None = None
    caption_line_end: int | None = None
    vector_text_tokens: list[str] = Field(default_factory=list)
    vector_text_lines: list[str] = Field(default_factory=list)
    tiles: list[FigureTile] = Field(default_factory=list)
    citing_line_nos: list[int] = Field(default_factory=list)


class ReferenceEntry(BaseModel):
    """A parsed entry from the document's References / Bibliography section."""

    ref_id: str
    line_start: int
    line_end: int
    raw_text: str
    first_author: str = ""
    year: str = ""
    title_guess: str = ""
    doi: str | None = None


class CitationVerification(BaseModel):
    """Metadata verification result from CrossRef and/or PubMed."""

    ref_id: str
    raw_text: str
    status: Literal["matched", "discrepancy", "not_found", "skipped"]
    source: Literal["crossref", "pubmed", "both", "none"] = "none"
    matched_doi: str | None = None
    matched_pmid: str | None = None
    matched_title: str = ""
    matched_authors: list[str] = Field(default_factory=list)
    matched_year: str = ""
    matched_journal: str = ""
    matched_pages: str = ""
    matched_abstract: str = ""
    discrepancies: list[str] = Field(default_factory=list)
    confidence: float = 0.0


class DocxParagraphRecord(BaseModel):
    """Paragraph metadata preserved from an input .docx file."""

    para_idx: int
    style: str = ""
    text: str = ""
    is_table_cell: bool = False


class DocumentBundle(BaseModel):
    """Canonical normalized output of the preprocessing pipeline."""

    source_path: str
    source_format: Literal["pdf", "docx"]
    rendered_pdf_path: str | None = None
    line_numbered_pdf_path: str | None = None
    mode: DocumentMode = DocumentMode.MANUSCRIPT
    page_count: int = 0
    has_existing_line_numbers: bool = False
    detected_columns_per_page: dict[int, int] = Field(default_factory=dict)
    detected_organism: str = "unknown"
    spelling_preference: Literal["UK", "US", "mixed", "unknown"] = "unknown"
    lines: list[TextLine] = Field(default_factory=list)
    tables: list[ExtractedTable] = Field(default_factory=list)
    figures: list[ExtractedFigure] = Field(default_factory=list)
    author_marks: list[AuthorMark] = Field(default_factory=list)
    author_queries: list[AuthorQuery] = Field(default_factory=list)
    references: list[ReferenceEntry] = Field(default_factory=list)
    docx_paragraphs: list[DocxParagraphRecord] = Field(default_factory=list)
    preflight_index: dict[str, Any] = Field(default_factory=dict)


class Finding(BaseModel):
    """A single proofreading or consistency finding."""

    id: str = ""
    category: FindingCategory
    severity: Severity = Severity.MEDIUM
    line_start: int | None = None
    line_end: int | None = None
    page: int | None = None
    figure_ref: str | None = None
    exact_quote: str = ""
    issue: str
    suggested_fix: str = ""
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED
    source_pass: str = "llm"
    evidence: str = ""
    docx_para_idx: int | None = None


class AuditReport(BaseModel):
    """Final verified audit output."""

    source_file: str
    mode: DocumentMode = DocumentMode.MANUSCRIPT
    model_used: str = ""
    backend_used: str = ""
    online_ref_check_enabled: bool = False
    has_existing_line_numbers: bool = False
    summary: str = ""
    findings: list[Finding] = Field(default_factory=list)
    citation_verifications: list[CitationVerification] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)


class ModelConfig(BaseModel):
    """Pluggable model configuration — any backend and model ID can be substituted."""

    backend: Literal[
        "hf-inference",
        "zerogpu",
        "ollama",
        "vllm",
        "openai-compat",
        "none",
    ] = "hf-inference"
    model_id: str = "thinkingmachines/Inkling-2-Small"
    vision_model_id: str | None = Field(
        default=None,
        description="Optional separate multimodal model ID when primary model_id is text-only (e.g. zai-org/GLM-5.3).",
    )
    base_url: str | None = None
    api_key: str | None = None
    provider: str | None = Field(
        default=None,
        description="Optional Hugging Face Inference Provider routing suffix (e.g., 'nebius', 'fireworks-ai', 'deepinfra', 'together', 'fastest').",
    )
    bill_to: str | None = Field(
        default=None,
        description="Optional Hugging Face Organization name for X-HF-Bill-To org billing (falls back to HF_BILL_TO env var).",
    )
    temperature: float = 0.1
    max_tokens: int = 16384
    supports_vision: bool = True
    timeout_seconds: float = 180.0
