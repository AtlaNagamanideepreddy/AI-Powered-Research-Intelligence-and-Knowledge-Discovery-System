# Pydantic data models for papers, pages, chunks, evidence, extractions, answers, and directions.

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field as PydanticField, field_validator

TextStatus = Literal["metadata_only", "full_text", "abstract_only", "scanned"]
PaperOrigin = Literal["upload", "online"]
MISSING_FIELD_VALUE = "Not reported"

PAPER_SECTIONS: tuple[str, ...] = (
    "Abstract",
    "Introduction",
    "Related work",
    "Method",
    "Dataset",
    "Results",
    "Discussion",
    "Limitations",
    "Future work",
    "Conclusion",
    "Other",
)


class Paper(BaseModel):
    """Metadata and local file state for a research paper."""

    id: str
    title: str
    authors: list[str] = PydanticField(default_factory=list)
    year: Optional[int] = None
    abstract: Optional[str] = None
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    topics: list[str] = PydanticField(default_factory=list)
    sources: list[str] = PydanticField(default_factory=list)
    origin: PaperOrigin = "online"
    pdf_url: Optional[str] = None
    pdf_path: Optional[str] = None
    pdf_sha256: Optional[str] = None
    text_status: TextStatus = "metadata_only"


class Page(BaseModel):
    """Extracted text for a single 1-indexed PDF page."""

    paper_id: str
    page: int = PydanticField(..., ge=1)
    text: str


class Chunk(BaseModel):
    """A retrievable text chunk from a paper page or abstract (page=None)."""

    id: str
    paper_id: str
    page: Optional[int] = PydanticField(default=None, ge=1)
    section: str = "Other"
    text: str


class Evidence(BaseModel):
    """A verbatim quote supporting an extracted claim or graph edge."""

    id: str
    paper_id: str
    page: Optional[int] = PydanticField(default=None, ge=1)
    quote: str
    verified: bool = False
    source_label: Optional[str] = None


class Field(BaseModel):
    """A single structured extraction field with supporting evidence and edit flag."""

    value: str = MISSING_FIELD_VALUE
    evidence: list[Evidence] = PydanticField(default_factory=list)
    edited: bool = False
    unverified: bool = False
    original_value: Optional[str] = None

    @field_validator("value", mode="before")
    @classmethod
    def _default_missing_value(cls, value: Optional[str]) -> str:
        if value is None:
            return MISSING_FIELD_VALUE
        text = str(value).strip()
        return text if text else MISSING_FIELD_VALUE


class Extraction(BaseModel):
    """Structured facts extracted from a single paper."""

    paper_id: str
    objective: Field = PydanticField(default_factory=Field)
    method: Field = PydanticField(default_factory=Field)
    dataset: Field = PydanticField(default_factory=Field)
    metrics: Field = PydanticField(default_factory=Field)
    results: Field = PydanticField(default_factory=Field)
    limitations: Field = PydanticField(default_factory=Field)
    future_work: Field = PydanticField(default_factory=Field)
    method_names: list[str] = PydanticField(default_factory=list)
    dataset_names: list[str] = PydanticField(default_factory=list)


class AnswerSentence(BaseModel):
    """One sentence of a grounded answer paired with supporting chunk IDs."""

    text: str
    chunk_ids: list[str] = PydanticField(default_factory=list)


class Answer(BaseModel):
    """A grounded question-answering response strictly tied to paper chunks."""

    question: str
    found: bool
    sentences: list[AnswerSentence] = PydanticField(default_factory=list)


class Direction(BaseModel):
    """A suggested research direction linked to verified limitation/future-work evidence."""

    title: str
    explanation: str
    first_experiment: str
    evidence_ids: list[str] = PydanticField(default_factory=list)
