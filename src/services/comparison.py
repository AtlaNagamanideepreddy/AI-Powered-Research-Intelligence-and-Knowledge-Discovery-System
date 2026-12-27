# Comparison table service: builds multi-paper tables, inspects/edits fields, and exports CSV/Excel safely.

from __future__ import annotations

import io
from typing import Any, Mapping, Optional, Sequence

import pandas as pd
from pydantic import BaseModel, Field as PydanticField

from src.core.db import Database
from src.core.models import (
    Evidence,
    Extraction,
    Field,
    MISSING_FIELD_VALUE,
    Paper,
)

EXTRACTION_FIELD_KEYS = (
    "objective",
    "method",
    "dataset",
    "metrics",
    "results",
    "limitations",
    "future_work",
)

COMPARISON_COLUMNS: tuple[str, ...] = (
    "title",
    "year",
    "origin",
    "objective",
    "method",
    "dataset",
    "metrics",
    "results",
    "limitations",
    "future_work",
    "text_status",
)

COLUMN_LABELS: dict[str, str] = {
    "title": "Title",
    "year": "Year",
    "origin": "Origin",
    "objective": "Objective",
    "method": "Method",
    "dataset": "Dataset",
    "metrics": "Metrics",
    "results": "Results",
    "limitations": "Limitations",
    "future_work": "Future work",
    "text_status": "Text status",
}

_FORMULA_PREFIXES = ("=", "+", "-", "@")


class FieldDetail(BaseModel):
    """Detailed view of a single paper's extraction field and its supporting evidence."""

    paper_id: str
    paper_title: str
    field_name: str
    value: str = MISSING_FIELD_VALUE
    original_value: Optional[str] = None
    edited: bool = False
    unverified: bool = False
    evidence: list[Evidence] = PydanticField(default_factory=list)


def escape_spreadsheet_cell(value: Any) -> Any:
    """Escape strings starting with =, +, -, or @ to prevent CSV/Excel formula injection."""
    if not isinstance(value, str):
        return value
    stripped = value.lstrip()
    if stripped and stripped[0] in _FORMULA_PREFIXES:
        return "'" + value
    return value


def format_field_cell(field_obj: Optional[Field], *, mark_unverified: bool = True) -> str:
    """Format a Field value for display in the comparison table."""
    if field_obj is None:
        return MISSING_FIELD_VALUE
    val = (field_obj.value or "").strip() or MISSING_FIELD_VALUE
    tags: list[str] = []
    if mark_unverified and field_obj.unverified:
        tags.append("unverified")
    if field_obj.edited:
        tags.append("edited")
    if tags:
        return f"{val} [{' | '.join(tags)}]"
    return val


def load_extractions_map(
    db: Database,
    papers: Sequence[Paper],
) -> dict[str, Optional[Extraction]]:
    """Load saved Extraction objects for each paper ID."""
    return {paper.id: db.get_extraction(paper.id) for paper in papers}


def build_comparison_dataframe(
    papers: Sequence[Paper],
    extractions_by_id: Mapping[str, Optional[Extraction]],
    *,
    columns: Optional[Sequence[str]] = None,
    mark_unverified: bool = True,
) -> pd.DataFrame:
    """Build a DataFrame with one row per paper and the requested comparison columns."""
    chosen_cols = [c for c in (columns or COMPARISON_COLUMNS) if c in COMPARISON_COLUMNS]
    if not chosen_cols:
        chosen_cols = list(COMPARISON_COLUMNS)

    rows: list[dict[str, Any]] = []
    for paper in papers:
        ext = extractions_by_id.get(paper.id)
        full_row: dict[str, Any] = {
            "title": paper.title,
            "year": paper.year if paper.year is not None else MISSING_FIELD_VALUE,
            "origin": paper.origin,
            "text_status": paper.text_status,
        }
        for field_key in EXTRACTION_FIELD_KEYS:
            field_obj = getattr(ext, field_key) if ext is not None else None
            full_row[field_key] = format_field_cell(
                field_obj, mark_unverified=mark_unverified
            )
        rows.append({COLUMN_LABELS[col]: full_row[col] for col in chosen_cols})

    return pd.DataFrame(rows, columns=[COLUMN_LABELS[col] for col in chosen_cols])


def get_field_detail(
    paper: Paper,
    extraction: Optional[Extraction],
    field_name: str,
) -> FieldDetail:
    """Return value, original_value, edited/unverified flags, and evidence for one field."""
    if field_name not in EXTRACTION_FIELD_KEYS:
        raise ValueError(f"Unknown extraction field: '{field_name}'.")
    if extraction is None:
        return FieldDetail(
            paper_id=paper.id,
            paper_title=paper.title,
            field_name=field_name,
        )
    field_obj: Field = getattr(extraction, field_name)
    return FieldDetail(
        paper_id=paper.id,
        paper_title=paper.title,
        field_name=field_name,
        value=field_obj.value,
        original_value=field_obj.original_value,
        edited=field_obj.edited,
        unverified=field_obj.unverified,
        evidence=list(field_obj.evidence),
    )


def update_field_value(
    db: Database,
    paper_id: str,
    field_name: str,
    new_value: str,
) -> Extraction:
    """Edit an extraction field value, preserving original_value and marking edited=True."""
    if field_name not in EXTRACTION_FIELD_KEYS:
        raise ValueError(f"Unknown extraction field: '{field_name}'.")

    extraction = db.get_extraction(paper_id)
    if extraction is None:
        extraction = Extraction(paper_id=paper_id)

    current_field: Field = getattr(extraction, field_name)
    cleaned_new = (new_value or "").strip() or MISSING_FIELD_VALUE
    original = (
        current_field.original_value
        if current_field.original_value is not None
        else current_field.value
    )
    updated_field = current_field.model_copy(
        update={
            "value": cleaned_new,
            "edited": True,
            "original_value": original,
        }
    )
    updated_extraction = extraction.model_copy(update={field_name: updated_field})
    db.save_extraction(updated_extraction)
    return updated_extraction


def _escape_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    escaped = df.copy()
    for col in escaped.columns:
        escaped[col] = escaped[col].map(escape_spreadsheet_cell)
    return escaped


def export_comparison_csv(df: pd.DataFrame) -> str:
    """Export the visible comparison DataFrame to CSV with formula-injection escaping."""
    escaped = _escape_dataframe(df)
    return escaped.to_csv(index=False)


def build_evidence_dataframe(
    papers: Sequence[Paper],
    extractions_by_id: Mapping[str, Optional[Extraction]],
) -> pd.DataFrame:
    """Build the Evidence sheet DataFrame for Excel export."""
    columns = [
        "Paper ID",
        "Paper Title",
        "Origin",
        "Field",
        "Field Value",
        "Original Value",
        "Edited",
        "Field Unverified",
        "Quote",
        "Page",
        "Source Label",
        "Verified",
    ]
    rows: list[dict[str, Any]] = []
    for paper in papers:
        ext = extractions_by_id.get(paper.id)
        if ext is None:
            continue
        for field_key in EXTRACTION_FIELD_KEYS:
            field_obj: Field = getattr(ext, field_key)
            if not field_obj.evidence:
                if field_obj.value != MISSING_FIELD_VALUE or field_obj.edited:
                    rows.append(
                        {
                            "Paper ID": paper.id,
                            "Paper Title": paper.title,
                            "Origin": paper.origin,
                            "Field": COLUMN_LABELS[field_key],
                            "Field Value": field_obj.value,
                            "Original Value": field_obj.original_value or "",
                            "Edited": field_obj.edited,
                            "Field Unverified": field_obj.unverified,
                            "Quote": "",
                            "Page": "",
                            "Source Label": "",
                            "Verified": False,
                        }
                    )
                continue
            for ev in field_obj.evidence:
                page_display: Any = (
                    ev.page
                    if ev.page is not None
                    else (ev.source_label if ev.source_label == "abstract" else "")
                )
                rows.append(
                    {
                        "Paper ID": paper.id,
                        "Paper Title": paper.title,
                        "Origin": paper.origin,
                        "Field": COLUMN_LABELS[field_key],
                        "Field Value": field_obj.value,
                        "Original Value": field_obj.original_value or "",
                        "Edited": field_obj.edited,
                        "Field Unverified": field_obj.unverified,
                        "Quote": ev.quote,
                        "Page": page_display,
                        "Source Label": ev.source_label or "",
                        "Verified": ev.verified,
                    }
                )
    return pd.DataFrame(rows, columns=columns)


def export_comparison_excel(
    df: pd.DataFrame,
    papers: Sequence[Paper],
    extractions_by_id: Mapping[str, Optional[Extraction]],
) -> bytes:
    """Export Comparison and Evidence sheets to an .xlsx workbook with formula escaping."""
    escaped_comp = _escape_dataframe(df)
    escaped_ev = _escape_dataframe(build_evidence_dataframe(papers, extractions_by_id))

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        escaped_comp.to_excel(writer, sheet_name="Comparison", index=False)
        escaped_ev.to_excel(writer, sheet_name="Evidence", index=False)
    buffer.seek(0)
    return buffer.getvalue()
