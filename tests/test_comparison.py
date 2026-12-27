# Unit and UI tests for multi-paper comparison table, field inspection/editing, and CSV/Excel exports.

from __future__ import annotations

import csv
import io
from pathlib import Path

import openpyxl
import pytest
from streamlit.testing.v1 import AppTest

from src.core.db import Database
from src.core.models import Evidence, Extraction, Field, Paper
from src.services.comparison import (
    build_comparison_dataframe,
    escape_spreadsheet_cell,
    export_comparison_csv,
    export_comparison_excel,
    get_field_detail,
    load_extractions_map,
    update_field_value,
)
from src.services.library import LibraryService, SECTION_BOTH, SECTION_ONLINE, SECTION_UPLOAD

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def _seed_five_papers(db: Database) -> list[Paper]:
    service = LibraryService(db)
    papers: list[Paper] = []
    for i in range(1, 6):
        origin = "upload" if i <= 2 else "online"
        p = Paper(
            id=f"p-{i}",
            title=f"=SUM(1,2) Paper {i}" if i == 1 else f"Paper {i}",
            year=2020 + i,
            origin=origin,  # type: ignore[arg-type]
            sources=[origin],
            text_status="full_text" if i != 5 else "abstract_only",
        )
        service.add_paper(p)
        service.select_paper(p.id, section=origin)
        papers.append(p)

        ext = Extraction(
            paper_id=p.id,
            objective=Field(
                value=f"Objective {i}",
                evidence=[
                    Evidence(
                        id=f"ev-{i}-obj",
                        paper_id=p.id,
                        page=1 if i != 5 else None,
                        quote=f"Verified quote {i}",
                        verified=True,
                        source_label="abstract" if i == 5 else "page 1",
                    )
                ],
                unverified=False,
            ),
            method=Field(
                value="+InjectedMethod" if i == 2 else f"Method {i}",
                evidence=[],
                unverified=(i == 3),
            ),
            dataset=Field(value=f"Dataset {i}", unverified=False),
            metrics=Field(value="F1" if i != 4 else "-bad_metric", unverified=False),
            results=Field(value=f"Results {i}", unverified=False),
            limitations=Field(value="@mention_limit" if i == 5 else f"Limit {i}", unverified=False),
            future_work=Field(value=f"Future {i}", unverified=False),
        )
        db.save_extraction(ext)
    return papers


def test_five_papers_comparison_columns_edits_and_formula_escaping(tmp_path: Path) -> None:
    db = Database(tmp_path / "compare.db")
    papers = _seed_five_papers(db)
    ext_map = load_extractions_map(db, papers)

    # Full 11-column table.
    df = build_comparison_dataframe(papers, ext_map)
    assert len(df) == 5
    assert list(df.columns) == [
        "Title",
        "Year",
        "Origin",
        "Objective",
        "Method",
        "Dataset",
        "Metrics",
        "Results",
        "Limitations",
        "Future work",
        "Text status",
    ]
    assert list(df["Origin"]) == ["upload", "upload", "online", "online", "online"]
    assert "[unverified]" in df.loc[2, "Method"]

    # Choose subset of columns.
    df_subset = build_comparison_dataframe(papers, ext_map, columns=["title", "origin", "method"])
    assert list(df_subset.columns) == ["Title", "Origin", "Method"]

    # Inspect field details.
    detail = get_field_detail(papers[0], ext_map["p-1"], "objective")
    assert detail.value == "Objective 1"
    assert detail.evidence[0].verified is True
    assert detail.evidence[0].page == 1

    # Edit field value -> marked edited, original_value preserved.
    updated = update_field_value(db, "p-1", "objective", "Refined Objective 1")
    assert updated.objective.value == "Refined Objective 1"
    assert updated.objective.edited is True
    assert updated.objective.original_value == "Objective 1"

    ext_map_after = load_extractions_map(db, papers)
    df_after = build_comparison_dataframe(papers, ext_map_after)
    assert "Refined Objective 1 [edited]" == df_after.loc[0, "Objective"]

    # Formula-injection escaping check.
    assert escape_spreadsheet_cell("=SUM(1,2)") == "'=SUM(1,2)"
    assert escape_spreadsheet_cell("+123") == "'+123"
    assert escape_spreadsheet_cell("-cmd") == "'-cmd"
    assert escape_spreadsheet_cell("@SUM") == "'@SUM"
    assert escape_spreadsheet_cell("Normal text") == "Normal text"

    # CSV export matches screen rows/columns and escapes dangerous prefixes.
    csv_text = export_comparison_csv(df_after)
    csv_rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(csv_rows) == 5
    assert csv_rows[0]["Title"].startswith("'=SUM(1,2)")
    assert csv_rows[1]["Method"].startswith("'+InjectedMethod")
    assert csv_rows[3]["Metrics"].startswith("'-bad_metric")
    assert csv_rows[4]["Limitations"].startswith("'@mention_limit")
    assert csv_rows[0]["Objective"] == "Refined Objective 1 [edited]"

    # Excel export has Comparison + Evidence sheets and escaped cells.
    xlsx_bytes = export_comparison_excel(df_after, papers, ext_map_after)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert wb.sheetnames == ["Comparison", "Evidence"]

    comp_ws = wb["Comparison"]
    assert comp_ws.max_row == 6  # header + 5 papers
    assert comp_ws["A2"].value.startswith("'=SUM(1,2)")

    ev_ws = wb["Evidence"]
    assert ev_ws.max_row >= 6
    headers = [cell.value for cell in ev_ws[1]]
    assert "Origin" in headers
    assert "Quote" in headers
    assert "Verified" in headers


def test_compare_ui_renders_five_papers_and_saves_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "ui_compare.db"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    db = Database(db_path)
    _seed_five_papers(db)

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.sidebar.radio[0].set_value("Compare").run()
    assert not at.exception

    # Switch to Both to compare all 5 papers (2 upload + 3 online).
    switch = [r for r in at.radio if r.key == "compare_section_switch"][0]
    switch.set_value("Both").run()
    assert not at.exception
    assert len(at.dataframe) == 1
    assert len(at.dataframe[0].value) == 5

    # Edit the inspected field and save.
    save_btn = [b for b in at.button if b.label == "Save edit"][0]
    text_areas = at.text_area
    text_areas[0].set_value("Updated from UI")
    save_btn.click().run()
    assert not at.exception

    reloaded = db.get_extraction("p-1")
    assert reloaded is not None
    assert reloaded.objective.value == "Updated from UI"
    assert reloaded.objective.edited is True
    assert reloaded.objective.original_value == "Objective 1"
