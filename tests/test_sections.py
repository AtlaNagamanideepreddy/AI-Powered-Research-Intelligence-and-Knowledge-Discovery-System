# Tests for separated upload/online sections, origin tracking, Both mode, duplicate title warnings, and exports.

from __future__ import annotations

import csv
import io
from pathlib import Path

import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

from src.core.db import Database
from src.core.models import Paper
from src.services.library import (
    LibraryService,
    SECTION_BOTH,
    SECTION_ONLINE,
    SECTION_UPLOAD,
    SelectionLimitError,
)
from src.ui.section_switch import clear_stale_analysis_state

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), text, fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_origin_preserved_and_sections_isolated(tmp_path: Path) -> None:
    db = Database(tmp_path / "sections.db")
    service = LibraryService(db)
    pdfs_dir = tmp_path / "pdfs"

    up_res = service.ingest_uploaded_pdf(
        "local_paper.pdf",
        _make_pdf_bytes("Uploaded PDF text."),
        title="Local Uploaded Study",
        pdfs_dir=pdfs_dir,
    )
    assert up_res.paper.origin == "upload"

    online_paper = Paper(
        id="online-1",
        title="Online Study",
        authors=["Author One"],
        year=2024,
        abstract="Online abstract.",
        sources=["openalex"],
        origin="online",
    )
    service.add_paper(online_paper)

    # Attaching a PDF to an online paper keeps origin='online'.
    attached = service.attach_pdf_to_paper(
        "online-1",
        _make_pdf_bytes("Attached PDF for online paper."),
        pdfs_dir=pdfs_dir,
    )
    assert attached.paper.origin == "online"
    assert attached.paper.text_status == "full_text"

    # Separate selections for each section.
    service.select_paper(up_res.paper.id, section=SECTION_UPLOAD)
    service.select_paper("online-1", section=SECTION_ONLINE)

    upload_only = service.get_selected_papers(SECTION_UPLOAD)
    online_only = service.get_selected_papers(SECTION_ONLINE)
    both = service.get_selected_papers(SECTION_BOTH)

    assert [p.id for p in upload_only] == [up_res.paper.id]
    assert [p.id for p in online_only] == ["online-1"]
    assert {p.id for p in both} == {up_res.paper.id, "online-1"}

    # Cross-section selection is rejected.
    with pytest.raises(ValueError, match="origin"):
        service.select_paper("online-1", section=SECTION_UPLOAD)
    with pytest.raises(ValueError, match="origin"):
        service.select_paper(up_res.paper.id, section=SECTION_ONLINE)


def test_both_combined_limit_duplicate_titles_and_csv_export(tmp_path: Path) -> None:
    db = Database(tmp_path / "both.db")
    service = LibraryService(db)
    pdfs_dir = tmp_path / "pdfs"

    # Add 12 uploaded papers and 10 online papers.
    upload_ids: list[str] = []
    for i in range(12):
        res = service.ingest_uploaded_pdf(
            f"up_{i}.pdf",
            _make_pdf_bytes(f"Uploaded content {i}"),
            title="Shared Paper Title" if i == 0 else f"Upload Paper {i}",
            pdfs_dir=pdfs_dir,
        )
        upload_ids.append(res.paper.id)
        service.select_paper(res.paper.id, section=SECTION_UPLOAD)

    online_ids: list[str] = []
    for i in range(10):
        pid = f"online-{i}"
        service.add_paper(
            Paper(
                id=pid,
                title="Shared Paper Title!" if i == 0 else f"Online Paper {i}",
                year=2024,
                sources=["arxiv"],
                origin="online",
            )
        )
        online_ids.append(pid)
        service.select_paper(pid, section=SECTION_ONLINE)

    # Individual sections are within 20, but combined is 22 -> get_analysis_papers('both') enforces 20.
    assert len(service.get_analysis_papers(SECTION_UPLOAD)) == 12
    assert len(service.get_analysis_papers(SECTION_ONLINE)) == 10
    with pytest.raises(SelectionLimitError):
        service.get_analysis_papers(SECTION_BOTH)

    # Duplicate title detection between upload and online.
    dups = service.find_title_duplicates()
    assert len(dups) == 1
    assert dups[0].upload_paper.origin == "upload"
    assert dups[0].online_paper.origin == "online"

    # Keep the online copy and drop the uploaded duplicate.
    service.keep_one_duplicate(dups[0].online_paper.id, dups[0].upload_paper.id)
    assert service.find_title_duplicates() == []
    assert service.get_paper(dups[0].upload_paper.id) is None

    # Unselect 1 more to bring combined to 20.
    service.unselect_paper("online-9", section=SECTION_ONLINE)
    combined = service.get_analysis_papers(SECTION_BOTH)
    assert len(combined) == 20
    assert any(p.origin == "upload" for p in combined)
    assert any(p.origin == "online" for p in combined)

    # Export CSV includes origin column.
    csv_text = service.export_papers_csv(combined)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 20
    assert "origin" in rows[0]
    assert {r["origin"] for r in rows} == {"upload", "online"}


def test_streamlit_section_switch_both_mode_and_clears_stale_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "ui_sections.db"
    pdfs_dir = tmp_path / "pdfs"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("PDFS_DIR", str(pdfs_dir))

    service = LibraryService(Database(db_path))
    up_res = service.ingest_uploaded_pdf(
        "rag.pdf",
        _make_pdf_bytes("Uploaded RAG paper."),
        title="Retrieval-Augmented Generation",
        pdfs_dir=pdfs_dir,
    )
    service.select_paper(up_res.paper.id, section=SECTION_UPLOAD)

    online_paper = Paper(
        id="online-rag",
        title="Retrieval Augmented Generation",
        year=2020,
        sources=["openalex"],
        origin="online",
    )
    service.add_paper(online_paper)
    service.select_paper("online-rag", section=SECTION_ONLINE)

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Sidebar has "My uploads", "Find online", "Library" (and later analysis pages).
    sidebar_options = tuple(at.sidebar.radio[0].options)
    assert {"My uploads", "Find online", "Library"}.issubset(set(sidebar_options))

    # Seed stale answer & directions, then navigate to Library and switch to Both.
    at.session_state["last_answer"] = "Old cached answer"
    at.session_state["last_directions"] = ["Old direction"]

    at.sidebar.radio[0].set_value("Library").run()
    assert not at.exception

    # Default is Online papers: only online paper is shown.
    assert any("Retrieval Augmented Generation" in s.value for s in at.subheader)
    assert not any("Retrieval-Augmented Generation" in s.value for s in at.subheader)

    # Switch to My uploads -> clears stale state and shows only upload paper.
    switch_radio = [r for r in at.radio if r.key == "library_section_switch"][0]
    switch_radio.set_value("My uploads").run()
    assert not at.exception
    assert "last_answer" not in at.session_state
    assert "last_directions" not in at.session_state
    assert any("Retrieval-Augmented Generation" in s.value for s in at.subheader)
    assert not any("Retrieval Augmented Generation" in s.value for s in at.subheader)

    # Switch to Both -> shows both origins and duplicate title warning with keep-one buttons.
    switch_radio = [r for r in at.radio if r.key == "library_section_switch"][0]
    switch_radio.set_value("Both").run()
    assert not at.exception
    assert any("matching title" in w.value.lower() for w in at.warning)
    keep_online_btn = [b for b in at.button if b.label == "Keep online (remove upload)"][0]
    keep_online_btn.click().run()
    assert not at.exception
    assert service.get_paper(up_res.paper.id) is None
    assert service.get_paper("online-rag") is not None


def test_clear_stale_analysis_state_helper() -> None:
    # Sanity check that the helper imports cleanly and is callable outside AppTest.
    assert callable(clear_stale_analysis_state)
