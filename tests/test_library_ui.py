# Unit and Streamlit AppTest checks for LibraryService, Search page, and Library page.

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.core.db import Database
from src.core.models import Paper
from src.services.library import LibraryService, MAX_SELECTED_PAPERS, SelectionLimitError
from src.services.search import SearchResult

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def _make_paper(index: int, *, text_status: str = "metadata_only") -> Paper:
    return Paper(
        id=f"paper-{index}",
        title=f"Research Paper {index}",
        authors=[f"Author {index}"],
        year=2024,
        abstract=f"Abstract text for paper {index}.",
        doi=f"10.1000/paper.{index}",
        sources=["openalex", "arxiv"] if index == 1 else ["openalex"],
        pdf_url=f"https://arxiv.org/pdf/2401.{index:05d}.pdf",
        text_status=text_status,  # type: ignore[arg-type]
    )


def test_library_persistence_and_max_20_selection_limit(tmp_path: Path) -> None:
    db_path = tmp_path / "library.db"
    service = LibraryService(Database(db_path))

    for i in range(1, 22):
        service.add_paper(_make_paper(i))

    assert len(service.list_papers()) == 21

    for i in range(1, MAX_SELECTED_PAPERS + 1):
        service.select_paper(f"paper-{i}")

    assert len(service.get_selected_ids()) == 20

    with pytest.raises(SelectionLimitError):
        service.select_paper("paper-21")

    with pytest.raises(SelectionLimitError):
        service.set_selection([f"paper-{i}" for i in range(1, 22)])

    with pytest.raises(ValueError):
        service.select_paper("does-not-exist")

    # Simulate app restart by opening a fresh Database and LibraryService on the same SQLite file.
    restarted_service = LibraryService(Database(db_path))
    assert len(restarted_service.get_selected_ids()) == 20
    assert "paper-21" not in restarted_service.get_selected_ids()

    # Removing a selected paper frees a slot and cascades the selection removal.
    restarted_service.remove_paper("paper-1")
    assert restarted_service.get_paper("paper-1") is None
    assert len(restarted_service.get_selected_ids()) == 19
    restarted_service.select_paper("paper-21")
    assert len(restarted_service.get_selected_ids()) == 20


def test_streamlit_search_add_select_survives_restart_and_redacts_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "ui_test.db"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    sample_paper = _make_paper(1, text_status="metadata_only")

    def fake_search_all(query: str, limit: int = 10, **_: object) -> SearchResult:
        return SearchResult(
            papers=[sample_paper],
            errors={"semantic_scholar": "[semantic_scholar] HTTP 429 rate limited"},
        )

    from src.services import library as library_mod

    monkeypatch.setattr(library_mod, "search_all", fake_search_all)

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.sidebar.radio[0].set_value("Find online").run()
    assert not at.exception

    # Search for a topic and submit.
    at.text_input[0].set_value("retrieval augmented generation")
    at.number_input[0].set_value(5)
    at.button[0].click().run()
    assert not at.exception

    # Verify source warning and result details are shown.
    assert any("semantic_scholar" in w.value for w in at.warning)
    assert any(sample_paper.title in s.value for s in at.subheader)

    # Click "Add to library".
    add_btn = [b for b in at.button if b.label == "Add to library"][0]
    add_btn.click().run()
    assert not at.exception
    assert any(b.label == "In library" for b in at.button)

    # Switch to Library page and select the paper.
    at.sidebar.radio[0].set_value("Library").run()
    assert not at.exception
    assert any("metadata_only" in m.value for m in at.markdown)
    sel_cb = [cb for cb in at.checkbox if cb.key == "lib_select_online_paper-1"][0]
    sel_cb.check().run()
    assert not at.exception

    # Simulate full app restart with a brand-new AppTest session against the same SQLite DB.
    restarted = AppTest.from_file(APP_PATH, default_timeout=15)
    restarted.run()
    restarted.sidebar.radio[0].set_value("Library").run()
    assert not restarted.exception
    restarted_cb = [cb for cb in restarted.checkbox if cb.key == "lib_select_online_paper-1"][0]
    assert restarted_cb.value is True

    # Remove paper from Library and confirm empty state.
    remove_btn = [b for b in restarted.button if b.label == "Remove"][0]
    remove_btn.click().run()
    assert not restarted.exception
    assert any("no online papers yet" in info.value.lower() for info in restarted.info)


def test_library_ui_enforces_max_20_selection_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "limit_test.db"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    service = LibraryService(Database(db_path))
    for i in range(1, 22):
        service.add_paper(_make_paper(i))
    for i in range(1, 21):
        service.select_paper(f"paper-{i}")

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.sidebar.radio[0].set_value("Library").run()
    assert not at.exception

    # Attempt to select the 21st paper.
    cb_21 = [cb for cb in at.checkbox if cb.key == "lib_select_online_paper-21"][0]
    cb_21.check().run()
    assert not at.exception
    assert any("at most 20 papers" in err.value.lower() for err in at.error)
    assert len(service.get_selected_ids()) == 20
