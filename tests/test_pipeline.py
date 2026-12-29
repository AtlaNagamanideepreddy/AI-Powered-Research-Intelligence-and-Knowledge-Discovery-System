# Tests for unified Analyse pipeline, stage skipping, failure isolation, DEMO_MODE=1, and full app navigation.

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

from src.api.base import APIError, BaseAPIClient
from src.api.gemini import FakeClient, GeminiClient, GeminiError
from src.core.config import Settings
from src.core.db import Database
from src.core.models import Paper
from src.services.extraction import (
    ExtractedFieldSchema,
    ExtractedQuote,
    PaperExtractionSchema,
)
from src.services.library import LibraryService
from src.services.pipeline import analyse_selected_papers

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


class _StubEmbedder:
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.ones((len(texts), 4), dtype=np.float32)


class _FakePDFResponse:
    def __init__(self, status_code: int, body: bytes) -> None:
        self.status_code = status_code
        self._body = body
        self.headers = {"Content-Length": str(len(body))}

    def iter_content(self, chunk_size: int = 65536):
        yield self._body

    def close(self) -> None:
        return None


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), text, fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_pipeline_runs_all_stages_skips_finished_and_isolates_failures(tmp_path: Path) -> None:
    db = Database(tmp_path / "pipe.db")
    settings = Settings(
        data_dir=tmp_path,
        db_path=tmp_path / "pipe.db",
        pdfs_dir=tmp_path / "pdfs",
        gemini_api_key="secret-gem-key",
    )
    service = LibraryService(db)

    p_ok = Paper(
        id="p-ok",
        title="Good Online Paper",
        origin="online",
        pdf_url="https://arxiv.org/pdf/2401.00001.pdf",
        text_status="metadata_only",
    )
    p_fail = Paper(
        id="p-fail",
        title="Failing Paper",
        origin="online",
        abstract="Fallback abstract.",
        text_status="metadata_only",
    )
    service.add_paper(p_ok)
    service.add_paper(p_fail)

    pdf_bytes = _make_pdf_bytes("1. Method\nWe evaluate RAG on Natural Questions.")
    fake_llm = FakeClient(
        responses=[
            PaperExtractionSchema(
                method=ExtractedFieldSchema(
                    value="RAG",
                    quotes=[ExtractedQuote(quote="We evaluate RAG on Natural Questions.", page=1)],
                ),
                method_names=["RAG"],
                dataset_names=["Natural Questions"],
            ),
            GeminiError("Simulated LLM failure on p-fail with secret-gem-key"),
        ],
        db=db,
        max_retries=0,
    )

    res1 = analyse_selected_papers(
        [p_ok, p_fail],
        db,
        settings=settings,
        llm_client=fake_llm,
        embedder=_StubEmbedder(),
        http_get=lambda *a, **kw: _FakePDFResponse(200, pdf_bytes),
    )

    assert res1.succeeded == ["p-ok"]
    assert "p-fail" in res1.failed
    assert "secret-gem-key" not in res1.failed["p-fail"]

    # Verify p-ok completed download, text, chunks, embeddings, extraction, and verification.
    reloaded_ok = db.get_paper("p-ok")
    assert reloaded_ok is not None
    assert reloaded_ok.text_status == "full_text"
    assert len(db.get_chunks("p-ok")) >= 1
    ext_ok = db.get_extraction("p-ok")
    assert ext_ok is not None
    assert ext_ok.method.evidence[0].verified is True

    # Re-running pipeline on p-ok skips finished stages without calling LLM again.
    calls_before = fake_llm.calls
    res2 = analyse_selected_papers(
        [reloaded_ok],
        db,
        settings=settings,
        llm_client=fake_llm,
        embedder=_StubEmbedder(),
    )
    assert fake_llm.calls == calls_before
    assert "p-ok" in res2.skipped
    assert res2.outcomes[0].text_stage == "skipped"
    assert res2.outcomes[0].embeddings_stage == "skipped"
    assert res2.outcomes[0].extraction_stage == "skipped"


def test_demo_mode_uses_cached_data_only(tmp_path: Path) -> None:
    db = Database(tmp_path / "demo.db")

    # 1. BaseAPIClient in cache_only mode raises without network call when uncached, and returns when cached.
    api_client = BaseAPIClient("openalex", db=db, cache_only=True)
    with pytest.raises(APIError, match="DEMO_MODE=1"):
        api_client.get("https://api.openalex.org/works", params={"search": "rag"})

    cache_key = api_client.make_cache_key(
        "https://api.openalex.org/works", {"search": "rag"}
    )
    db.set_api_cache(cache_key, "openalex", {"results": [{"title": "Cached Paper"}]})
    cached_payload = api_client.get("https://api.openalex.org/works", params={"search": "rag"})
    assert cached_payload == {"results": [{"title": "Cached Paper"}]}

    # 2. GeminiClient in cache_only mode raises without SDK call when uncached.
    gem_client = GeminiClient(model="gemini-2.5-flash", db=db, cache_only=True)
    with pytest.raises(GeminiError, match="DEMO_MODE=1"):
        gem_client.generate("uncached prompt", PaperExtractionSchema)


def test_full_app_all_seven_pages_empty_states_and_sidebar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "full_app.db"
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GEMINI_API_KEY=top-secret-gemini-999",
                "GEMINI_MODEL=gemini-2.5-flash",
                f"DB_PATH={db_path}",
                f"DATA_DIR={tmp_path}",
                "DEMO_MODE=1",
            ]
        ),
        encoding="utf-8",
    )

    from src.core import config as config_mod

    real_load_settings = config_mod.load_settings
    monkeypatch.setattr(
        config_mod,
        "load_settings",
        lambda *a, **kw: real_load_settings(env_path=env_file),
    )

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    expected_pages = (
        "Home",
        "My uploads",
        "Find online",
        "Library",
        "Compare",
        "Ask",
        "Graph",
        "Directions",
    )
    assert tuple(at.sidebar.radio[0].options) == expected_pages

    # Sidebar never exposes secret values or API key status.
    sidebar_md = "\n".join(m.value for m in at.sidebar.markdown)
    assert "Gemini:" not in sidebar_md
    assert "top-secret-gemini-999" not in sidebar_md

    # Visit every page cleanly and confirm empty-state messages render with no exceptions.
    for page_name in expected_pages:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception
        assert len(at.info) >= 1

    # Verify Home interactive navigation buttons (Start Exploring, Quick Actions, Explore Graph)
    # do not raise StreamlitWidgetAlreadyInstantiatedError.
    at.sidebar.radio[0].set_value("Home").run()
    assert not at.exception
    start_btn = [b for b in at.button if "Start Exploring" in b.label][0]
    start_btn.click().run()
    assert not at.exception
    assert at.sidebar.radio[0].value == "Find online"

    at.sidebar.radio[0].set_value("Home").run()
    explore_graph_btn = [b for b in at.button if "Explore Graph" in b.label][0]
    explore_graph_btn.click().run()
    assert not at.exception
    assert at.sidebar.radio[0].value == "Graph"
