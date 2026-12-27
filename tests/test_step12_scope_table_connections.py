# Tests for section detection, reprocessing, table QA, and code-first connection explanations.

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

from src.api.gemini import FakeClient
from src.core.db import Database
from src.core.models import AnswerSentence, Chunk, Evidence, Extraction, Field, Page, Paper
from src.services.chunking import chunk_pages
from src.services.comparison import build_comparison_dataframe, load_extractions_map
from src.services.connections import (
    ConnectionsSchema,
    NO_STRONG_CONNECTION_MESSAGE,
    explain_connections,
)
from src.services.library import LibraryService, SECTION_ONLINE, SECTION_UPLOAD
from src.services.pdf_extract import detect_heading_section
from src.services.qa import (
    NOT_FOUND_MESSAGE,
    QASchema,
    answer_question,
    ask_about_table,
    find_missing_sections,
)

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


class _Step12Embedder:
    """Deterministic embedder for testing section filtering, table QA, and connections."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vecs: list[list[float]] = []
        for text in texts:
            low = text.lower()
            if "quantum" in low or "photonic" in low:
                vecs.append([0.0, 0.0, 1.0, 0.01])
            elif "rag" in low or "retrieval" in low or "dataset" in low or "nq" in low:
                vecs.append([1.0, 0.5, 0.0, 0.01])
            elif "limitation" in low or "stale" in low:
                vecs.append([0.2, 1.0, 0.0, 0.01])
            else:
                vecs.append([0.5, 0.2, 0.0, 0.01])
        return np.asarray(vecs, dtype=np.float32)


def _make_sectioned_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_textbox(
        pymupdf.Rect(50, 50, 545, 790),
        (
            "Title header without heading\n\n"
            "1. Introduction\n"
            "We introduce a retrieval system for question answering.\n\n"
            "2. Method\n"
            "Our method combines BM25 and dense passage retrieval."
        ),
        fontsize=11,
    )
    p2 = doc.new_page()
    p2.insert_textbox(
        pymupdf.Rect(50, 50, 545, 790),
        (
            "3. Results\n"
            "Experiments on NQ achieve 45.2% exact match.\n\n"
            "4. Limitations\n"
            "The index can become stale over time."
        ),
        fontsize=11,
    )
    raw = doc.tobytes()
    doc.close()
    return raw


def test_heading_detection_other_fallback_and_reprocess(tmp_path: Path) -> None:
    assert detect_heading_section("1. Introduction") == "Introduction"
    assert detect_heading_section("II. Related Work") == "Related work"
    assert detect_heading_section("3.2 Methodology:") == "Method"
    assert detect_heading_section("Limitations") == "Limitations"
    assert detect_heading_section("Future Work") == "Future work"
    assert detect_heading_section("This is a regular sentence about datasets and methods.") is None

    db = Database(tmp_path / "sec.db")
    service = LibraryService(db)
    pdfs_dir = tmp_path / "pdfs"

    res = service.ingest_uploaded_pdf(
        "sectioned.pdf",
        _make_sectioned_pdf_bytes(),
        title="Sectioned Paper",
        pdfs_dir=pdfs_dir,
    )
    chunks = service.get_chunks(res.paper.id)
    sections_found = {c.section for c in chunks}
    assert "Other" in sections_found
    assert "Introduction" in sections_found
    assert "Method" in sections_found
    assert "Results" in sections_found
    assert "Limitations" in sections_found

    # Simulate an older paper whose chunks only had section="Other" and reprocess it.
    old_chunks = [c.model_copy(update={"section": "Other"}) for c in chunks]
    db.save_chunks(old_chunks)
    assert {c.section for c in db.get_chunks(res.paper.id)} == {"Other"}

    reprocessed = service.reprocess_existing_papers()
    assert reprocessed == 1
    assert "Method" in {c.section for c in db.get_chunks(res.paper.id)}

    # Missing section detection.
    missing = find_missing_sections(db, [res.paper], ["Method", "Conclusion"])
    assert missing == {"Sectioned Paper": ["Conclusion"]}


def test_unticked_papers_and_sections_never_used_in_qa_and_table_qa(tmp_path: Path) -> None:
    db = Database(tmp_path / "scope.db")
    service = LibraryService(db)
    embedder = _Step12Embedder()

    p1 = Paper(id="p1", title="Ticked Paper", origin="online", text_status="full_text")
    p2 = Paper(id="p2", title="Unticked Paper", origin="online", text_status="full_text")
    service.add_paper(p1)
    service.add_paper(p2)
    service.select_paper("p1", section=SECTION_ONLINE)
    service.select_paper("p2", section=SECTION_ONLINE)

    db.save_chunks(
        [
            Chunk(
                id="c-p1-method",
                paper_id="p1",
                page=2,
                section="Method",
                text="RAG uses dense passage retrieval on NQ.",
            ),
            Chunk(
                id="c-p1-lim",
                paper_id="p1",
                page=5,
                section="Limitations",
                text="Secret limitation: stale index fails on real-time queries.",
            ),
            Chunk(
                id="c-p2-method",
                paper_id="p2",
                page=1,
                section="Method",
                text="Unticked paper secret method.",
            ),
        ]
    )
    db.save_extraction(
        Extraction(
            paper_id="p1",
            method=Field(value="Dense RAG", unverified=False),
            limitations=Field(value="Unverified table claim", unverified=True),
        )
    )

    # 1. answer_question with only Method ticked must never retrieve Limitations or Unticked Paper.
    fake_qa = FakeClient(
        responses=[
            QASchema(
                found=True,
                sentences=[
                    AnswerSentence(text="Attempted leak.", chunk_ids=["c-p1-lim", "c-p2-method"])
                ],
            )
        ],
        db=db,
    )
    qa_res = answer_question(
        "What are the limitations?",
        [p1],  # only ticked paper
        db,
        sections=["Method"],  # only ticked section
        llm_client=fake_qa,
        embedder=embedder,
        similarity_threshold=0.0,
    )
    assert all(r.chunk.section == "Method" and r.chunk.paper_id == "p1" for r in qa_res.retrieved)
    assert qa_res.answer.found is False
    assert qa_res.message == NOT_FOUND_MESSAGE

    # 2. ask_about_table: table cell alone without valid chunk_id is rejected; valid chunk_id cites [paper, section, page].
    ext_map = load_extractions_map(db, [p1])
    visible_df = build_comparison_dataframe([p1], ext_map)
    assert "[unverified]" in visible_df.loc[0, "Limitations"]

    fake_table_bad = FakeClient(
        responses=[
            QASchema(
                found=True,
                sentences=[
                    AnswerSentence(text="Table says unverified claim.", chunk_ids=[]),
                ],
            )
        ],
        db=db,
    )
    t_bad = ask_about_table(
        "What are the limitations?",
        visible_df,
        [p1],
        db,
        sections=["Method"],
        llm_client=fake_table_bad,
        embedder=embedder,
        similarity_threshold=0.0,
    )
    assert t_bad.answer.found is False
    assert t_bad.message == NOT_FOUND_MESSAGE

    fake_table_ok = FakeClient(
        responses=[
            QASchema(
                found=True,
                sentences=[
                    AnswerSentence(text="It uses dense passage retrieval on NQ.", chunk_ids=["c-p1-method"]),
                ],
            )
        ],
        db=db,
    )
    t_ok = ask_about_table(
        "What method and dataset are used?",
        visible_df,
        [p1],
        db,
        sections=["Method"],
        llm_client=fake_table_ok,
        embedder=embedder,
        similarity_threshold=0.0,
    )
    assert t_ok.answer.found is True
    assert t_ok.cited_sentences[0].citations == ["[Ticked Paper, Method, page 2]"]
    assert "[unverified]" in fake_table_ok.prompts[0]


def test_explain_connections_related_and_unrelated_papers(tmp_path: Path) -> None:
    db = Database(tmp_path / "conn.db")
    service = LibraryService(db)
    embedder = _Step12Embedder()

    p1 = Paper(
        id="p1",
        title="RAG Paper A",
        authors=["Alice"],
        topics=["IR"],
        origin="upload",
        text_status="full_text",
    )
    p2 = Paper(
        id="p2",
        title="RAG Paper B",
        authors=["Bob"],
        topics=["IR"],
        origin="online",
        text_status="full_text",
    )
    p_unrel = Paper(
        id="p3",
        title="Quantum Optics Paper",
        authors=["Carol"],
        topics=["Physics"],
        origin="online",
        text_status="full_text",
    )
    for p in (p1, p2, p_unrel):
        service.add_paper(p)

    db.save_extraction(
        Extraction(
            paper_id="p1",
            method_names=["RAG"],
            dataset_names=["NQ"],
        )
    )
    db.save_extraction(
        Extraction(
            paper_id="p2",
            method_names=["RAG"],
            dataset_names=["TriviaQA"],
        )
    )
    db.save_extraction(
        Extraction(
            paper_id="p3",
            method_names=["Photonic Interferometry"],
            dataset_names=["OpticsBench"],
        )
    )
    db.save_chunks(
        [
            Chunk(
                id="c1",
                paper_id="p1",
                page=1,
                section="Method",
                text="RAG retrieves passages from Wikipedia for NQ.",
            ),
            Chunk(
                id="c2",
                paper_id="p2",
                page=2,
                section="Method",
                text="RAG retrieves passages and evaluates on TriviaQA.",
            ),
            Chunk(
                id="c3",
                paper_id="p3",
                page=1,
                section="Method",
                text="Quantum photonic interferometers measure photon entanglement.",
            ),
        ]
    )

    # 1. Related papers (p1 & p2): code finds shared Method/Topic + similar passages, Gemini cites chunks.
    fake_conn = FakeClient(
        responses=[
            ConnectionsSchema(
                has_connection=True,
                points=[
                    AnswerSentence(
                        text="Both papers use RAG passage retrieval but evaluate on different datasets.",
                        chunk_ids=["c1", "c2"],
                    )
                ],
            )
        ],
        db=db,
    )
    res_rel = explain_connections(
        [p1, p2],
        db,
        sections=["Method"],
        llm_client=fake_conn,
        embedder=embedder,
        similarity_threshold=0.7,
    )
    assert res_rel.has_strong_connection is True
    assert any("Shared Method: Retrieval-Augmented Generation" in lnk.link for lnk in res_rel.links)
    assert any("Similar passages" in lnk.link for lnk in res_rel.links)
    assert len(res_rel.points) == 1
    assert "[RAG Paper A, Method, page 1]" in res_rel.points[0].citations
    assert "[RAG Paper B, Method, page 2]" in res_rel.points[0].citations

    # 2. Unrelated papers (p1 & p3): no shared entities and low passage similarity -> no strong connection.
    fake_unused = FakeClient(responses=[], db=db)
    res_unrel = explain_connections(
        [p1, p_unrel],
        db,
        sections=["Method"],
        llm_client=fake_unused,
        embedder=embedder,
        similarity_threshold=0.7,
    )
    assert res_unrel.has_strong_connection is False
    assert res_unrel.links == []
    assert res_unrel.points == []
    assert res_unrel.message == NO_STRONG_CONNECTION_MESSAGE
    assert fake_unused.calls == 0


def test_compare_ui_table_qa_and_connections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "ui_step12.db"
    temp_env = tmp_path / ".env"
    temp_env.write_text(
        f"GEMINI_API_KEY=fake-key\nDB_PATH={db_path}\nDATA_DIR={tmp_path}\n",
        encoding="utf-8",
    )

    from src.core import config as config_mod
    from src.services import connections as conn_mod
    from src.services import qa as qa_mod

    real_load_settings = config_mod.load_settings
    monkeypatch.setattr(
        config_mod,
        "load_settings",
        lambda *a, **kw: real_load_settings(env_path=temp_env),
    )

    db = Database(db_path)
    service = LibraryService(db)
    p1 = Paper(id="p1", title="UI Paper 1", topics=["IR"], origin="online", text_status="full_text")
    p2 = Paper(id="p2", title="UI Paper 2", topics=["IR"], origin="online", text_status="full_text")
    service.add_paper(p1)
    service.add_paper(p2)
    service.select_paper("p1", section=SECTION_ONLINE)
    service.select_paper("p2", section=SECTION_ONLINE)
    db.save_extraction(Extraction(paper_id="p1", method=Field(value="RAG"), method_names=["RAG"]))
    db.save_extraction(Extraction(paper_id="p2", method=Field(value="RAG"), method_names=["RAG"]))
    db.save_chunks(
        [
            Chunk(id="c1", paper_id="p1", page=1, section="Method", text="RAG method one."),
            Chunk(id="c2", paper_id="p2", page=1, section="Method", text="RAG method two."),
        ]
    )

    monkeypatch.setattr(qa_mod, "SentenceTransformerEmbedder", lambda *a, **kw: _Step12Embedder())
    monkeypatch.setattr(conn_mod, "SentenceTransformerEmbedder", lambda *a, **kw: _Step12Embedder())
    monkeypatch.setattr(
        qa_mod,
        "GeminiClient",
        lambda **kwargs: FakeClient(
            responses=[
                QASchema(
                    found=True,
                    sentences=[AnswerSentence(text="Both use RAG.", chunk_ids=["c1", "c2"])],
                )
            ],
            db=kwargs.get("db"),
        ),
    )
    monkeypatch.setattr(
        conn_mod,
        "GeminiClient",
        lambda **kwargs: FakeClient(
            responses=[
                ConnectionsSchema(
                    has_connection=True,
                    points=[AnswerSentence(text="Papers agree on RAG.", chunk_ids=["c1", "c2"])],
                )
            ],
            db=kwargs.get("db"),
        ),
    )

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.sidebar.radio[0].set_value("Compare").run()
    assert not at.exception

    q_box = [t for t in at.text_input if t.key == "compare_table_q_online"][0]
    q_box.set_value("How do they compare?")
    ask_btn = [b for b in at.button if b.label == "Ask about table"][0]
    ask_btn.click().run()
    assert not at.exception
    assert any("[UI Paper 1, Method, page 1]" in m.value for m in at.markdown)

    conn_btn = [b for b in at.button if b.label == "Explain connections"][0]
    conn_btn.click().run()
    assert not at.exception
    assert any("Papers agree on RAG." in m.value for m in at.markdown)
