# Offline tests for FAISS IndexFlatIP retrieval, grounded QA citations, off-topic refusal, fake IDs, and unselected paper isolation.

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.api.gemini import FakeClient
from src.core.config import Settings
from src.core.db import Database
from src.core.models import AnswerSentence, Chunk, Paper
from src.services.library import LibraryService, SECTION_ONLINE, SECTION_UPLOAD
from src.services.qa import (
    NOT_FOUND_MESSAGE,
    QASchema,
    answer_question,
    retrieve_top_chunks,
)

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


class _KeywordEmbedder:
    """Deterministic keyword-vector embedder for fast offline FAISS tests."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vecs: list[list[float]] = []
        for text in texts:
            low = text.lower()
            v = [
                1.0 if ("rag" in low or "retrieval" in low) else 0.0,
                1.0 if ("dataset" in low or "nq" in low or "triviaqa" in low) else 0.0,
                1.0 if ("latency" in low or "speed" in low) else 0.0,
                0.01,  # small non-zero floor so zero-overlap vectors normalize cleanly
            ]
            vecs.append(v)
        return np.asarray(vecs, dtype=np.float32)


def _setup_papers(db: Database) -> tuple[Paper, Paper, Paper]:
    service = LibraryService(db)
    p_sel = Paper(
        id="p-sel",
        title="Selected RAG Paper",
        origin="online",
        text_status="full_text",
    )
    p_abs = Paper(
        id="p-abs",
        title="Selected Abstract Paper",
        origin="upload",
        text_status="abstract_only",
    )
    p_unsel = Paper(
        id="p-unsel",
        title="Unselected Secret Paper",
        origin="online",
        text_status="full_text",
    )
    for p in (p_sel, p_abs, p_unsel):
        service.add_paper(p)

    service.select_paper("p-sel", section=SECTION_ONLINE)
    service.select_paper("p-abs", section=SECTION_UPLOAD)
    # p_unsel is intentionally NOT selected.

    # Create 10 chunks for p_sel so we also verify top_k=8 cap.
    chunks_sel = [
        Chunk(
            id=f"c-sel-{i}",
            paper_id="p-sel",
            page=i + 1,
            text=(
                "Retrieval-augmented generation uses NQ and TriviaQA datasets."
                if i == 0
                else f"Retrieval background paragraph {i}."
            ),
        )
        for i in range(10)
    ]
    chunk_abs = Chunk(
        id="c-abs-0",
        paper_id="p-abs",
        page=None,
        text="Latency benchmark on CPU.",
    )
    chunk_unsel = Chunk(
        id="c-unsel-0",
        paper_id="p-unsel",
        page=1,
        text="Secret dataset SuperSecretBench used only in unselected paper.",
    )
    db.save_chunks([*chunks_sel, chunk_abs, chunk_unsel])
    return p_sel, p_abs, p_unsel


def test_qa_cited_answer_and_top_8_cap(tmp_path: Path) -> None:
    db = Database(tmp_path / "qa_cited.db")
    p_sel, _, _ = _setup_papers(db)
    embedder = _KeywordEmbedder()

    fake = FakeClient(
        responses=[
            QASchema(
                found=True,
                sentences=[
                    AnswerSentence(
                        text="RAG is evaluated on the NQ and TriviaQA datasets.",
                        chunk_ids=["c-sel-0"],
                    )
                ],
            )
        ],
        db=db,
    )

    res = answer_question(
        "Which datasets does RAG use?",
        [p_sel],
        db,
        llm_client=fake,
        embedder=embedder,
        similarity_threshold=0.2,
    )

    assert len(res.retrieved) == 8  # top-k cap of 8
    assert res.answer.found is True
    assert len(res.cited_sentences) == 1
    assert res.cited_sentences[0].citations == ["[Selected RAG Paper, page 1]"]
    assert res.cited_sentences[0].chunks[0].id == "c-sel-0"
    assert len(db.list_answers()) == 1


def test_qa_multi_paper_diversity_represents_all_selected_papers(tmp_path: Path) -> None:
    db = Database(tmp_path / "qa_div.db")
    p_sel, p_abs, _ = _setup_papers(db)
    embedder = _KeywordEmbedder()

    chunks = [
        *db.get_chunks(p_sel.id),
        *db.get_chunks(p_abs.id),
    ]
    retrieved = retrieve_top_chunks(
        "Which datasets does RAG use?",
        chunks,
        embedder=embedder,
        top_k=8,
    )
    assert len(retrieved) == 8
    assert {r.chunk.paper_id for r in retrieved} == {p_sel.id, p_abs.id}


def test_qa_off_topic_refusal_by_threshold_and_llm(tmp_path: Path) -> None:
    db = Database(tmp_path / "qa_offtopic.db")
    p_sel, _, _ = _setup_papers(db)
    embedder = _KeywordEmbedder()

    # 1. Low similarity threshold triggers immediate refusal without calling Gemini.
    fake_unused = FakeClient(responses=[], db=db)
    res_low = answer_question(
        "What is the recipe for chocolate cake?",
        [p_sel],
        db,
        llm_client=fake_unused,
        embedder=embedder,
        similarity_threshold=0.8,
    )
    assert res_low.answer.found is False
    assert res_low.message == NOT_FOUND_MESSAGE
    assert fake_unused.calls == 0

    # 2. Gemini sets found=False -> returns NOT_FOUND_MESSAGE.
    fake_not_found = FakeClient(
        responses=[QASchema(found=False, sentences=[])],
        db=db,
    )
    res_llm = answer_question(
        "What is the retrieval hardware budget?",
        [p_sel],
        db,
        llm_client=fake_not_found,
        embedder=embedder,
        similarity_threshold=0.1,
    )
    assert res_llm.answer.found is False
    assert res_llm.message == NOT_FOUND_MESSAGE


def test_qa_rejects_fake_chunk_id_and_unsupported_sentences(tmp_path: Path) -> None:
    db = Database(tmp_path / "qa_fake_id.db")
    p_sel, _, _ = _setup_papers(db)
    embedder = _KeywordEmbedder()

    # Sentence 1 cites a hallucinated chunk ID; Sentence 2 has no chunk IDs -> both rejected.
    fake = FakeClient(
        responses=[
            QASchema(
                found=True,
                sentences=[
                    AnswerSentence(text="Invented claim.", chunk_ids=["fake-chunk-999"]),
                    AnswerSentence(text="Unsupported claim.", chunk_ids=[]),
                ],
            )
        ],
        db=db,
    )
    res = answer_question(
        "Which datasets does RAG use?",
        [p_sel],
        db,
        llm_client=fake,
        embedder=embedder,
        similarity_threshold=0.1,
    )
    assert res.answer.found is False
    assert res.message == NOT_FOUND_MESSAGE
    assert res.cited_sentences == []

    # Mixed: one valid sentence + one fake-id sentence -> only valid sentence survives.
    fake_mixed = FakeClient(
        responses=[
            QASchema(
                found=True,
                sentences=[
                    AnswerSentence(text="Valid RAG claim.", chunk_ids=["c-sel-0", "fake-id"]),
                    AnswerSentence(text="Hallucinated claim.", chunk_ids=["fake-id"]),
                ],
            )
        ],
        db=db,
    )
    res_mixed = answer_question(
        "Which datasets does RAG evaluate on?",
        [p_sel],
        db,
        llm_client=fake_mixed,
        embedder=embedder,
        similarity_threshold=0.1,
    )
    assert res_mixed.answer.found is True
    assert len(res_mixed.cited_sentences) == 1
    assert res_mixed.cited_sentences[0].text == "Valid RAG claim."
    assert res_mixed.cited_sentences[0].chunk_ids == ["c-sel-0"]


def test_qa_never_uses_unselected_papers(tmp_path: Path) -> None:
    db = Database(tmp_path / "qa_unselected.db")
    p_sel, _, p_unsel = _setup_papers(db)
    embedder = _KeywordEmbedder()

    # Even if Gemini attempts to cite c-unsel-0, it is not in selected papers and must be rejected.
    fake = FakeClient(
        responses=[
            QASchema(
                found=True,
                sentences=[
                    AnswerSentence(
                        text="It uses SuperSecretBench.",
                        chunk_ids=["c-unsel-0"],
                    )
                ],
            )
        ],
        db=db,
    )
    res = answer_question(
        "Does it use retrieval?",
        [p_sel],  # only selected paper passed
        db,
        llm_client=fake,
        embedder=embedder,
        similarity_threshold=0.1,
    )
    assert all(r.chunk.paper_id != p_unsel.id for r in res.retrieved)
    assert res.answer.found is False
    assert res.message == NOT_FOUND_MESSAGE


def test_ask_ui_cited_answer_and_section_switch_clears_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "ui_qa.db"
    temp_env = tmp_path / ".env"
    temp_env.write_text(
        f"GEMINI_API_KEY=fake-key\nDB_PATH={db_path}\nDATA_DIR={tmp_path}\n",
        encoding="utf-8",
    )

    from src.core import config as config_mod
    from src.services import qa as qa_mod

    real_load_settings = config_mod.load_settings
    monkeypatch.setattr(
        config_mod,
        "load_settings",
        lambda *a, **kw: real_load_settings(env_path=temp_env),
    )

    db = Database(db_path)
    _setup_papers(db)

    monkeypatch.setattr(
        qa_mod,
        "SentenceTransformerEmbedder",
        lambda *a, **kw: _KeywordEmbedder(),
    )
    monkeypatch.setattr(
        qa_mod,
        "GeminiClient",
        lambda **kwargs: FakeClient(
            responses=[
                QASchema(
                    found=True,
                    sentences=[
                        AnswerSentence(
                            text="RAG uses NQ and TriviaQA.",
                            chunk_ids=["c-sel-0"],
                        )
                    ],
                )
            ],
            db=kwargs.get("db"),
        ),
    )

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.sidebar.radio[0].set_value("Ask").run()
    assert not at.exception

    q_input = [t for t in at.text_input if t.key == "qa_question_input_online"][0]
    q_input.set_value("Which datasets does RAG use?")
    ask_btn = [b for b in at.button if b.label == "Ask"][0]
    ask_btn.click().run()
    assert not at.exception
    assert any("[Selected RAG Paper, page 1]" in m.value for m in at.markdown)

    # Switching section clears the old answer.
    switch = [r for r in at.radio if r.key == "ask_section_switch"][0]
    switch.set_value("My uploads").run()
    assert not at.exception
    assert "qa_answer" not in at.session_state
