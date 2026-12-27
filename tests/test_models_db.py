# Unit tests verifying Pydantic validation and SQLite round-trips for every core model and cache table.

from __future__ import annotations

import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.core.db import Database
from src.core.models import (
    Answer,
    AnswerSentence,
    Chunk,
    Direction,
    Evidence,
    Extraction,
    Field,
    Page,
    Paper,
)


def _sample_paper(paper_id: str = "paper-1") -> Paper:
    return Paper(
        id=paper_id,
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        authors=["Patrick Lewis", "Ethan Perez"],
        year=2020,
        abstract="We explore a general-purpose fine-tuning recipe for retrieval-augmented generation.",
        doi="10.48550/arXiv.2005.11401",
        arxiv_id="2005.11401",
        topics=["NLP", "Retrieval-Augmented Generation"],
        sources=["arxiv", "semantic_scholar"],
        pdf_url="https://arxiv.org/pdf/2005.11401.pdf",
        pdf_path="data/pdfs/paper-1.pdf",
        pdf_sha256="abc123def456",
        text_status="full_text",
    )


def test_model_defaults_and_validation() -> None:
    empty_field = Field(value="   ")
    assert empty_field.value == "Not reported"
    assert empty_field.evidence == []
    assert empty_field.edited is False

    none_field = Field(value=None)
    assert none_field.value == "Not reported"

    default_extraction = Extraction(paper_id="p1")
    assert default_extraction.objective.value == "Not reported"
    assert default_extraction.future_work.value == "Not reported"

    with pytest.raises(ValidationError):
        Page(paper_id="p1", page=0, text="Invalid page index")

    with pytest.raises(ValidationError):
        Paper(id="p1", title="Bad Status", text_status="unknown")  # type: ignore[arg-type]


def test_save_and_reload_all_models_sqlite(tmp_path: Path) -> None:
    db = Database(tmp_path / "test_research.db")

    # 1. Paper (all text_status options)
    paper1 = _sample_paper("paper-1")
    paper2 = Paper(
        id="paper-2",
        title="Abstract Only Study",
        authors=["Author A"],
        year=2024,
        abstract="Only the abstract is available.",
        sources=["openalex"],
        text_status="abstract_only",
    )
    paper3 = Paper(id="paper-3", title="Scanned Paper", text_status="scanned")
    paper4 = Paper(id="paper-4", title="Metadata Paper", text_status="metadata_only")

    for paper in (paper1, paper2, paper3, paper4):
        db.save_paper(paper)

    assert db.get_paper("paper-1") == paper1
    assert db.get_paper("paper-2") == paper2
    assert db.get_paper("paper-3") == paper3
    assert db.get_paper("paper-4") == paper4
    assert len(db.list_papers()) == 4

    # 2. Pages
    pages = [
        Page(paper_id="paper-1", page=2, text="Second page body."),
        Page(paper_id="paper-1", page=1, text="First page body."),
    ]
    db.save_pages(pages)
    reloaded_pages = db.get_pages("paper-1")
    assert reloaded_pages == [
        Page(paper_id="paper-1", page=1, text="First page body."),
        Page(paper_id="paper-1", page=2, text="Second page body."),
    ]

    # 3. Chunks (with page number and with page=None for abstract-only)
    chunk1 = Chunk(id="c1", paper_id="paper-1", page=1, text="First page chunk.")
    chunk_abs = Chunk(id="c-abs", paper_id="paper-2", page=None, text="Abstract chunk.")
    db.save_chunks([chunk1, chunk_abs])
    assert db.get_chunk("c1") == chunk1
    assert db.get_chunk("c-abs") == chunk_abs
    assert db.get_chunks("paper-1") == [chunk1]
    assert db.get_chunks("paper-2") == [chunk_abs]

    # 4. Evidence (standalone and inside Extraction)
    standalone_ev = Evidence(
        id="ev-standalone",
        paper_id="paper-2",
        page=None,
        quote="Only the abstract is available.",
        verified=False,
    )
    db.save_evidence(standalone_ev)
    assert db.get_evidence("ev-standalone") == standalone_ev

    # 5. Field & Extraction
    ev_obj = Evidence(
        id="ev-1",
        paper_id="paper-1",
        page=1,
        quote="We explore a general-purpose fine-tuning recipe for RAG.",
        verified=True,
    )
    ev_lim = Evidence(
        id="ev-2",
        paper_id="paper-1",
        page=None,
        quote="Unverified quote without page.",
        verified=False,
    )
    extraction = Extraction(
        paper_id="paper-1",
        objective=Field(value="Improve knowledge-intensive NLP tasks.", evidence=[ev_obj], edited=False),
        method=Field(value="RAG-Sequence and RAG-Token", evidence=[ev_obj], edited=True),
        dataset=Field(value="Natural Questions, TriviaQA"),
        metrics=Field(value="Exact Match"),
        results=Field(value="Outperforms parametric seq2seq baselines."),
        limitations=Field(value="Retrieval index can become stale.", evidence=[ev_lim], edited=False),
        future_work=Field(),
        method_names=["RAG-Sequence", "RAG-Token", "DPR"],
        dataset_names=["Natural Questions", "TriviaQA"],
    )
    db.save_extraction(extraction)
    reloaded_extraction = db.get_extraction("paper-1")
    assert reloaded_extraction == extraction
    assert db.get_evidence("ev-1") == ev_obj
    assert len(db.get_evidence_for_paper("paper-1")) == 2

    # 6. Answer
    answer_found = Answer(
        question="What models are proposed?",
        found=True,
        sentences=[
            AnswerSentence(text="The paper proposes RAG-Sequence and RAG-Token.", chunk_ids=["c1"]),
        ],
    )
    answer_missing = Answer(question="What is the GPU cost?", found=False, sentences=[])
    aid1 = db.save_answer(answer_found)
    aid2 = db.save_answer(answer_missing)
    assert db.get_answer(aid1) == answer_found
    assert db.get_answer(aid2) == answer_missing
    assert db.list_answers() == [answer_found, answer_missing]

    # 7. Direction
    direction = Direction(
        title="Dynamic Index Refreshing for RAG",
        explanation="Addresses stale non-parametric memory noted in the paper.",
        first_experiment="Benchmark incremental FAISS updates on updated Wikipedia snapshots.",
        evidence_ids=["ev-1", "ev-2"],
    )
    did = db.save_direction(direction)
    assert db.get_direction(did) == direction
    assert db.list_directions() == [direction]

    # 8. Selected papers
    db.select_paper("paper-1")
    db.select_paper("paper-2")
    assert db.get_selected_paper_ids() == ["paper-1", "paper-2"]
    db.unselect_paper("paper-2")
    assert db.get_selected_papers() == [paper1]
    db.set_selected_papers(["paper-2", "paper-3"], section="custom")
    assert db.get_selected_paper_ids(section="custom") == ["paper-2", "paper-3"]

    # 9. API Cache & LLM Cache
    db.set_api_cache("openalex:rag:10", "openalex", {"results": [{"id": "W1"}]})
    assert db.get_api_cache("openalex:rag:10", max_age_seconds=3600) == {"results": [{"id": "W1"}]}

    db.set_api_cache("expired:key", "arxiv", {"results": []}, created_at=time.time() - 100)
    assert db.get_api_cache("expired:key", max_age_seconds=10) is None

    db.set_llm_cache("hash-123", "gemini-3.8-flash", "Extraction", '{"paper_id": "paper-1"}')
    assert db.get_llm_cache("hash-123") == '{"paper_id": "paper-1"}'

    # 10. Cascade delete
    db.delete_paper("paper-1")
    assert db.get_paper("paper-1") is None
    assert db.get_pages("paper-1") == []
    assert db.get_chunks("paper-1") == []
    assert db.get_extraction("paper-1") is None
    assert db.get_selected_paper_ids() == []


def test_in_memory_database_round_trip() -> None:
    db = Database(":memory:")
    try:
        paper = _sample_paper("mem-1")
        db.save_paper(paper)
        assert db.get_paper("mem-1") == paper
    finally:
        db.close()
