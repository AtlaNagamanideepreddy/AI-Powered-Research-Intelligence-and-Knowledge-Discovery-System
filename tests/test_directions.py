# Offline tests for research direction clustering, evidence validation, ranking, Markdown export, and Directions UI.

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.api.gemini import FakeClient
from src.core.db import Database
from src.core.models import Evidence, Extraction, Field, Paper
from src.services.directions import (
    DIRECTIONS_NOTICE,
    DirectionSchema,
    collect_verified_passages,
    export_directions_markdown,
    generate_directions,
)
from src.services.library import LibraryService, SECTION_ONLINE, SECTION_UPLOAD

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


class _TopicClusterEmbedder:
    """Deterministic embedder separating stale-index vs latency passages."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vecs: list[list[float]] = []
        for text in texts:
            low = text.lower()
            if "stale" in low or "index" in low:
                vecs.append([1.0, 0.0, 0.01])
            elif "latency" in low or "slow" in low:
                vecs.append([0.0, 1.0, 0.01])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return np.asarray(vecs, dtype=np.float32)


def _seed_papers_with_limitations(db: Database) -> list[Paper]:
    service = LibraryService(db)
    p1 = Paper(id="p1", title="Paper One", origin="upload", text_status="full_text")
    p2 = Paper(id="p2", title="Paper Two", origin="online", text_status="full_text")
    p3 = Paper(id="p3", title="Paper Three", origin="online", text_status="abstract_only")
    for p in (p1, p2, p3):
        service.add_paper(p)
    service.select_paper("p1", section=SECTION_UPLOAD)
    service.select_paper("p2", section=SECTION_ONLINE)
    service.select_paper("p3", section=SECTION_ONLINE)

    db.save_extraction(
        Extraction(
            paper_id="p1",
            limitations=Field(
                value="Stale index",
                evidence=[
                    Evidence(
                        id="ev-p1-stale",
                        paper_id="p1",
                        page=5,
                        quote="The vector index becomes stale when documents update.",
                        verified=True,
                    ),
                    Evidence(
                        id="ev-p1-unverified",
                        paper_id="p1",
                        page=None,
                        quote="Unverified limitation quote that must be ignored.",
                        verified=False,
                    ),
                ],
            ),
            future_work=Field(
                value="High latency",
                evidence=[
                    Evidence(
                        id="ev-p1-lat",
                        paper_id="p1",
                        page=6,
                        quote="Retrieval latency is slow for large corpora.",
                        verified=True,
                    )
                ],
            ),
        )
    )
    db.save_extraction(
        Extraction(
            paper_id="p2",
            limitations=Field(
                value="Stale index",
                evidence=[
                    Evidence(
                        id="ev-p2-stale",
                        paper_id="p2",
                        page=4,
                        quote="Static index cannot reflect real-time knowledge.",
                        verified=True,
                    )
                ],
            ),
        )
    )
    db.save_extraction(
        Extraction(
            paper_id="p3",
            future_work=Field(
                value="Incremental index updates",
                evidence=[
                    Evidence(
                        id="ev-p3-stale",
                        paper_id="p3",
                        page=None,
                        quote="Future work should refresh the stale index incrementally.",
                        verified=True,
                    )
                ],
            ),
        )
    )
    return [p1, p2, p3]


def test_directions_clustering_ranking_rejects_unknown_ids_and_exports_md(tmp_path: Path) -> None:
    db = Database(tmp_path / "directions.db")
    papers = _seed_papers_with_limitations(db)
    embedder = _TopicClusterEmbedder()

    # Only verified quotes are collected (ev-p1-unverified is excluded).
    passages = collect_verified_passages(papers, db)
    assert {p.evidence.id for p in passages} == {
        "ev-p1-stale",
        "ev-p2-stale",
        "ev-p3-stale",
        "ev-p1-lat",
    }

    # Cluster 1 has 3 stale-index passages (3 papers); Cluster 2 has 1 latency passage (1 paper).
    fake = FakeClient(
        responses=[
            DirectionSchema(
                title="Incremental Index Updating",
                why_it_matters="Three papers note static indexes become stale.",
                first_experiment="Benchmark streaming FAISS updates on daily news.",
                evidence_ids=["ev-p1-stale", "ev-p2-stale", "ev-p3-stale", "fake-unknown-id"],
            ),
            DirectionSchema(
                title="Low-Latency Index Compression",
                why_it_matters="Retrieval latency slows down interactive QA.",
                first_experiment="Compare IVF-PQ vs HNSW recall-latency curves.",
                evidence_ids=["ev-p1-lat"],
            ),
        ],
        db=db,
    )

    ranked = generate_directions(papers, db, llm_client=fake, embedder=embedder)
    assert len(ranked) == 2

    # Ranked by number of papers: 3 papers first, 1 paper second.
    assert ranked[0].direction.title == "Incremental Index Updating"
    assert ranked[0].paper_count == 3
    assert ranked[0].direction.evidence_ids == ["ev-p1-stale", "ev-p2-stale", "ev-p3-stale"]
    assert all(p.evidence.verified for p in ranked[0].passages)

    assert ranked[1].direction.title == "Low-Latency Index Compression"
    assert ranked[1].paper_count == 1

    # Saved to SQLite.
    assert len(db.list_directions()) == 2

    # Markdown export contains notice, titles, and real passages with pages.
    md = export_directions_markdown(ranked, section_label="Both")
    assert DIRECTIONS_NOTICE in md
    assert "Incremental Index Updating" in md
    assert "page 5" in md
    assert "The vector index becomes stale when documents update." in md


def test_directions_rejects_suggestion_with_no_valid_evidence(tmp_path: Path) -> None:
    db = Database(tmp_path / "dir_reject.db")
    papers = _seed_papers_with_limitations(db)
    embedder = _TopicClusterEmbedder()

    fake = FakeClient(
        responses=[
            DirectionSchema(
                title="Hallucinated Direction",
                why_it_matters="No real evidence.",
                first_experiment="None.",
                evidence_ids=["does-not-exist"],
            ),
            DirectionSchema(
                title="Empty Evidence Direction",
                why_it_matters="Also no evidence.",
                first_experiment="None.",
                evidence_ids=[],
            ),
        ],
        db=db,
    )

    ranked = generate_directions(papers, db, llm_client=fake, embedder=embedder)
    assert ranked == []
    assert db.list_directions() == []


def test_directions_ui_notice_passages_and_section_switch_clears_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "ui_dir.db"
    temp_env = tmp_path / ".env"
    temp_env.write_text(
        f"GEMINI_API_KEY=fake-key\nDB_PATH={db_path}\nDATA_DIR={tmp_path}\n",
        encoding="utf-8",
    )

    from src.core import config as config_mod
    from src.services import directions as dir_mod

    real_load_settings = config_mod.load_settings
    monkeypatch.setattr(
        config_mod,
        "load_settings",
        lambda *a, **kw: real_load_settings(env_path=temp_env),
    )

    db = Database(db_path)
    _seed_papers_with_limitations(db)

    monkeypatch.setattr(
        dir_mod,
        "SentenceTransformerEmbedder",
        lambda *a, **kw: _TopicClusterEmbedder(),
    )
    monkeypatch.setattr(
        dir_mod,
        "GeminiClient",
        lambda **kwargs: FakeClient(
            responses=[
                DirectionSchema(
                    title="Incremental Index Updating",
                    why_it_matters="Static indexes become stale.",
                    first_experiment="Benchmark streaming FAISS updates.",
                    evidence_ids=["ev-p1-stale", "ev-p2-stale", "ev-p3-stale"],
                ),
                DirectionSchema(
                    title="Latency Reduction",
                    why_it_matters="Slow retrieval.",
                    first_experiment="Benchmark HNSW.",
                    evidence_ids=["ev-p1-lat"],
                ),
            ],
            db=kwargs.get("db"),
        ),
    )

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.sidebar.radio[0].set_value("Directions").run()
    assert not at.exception

    # Notice is displayed at the top.
    assert any(DIRECTIONS_NOTICE in info.value for info in at.info)

    switch = [r for r in at.radio if r.key == "directions_section_switch"][0]
    switch.set_value("Both").run()
    assert not at.exception

    gen_btn = [b for b in at.button if b.label == "Generate directions"][0]
    gen_btn.click().run()
    assert not at.exception
    assert any("Incremental Index Updating" in s.value for s in at.subheader)
    assert any("The vector index becomes stale when documents update." in m.value for m in at.markdown)

    # Switching section clears old directions.
    switch2 = [r for r in at.radio if r.key == "directions_section_switch"][0]
    switch2.set_value("My uploads").run()
    assert not at.exception
    assert "directions_results" not in at.session_state
