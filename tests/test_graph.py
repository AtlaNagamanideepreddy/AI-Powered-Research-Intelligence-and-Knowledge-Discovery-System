# Tests for knowledge graph construction, alias normalization, evidence/unverified edges, PyVis HTML, CSV export, and Graph UI.

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.core.db import Database
from src.core.models import Evidence, Extraction, Field, Paper
from src.services.graph import (
    build_knowledge_graph,
    build_paper_relationships_dataframe,
    build_shared_entities_dataframe,
    export_graph_csv,
    extract_edge_records,
    filter_graph,
    load_aliases,
    render_pyvis_html,
    save_aliases,
)
from src.services.library import LibraryService, SECTION_ONLINE, SECTION_UPLOAD

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def _seed_two_papers_shared_dataset(db: Database) -> tuple[Paper, Paper]:
    service = LibraryService(db)
    p1 = Paper(
        id="p1",
        title="Paper One on RAG",
        authors=["Alice Smith"],
        topics=["Information Retrieval"],
        origin="upload",
        text_status="full_text",
    )
    p2 = Paper(
        id="p2",
        title="Paper Two on Dense Retrieval",
        authors=["Bob Jones", "Alice Smith"],
        topics=["Natural Language Processing"],
        origin="online",
        text_status="full_text",
    )
    service.add_paper(p1)
    service.add_paper(p2)
    service.select_paper("p1", section=SECTION_UPLOAD)
    service.select_paper("p2", section=SECTION_ONLINE)

    db.save_extraction(
        Extraction(
            paper_id="p1",
            method=Field(
                value="RAG",
                evidence=[
                    Evidence(
                        id="ev-p1-m",
                        paper_id="p1",
                        page=1,
                        quote="We use RAG.",
                        verified=True,
                    )
                ],
                unverified=False,
            ),
            dataset=Field(
                value="NQ",
                evidence=[
                    Evidence(
                        id="ev-p1-d",
                        paper_id="p1",
                        page=2,
                        quote="Evaluated on NQ.",
                        verified=True,
                    )
                ],
                unverified=False,
            ),
            method_names=["rag"],
            dataset_names=["NQ"],
        )
    )
    db.save_extraction(
        Extraction(
            paper_id="p2",
            method=Field(
                value="DPR",
                evidence=[],
                unverified=True,
            ),
            dataset=Field(
                value="Natural Questions",
                evidence=[
                    Evidence(
                        id="ev-p2-d",
                        paper_id="p2",
                        page=3,
                        quote="Trained on Natural Questions.",
                        verified=True,
                    )
                ],
                unverified=False,
            ),
            method_names=["DPR"],
            dataset_names=["natural-questions"],
        )
    )
    return p1, p2


def test_two_papers_using_one_dataset_connect_to_one_node_and_aliases(tmp_path: Path) -> None:
    db = Database(tmp_path / "graph.db")
    _seed_two_papers_shared_dataset(db)

    aliases_file = tmp_path / "aliases.json"
    aliases = load_aliases(aliases_file)
    assert aliases_file.exists()

    # Add a custom alias and reload.
    aliases["methods"]["dpr"] = "Dense Passage Retrieval"
    save_aliases(aliases, aliases_file)
    reloaded_aliases = load_aliases(aliases_file)

    papers = LibraryService(db).get_selected_papers("both")
    g = build_knowledge_graph(papers, db, aliases=reloaded_aliases)

    # Both papers use NQ / natural-questions -> must map to one Dataset node "Natural Questions".
    dataset_nodes = [
        (n, d) for n, d in g.nodes(data=True) if d.get("node_type") == "Dataset"
    ]
    assert len(dataset_nodes) == 1
    ds_node_id, ds_data = dataset_nodes[0]
    assert ds_data["label"] == "Natural Questions"
    assert set(g.predecessors(ds_node_id)) == {"Paper:p1", "Paper:p2"}

    # Check edge relations, evidence IDs, and unverified marking.
    edges = extract_edge_records(g)
    p1_ds = [e for e in edges if e.paper_id == "p1" and e.relation == "uses_dataset"][0]
    assert p1_ds.evidence_ids == ["ev-p1-d"]
    assert p1_ds.unverified is False

    p2_m = [e for e in edges if e.paper_id == "p2" and e.relation == "uses_method"][0]
    assert p2_m.target_label == "Dense Passage Retrieval"
    assert p2_m.evidence_ids == []
    assert p2_m.unverified is True

    # Shared entities table includes Natural Questions (2 papers) and not DPR/RAG (1 paper each).
    shared_df = build_shared_entities_dataframe(g)
    assert len(shared_df) == 1
    assert shared_df.loc[0, "Name"] == "Natural Questions"
    assert shared_df.loc[0, "Paper Count"] == 2

    # How Papers Are Related table explains the shared dataset and shared author.
    rel_df = build_paper_relationships_dataframe(g)
    assert len(rel_df) == 2
    assert any(
        "Both papers evaluate on the 'Natural Questions' dataset" in h
        for h in rel_df["How They Relate"]
    )
    assert any(
        "Both papers share author 'Alice Smith'" in h
        for h in rel_df["How They Relate"]
    )

    # Filtering & search.
    sub_ds = filter_graph(g, allowed_node_types=["Dataset"], search_query="Natural")
    assert ds_node_id in sub_ds.nodes
    assert all(
        d.get("node_type") in {"Paper", "Dataset"} for _, d in sub_ds.nodes(data=True)
    )

    # PyVis HTML generation & CSV export.
    html = render_pyvis_html(g)
    assert "Natural Questions" in html
    assert "vis-network" in html or "Network" in html

    csv_text = export_graph_csv(g)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert any(r["relation"] == "uses_dataset" and r["target_label"] == "Natural Questions" for r in rows)
    assert any(r["relation"] == "uses_method" and r["unverified"] == "True" for r in rows)


def test_graph_ui_renders_shared_table_and_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "ui_graph.db"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    db = Database(db_path)
    _seed_two_papers_shared_dataset(db)

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.sidebar.radio[0].set_value("Graph").run()
    assert not at.exception

    switch = [r for r in at.radio if r.key == "graph_section_switch"][0]
    switch.set_value("Both").run()
    assert not at.exception

    # How Papers Are Related + Shared Methods and Datasets tables both render.
    assert len(at.dataframe) == 2
    assert "Natural Questions" in at.dataframe[0].value["Shared Entity"].tolist()
    assert "Natural Questions" in at.dataframe[1].value["Name"].tolist()
