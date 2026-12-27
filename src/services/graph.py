# Knowledge graph service building a NetworkX graph of papers, authors, topics, methods, and datasets with aliases, evidence, and PyVis HTML.

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import networkx as nx
import pandas as pd
from pydantic import BaseModel, Field as PydanticField
from pyvis.network import Network

from src.core.db import Database
from src.core.models import Evidence, Extraction, Paper

NODE_TYPES: tuple[str, ...] = ("Paper", "Author", "Topic", "Method", "Dataset")
EDGE_TYPES: tuple[str, ...] = ("written_by", "about", "uses_method", "uses_dataset")

NODE_COLORS: dict[str, str] = {
    "Paper": "#2563EB",    # blue
    "Author": "#059669",   # green
    "Topic": "#7C3AED",    # purple
    "Method": "#D97706",   # amber
    "Dataset": "#DC2626",  # red
}

DEFAULT_ALIASES: dict[str, dict[str, str]] = {
    "methods": {
        "rag": "Retrieval-Augmented Generation",
        "retrieval augmented generation": "Retrieval-Augmented Generation",
        "dpr": "Dense Passage Retrieval",
        "bm25": "BM25",
    },
    "datasets": {
        "nq": "Natural Questions",
        "natural questions": "Natural Questions",
        "trivia qa": "TriviaQA",
        "triviaqa": "TriviaQA",
        "hotpot qa": "HotpotQA",
        "hotpotqa": "HotpotQA",
    },
    "topics": {},
    "authors": {},
}

DEFAULT_ALIASES_PATH = Path("data/aliases.json")


class GraphEdgeRecord(BaseModel):
    """Serializable edge record including relation, evidence IDs, and verification status."""

    source: str
    target: str
    relation: str
    paper_id: str
    paper_title: str
    source_label: str
    target_label: str
    evidence_ids: list[str] = PydanticField(default_factory=list)
    unverified: bool = False


def normalize_entity_name(raw_name: str) -> str:
    """Normalize an entity name for matching against aliases and deduplicating nodes."""
    cleaned = re.sub(r"[_/\-]+", " ", str(raw_name or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def load_aliases(aliases_path: Union[Path, str] = DEFAULT_ALIASES_PATH) -> dict[str, dict[str, str]]:
    """Load editable aliases.json, creating defaults if missing."""
    path = Path(aliases_path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(DEFAULT_ALIASES, indent=2), encoding="utf-8")
        return {k: dict(v) for k, v in DEFAULT_ALIASES.items()}

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("aliases.json must contain a JSON object.")

    normalized_map: dict[str, dict[str, str]] = {
        "methods": {},
        "datasets": {},
        "topics": {},
        "authors": {},
    }
    for category in normalized_map:
        section = raw.get(category) or {}
        if isinstance(section, dict):
            for alias_key, canonical_val in section.items():
                norm_k = normalize_entity_name(str(alias_key))
                canon = str(canonical_val).strip()
                if norm_k and canon:
                    normalized_map[category][norm_k] = canon
    return normalized_map


def save_aliases(
    aliases: Mapping[str, Mapping[str, str]],
    aliases_path: Union[Path, str] = DEFAULT_ALIASES_PATH,
) -> None:
    """Persist edited aliases to aliases.json."""
    path = Path(aliases_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        category: dict(aliases.get(category, {}))
        for category in ("methods", "datasets", "topics", "authors")
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def resolve_canonical_name(
    raw_name: str,
    category: str,
    aliases: Mapping[str, Mapping[str, str]],
) -> Optional[str]:
    """Resolve an entity name to its canonical display name using aliases and normalization."""
    cleaned = re.sub(r"\s+", " ", str(raw_name or "")).strip()
    if not cleaned:
        return None
    norm = normalize_entity_name(cleaned)
    cat_aliases = aliases.get(category, {})
    for alias_key, canonical in cat_aliases.items():
        if normalize_entity_name(alias_key) == norm:
            return canonical
    return cleaned


def _node_id(node_type: str, canonical_name: str) -> str:
    if node_type == "Paper":
        return f"Paper:{canonical_name}"
    return f"{node_type}:{normalize_entity_name(canonical_name)}"


def _split_fallback_names(raw_value: str) -> list[str]:
    if not raw_value or raw_value.strip().lower() == "not reported":
        return []
    parts = [p.strip() for p in re.split(r"[;,]", raw_value) if p.strip()]
    return parts


def build_knowledge_graph(
    papers: Sequence[Paper],
    db: Database,
    *,
    aliases: Optional[Mapping[str, Mapping[str, str]]] = None,
    aliases_path: Union[Path, str] = DEFAULT_ALIASES_PATH,
) -> nx.MultiDiGraph:
    """Build a NetworkX MultiDiGraph connecting selected papers, authors, topics, methods, and datasets."""
    active_aliases = aliases if aliases is not None else load_aliases(aliases_path)
    graph = nx.MultiDiGraph()

    for paper in papers:
        p_node = _node_id("Paper", paper.id)
        graph.add_node(
            p_node,
            label=paper.title,
            node_type="Paper",
            paper_id=paper.id,
            origin=paper.origin,
            year=paper.year,
            text_status=paper.text_status,
            color=NODE_COLORS["Paper"],
        )

        # Authors -> written_by
        for raw_author in paper.authors:
            canon_author = resolve_canonical_name(raw_author, "authors", active_aliases)
            if not canon_author:
                continue
            a_node = _node_id("Author", canon_author)
            if a_node not in graph:
                graph.add_node(
                    a_node,
                    label=canon_author,
                    node_type="Author",
                    color=NODE_COLORS["Author"],
                )
            graph.add_edge(
                p_node,
                a_node,
                relation="written_by",
                paper_id=paper.id,
                paper_title=paper.title,
                evidence_ids=[],
                unverified=False,
            )

        # Topics -> about
        for raw_topic in paper.topics:
            canon_topic = resolve_canonical_name(raw_topic, "topics", active_aliases)
            if not canon_topic:
                continue
            t_node = _node_id("Topic", canon_topic)
            if t_node not in graph:
                graph.add_node(
                    t_node,
                    label=canon_topic,
                    node_type="Topic",
                    color=NODE_COLORS["Topic"],
                )
            graph.add_edge(
                p_node,
                t_node,
                relation="about",
                paper_id=paper.id,
                paper_title=paper.title,
                evidence_ids=[],
                unverified=False,
            )

        extraction: Optional[Extraction] = db.get_extraction(paper.id)
        if extraction is None:
            continue

        # Methods -> uses_method (carry verified evidence IDs or mark unverified)
        method_ev_ids = [ev.id for ev in extraction.method.evidence if ev.verified]
        method_unverified = (not method_ev_ids) or extraction.method.unverified
        raw_methods = extraction.method_names or _split_fallback_names(extraction.method.value)
        seen_methods: set[str] = set()
        for raw_m in raw_methods:
            canon_m = resolve_canonical_name(raw_m, "methods", active_aliases)
            if not canon_m:
                continue
            m_node = _node_id("Method", canon_m)
            if m_node in seen_methods:
                continue
            seen_methods.add(m_node)
            if m_node not in graph:
                graph.add_node(
                    m_node,
                    label=canon_m,
                    node_type="Method",
                    color=NODE_COLORS["Method"],
                )
            graph.add_edge(
                p_node,
                m_node,
                relation="uses_method",
                paper_id=paper.id,
                paper_title=paper.title,
                evidence_ids=list(method_ev_ids),
                unverified=bool(method_unverified),
            )

        # Datasets -> uses_dataset (carry verified evidence IDs or mark unverified)
        dataset_ev_ids = [ev.id for ev in extraction.dataset.evidence if ev.verified]
        dataset_unverified = (not dataset_ev_ids) or extraction.dataset.unverified
        raw_datasets = extraction.dataset_names or _split_fallback_names(extraction.dataset.value)
        seen_datasets: set[str] = set()
        for raw_d in raw_datasets:
            canon_d = resolve_canonical_name(raw_d, "datasets", active_aliases)
            if not canon_d:
                continue
            d_node = _node_id("Dataset", canon_d)
            if d_node in seen_datasets:
                continue
            seen_datasets.add(d_node)
            if d_node not in graph:
                graph.add_node(
                    d_node,
                    label=canon_d,
                    node_type="Dataset",
                    color=NODE_COLORS["Dataset"],
                )
            graph.add_edge(
                p_node,
                d_node,
                relation="uses_dataset",
                paper_id=paper.id,
                paper_title=paper.title,
                evidence_ids=list(dataset_ev_ids),
                unverified=bool(dataset_unverified),
            )

    return graph


def filter_graph(
    graph: nx.MultiDiGraph,
    *,
    allowed_node_types: Optional[Sequence[str]] = None,
    search_query: str = "",
) -> nx.MultiDiGraph:
    """Return a subgraph filtered by node type and optional case-insensitive search query."""
    allowed = set(allowed_node_types or NODE_TYPES)
    allowed.add("Paper")

    query = (search_query or "").strip().lower()
    candidate_nodes = [
        n for n, data in graph.nodes(data=True) if data.get("node_type") in allowed
    ]
    sub = graph.subgraph(candidate_nodes).copy()

    if not query:
        return sub

    matched = {
        n
        for n, data in sub.nodes(data=True)
        if query in str(data.get("label", "")).lower()
        or query in str(data.get("node_type", "")).lower()
    }
    keep = set(matched)
    for n in matched:
        keep.update(sub.predecessors(n))
        keep.update(sub.successors(n))
    return sub.subgraph(keep).copy()


def extract_edge_records(graph: nx.MultiDiGraph) -> list[GraphEdgeRecord]:
    """Return all graph edges as typed GraphEdgeRecord objects."""
    records: list[GraphEdgeRecord] = []
    for u, v, data in graph.edges(data=True):
        records.append(
            GraphEdgeRecord(
                source=str(u),
                target=str(v),
                relation=str(data.get("relation", "")),
                paper_id=str(data.get("paper_id", "")),
                paper_title=str(data.get("paper_title", graph.nodes[u].get("label", u))),
                source_label=str(graph.nodes[u].get("label", u)),
                target_label=str(graph.nodes[v].get("label", v)),
                evidence_ids=list(data.get("evidence_ids") or []),
                unverified=bool(data.get("unverified", False)),
            )
        )
    return records


def build_shared_entities_dataframe(graph: nx.MultiDiGraph) -> pd.DataFrame:
    """Build a table of Method and Dataset nodes shared by 2 or more papers."""
    columns = ["Type", "Name", "Paper Count", "Papers", "Verified Edges", "Unverified Edges"]
    rows: list[dict[str, Any]] = []

    for node_id, data in graph.nodes(data=True):
        ntype = data.get("node_type")
        if ntype not in {"Method", "Dataset"}:
            continue
        in_edges = list(graph.in_edges(node_id, data=True))
        paper_titles = sorted(
            {
                str(graph.nodes[u].get("label", u))
                for u, _, _ in in_edges
                if graph.nodes[u].get("node_type") == "Paper"
            }
        )
        if len(paper_titles) < 2:
            continue
        verified_count = sum(1 for _, _, edata in in_edges if not edata.get("unverified", False))
        unverified_count = sum(1 for _, _, edata in in_edges if edata.get("unverified", False))
        rows.append(
            {
                "Type": ntype,
                "Name": data.get("label", node_id),
                "Paper Count": len(paper_titles),
                "Papers": "; ".join(paper_titles),
                "Verified Edges": verified_count,
                "Unverified Edges": unverified_count,
            }
        )

    rows.sort(key=lambda r: (-int(r["Paper Count"]), str(r["Type"]), str(r["Name"])))
    return pd.DataFrame(rows, columns=columns)


def build_paper_relationships_dataframe(graph: nx.MultiDiGraph) -> pd.DataFrame:
    """Build a plain-English table explaining how pairs of papers are related in the graph."""
    columns = ["Paper A", "Paper B", "Relation Type", "Shared Entity", "How They Relate"]
    rows: list[dict[str, Any]] = []
    seen_triples: set[tuple[str, str, str, str]] = set()

    for node_id, data in graph.nodes(data=True):
        ntype = str(data.get("node_type", ""))
        if ntype not in {"Method", "Dataset", "Author", "Topic"}:
            continue
        entity_label = str(data.get("label", node_id))
        in_edges = [
            (u, edata)
            for u, _, edata in graph.in_edges(node_id, data=True)
            if graph.nodes[u].get("node_type") == "Paper"
        ]
        # Group edge status per paper node.
        by_paper: dict[str, dict[str, Any]] = {}
        for u, edata in in_edges:
            by_paper[str(u)] = {
                "title": str(graph.nodes[u].get("label", u)),
                "unverified": bool(edata.get("unverified", False)),
            }

        paper_nodes = sorted(by_paper.keys(), key=lambda pid: by_paper[pid]["title"])
        if len(paper_nodes) < 2:
            continue

        for i in range(len(paper_nodes)):
            for j in range(i + 1, len(paper_nodes)):
                pa = by_paper[paper_nodes[i]]
                pb = by_paper[paper_nodes[j]]
                triple_key = (pa["title"], pb["title"], ntype, entity_label)
                if triple_key in seen_triples:
                    continue
                seen_triples.add(triple_key)

                if ntype == "Method":
                    how = f"Both papers use the '{entity_label}' method"
                elif ntype == "Dataset":
                    how = f"Both papers evaluate on the '{entity_label}' dataset"
                elif ntype == "Author":
                    how = f"Both papers share author '{entity_label}'"
                else:
                    how = f"Both papers cover topic '{entity_label}'"

                if ntype in {"Method", "Dataset"} and (pa["unverified"] or pb["unverified"]):
                    how += " (at least one edge is unverified)"

                rows.append(
                    {
                        "Paper A": pa["title"],
                        "Paper B": pb["title"],
                        "Relation Type": ntype,
                        "Shared Entity": entity_label,
                        "How They Relate": how,
                    }
                )

    return pd.DataFrame(rows, columns=columns)


def get_edge_evidence(
    edge: GraphEdgeRecord,
    db: Database,
) -> list[Evidence]:
    """Fetch Evidence objects attached to a method or dataset edge."""
    if not edge.evidence_ids:
        return []
    evidences: list[Evidence] = []
    for eid in edge.evidence_ids:
        ev = db.get_evidence(eid)
        if ev is not None:
            evidences.append(ev)
    return evidences


def export_graph_csv(graph: nx.MultiDiGraph) -> str:
    """Export graph edges (with paper origin, evidence IDs, and unverified flag) to CSV."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "source_type",
            "source_label",
            "origin",
            "relation",
            "target_type",
            "target_label",
            "evidence_ids",
            "unverified",
        ]
    )
    for u, v, data in graph.edges(data=True):
        u_data = graph.nodes[u]
        v_data = graph.nodes[v]
        writer.writerow(
            [
                u_data.get("node_type", ""),
                u_data.get("label", u),
                u_data.get("origin", ""),
                data.get("relation", ""),
                v_data.get("node_type", ""),
                v_data.get("label", v),
                ";".join(data.get("evidence_ids") or []),
                bool(data.get("unverified", False)),
            ]
        )
    return output.getvalue()


def render_pyvis_html(
    graph: nx.MultiDiGraph,
    *,
    height: str = "600px",
) -> str:
    """Render a NetworkX knowledge graph into dark-navy interactive PyVis HTML with clear labels."""
    net = Network(height=height, width="100%", directed=True, bgcolor="#0F1530", font_color="#F8FAFC")
    net.barnes_hut(
        gravity=-3500,
        central_gravity=0.25,
        spring_length=185,
        spring_strength=0.04,
        damping=0.5,
    )

    for node_id, data in graph.nodes(data=True):
        ntype = str(data.get("node_type", "Node"))
        label = str(data.get("label", node_id))
        short_label = label if len(label) <= 40 else label[:37] + "..."
        degree = graph.in_degree(node_id) + graph.out_degree(node_id)
        node_size = 26 if (ntype == "Paper" or degree >= 2) else 18
        title_parts = [f"Type: {ntype}", f"Name: {label}", f"Connections: {degree}"]
        if ntype == "Paper":
            title_parts.append(f"Origin: {data.get('origin', '')}")
            if data.get("year") is not None:
                title_parts.append(f"Year: {data['year']}")
        net.add_node(
            str(node_id),
            label=short_label,
            title="\n".join(title_parts),
            color=data.get("color", NODE_COLORS.get(ntype, "#6B7280")),
            shape="dot" if ntype != "Paper" else "box",
            size=node_size,
            font={"size": 16, "face": "Inter, Segoe UI, Arial, sans-serif", "color": "#F8FAFC"},
            borderWidth=2,
        )

    for u, v, data in graph.edges(data=True):
        rel = str(data.get("relation", ""))
        unverified = bool(data.get("unverified", False))
        src_name = str(graph.nodes[u].get("label", u))
        dst_name = str(graph.nodes[v].get("label", v))
        edge_title = f"{src_name} —[{rel}]→ {dst_name}"
        if unverified:
            edge_title += " (unverified)"
        net.add_edge(
            str(u),
            str(v),
            label=rel,
            title=edge_title,
            dashes=unverified,
            color="#64748B" if unverified else "#94A3B8",
            width=2.2 if not unverified else 1.4,
            font={"size": 13, "align": "middle", "color": "#E2E8F0", "strokeWidth": 3, "strokeColor": "#0F1530"},
        )

    return net.generate_html()
