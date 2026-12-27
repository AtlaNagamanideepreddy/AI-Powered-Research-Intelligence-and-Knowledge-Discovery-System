# Streamlit Graph page rendering the interactive PyVis knowledge graph, filters, evidence panel, shared entities, and CSV export.

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import streamlit as st
import streamlit.components.v1 as components

from src.services.graph import (
    DEFAULT_ALIASES_PATH,
    NODE_COLORS,
    NODE_TYPES,
    build_knowledge_graph,
    build_paper_relationships_dataframe,
    build_shared_entities_dataframe,
    export_graph_csv,
    extract_edge_records,
    filter_graph,
    get_edge_evidence,
    load_aliases,
    render_pyvis_html,
    save_aliases,
)
from src.services.library import LibraryService, SECTION_BOTH
from src.ui.section_switch import SECTION_LABELS, render_section_switch


def render_graph_page(
    library: LibraryService,
    *,
    aliases_path: Optional[Path] = None,
) -> None:
    """Render the interactive content-based Knowledge Graph page."""
    target_aliases = Path(aliases_path) if aliases_path is not None else DEFAULT_ALIASES_PATH

    st.header("Knowledge Graph")
    active_section = render_section_switch(key_prefix="graph")
    st.caption(
        f"Content-based graph connecting selected papers from **{SECTION_LABELS[active_section]}** "
        "with authors, topics, methods, and datasets."
    )

    selected_papers = library.get_selected_papers(section=active_section)
    if not selected_papers:
        st.info(
            f"No papers selected in **{SECTION_LABELS[active_section]}**. "
            "Go to **Library** to select papers first."
        )
        return

    if active_section == SECTION_BOTH and len(selected_papers) > library.max_selected:
        st.error(
            f"Combined selection has {len(selected_papers)} papers (max {library.max_selected}). "
            "Unselect some papers in **Library** before building the graph."
        )
        return

    if active_section == SECTION_BOTH:
        dups = library.find_title_duplicates(selected_only=True)
        if dups:
            st.warning(
                f"Found **{len(dups)}** matching title(s) between uploaded and online selected papers. "
                "You can keep one copy in **Library**."
            )

    aliases = load_aliases(target_aliases)
    full_graph = build_knowledge_graph(selected_papers, library.db, aliases=aliases)

    # Legend
    legend_cols = st.columns(len(NODE_TYPES))
    for col, ntype in zip(legend_cols, NODE_TYPES):
        color = NODE_COLORS[ntype]
        col.markdown(
            f"<span style='display:inline-block;width:12px;height:12px;"
            f"background:{color};border-radius:50%;margin-right:6px;'></span>**{ntype}**",
            unsafe_allow_html=True,
        )

    col_filter, col_search = st.columns([2, 1.5])
    with col_filter:
        selected_types = st.multiselect(
            "Filter node types (Paper is always kept)",
            options=[t for t in NODE_TYPES if t != "Paper"],
            default=[t for t in NODE_TYPES if t != "Paper"],
            key=f"graph_types_{active_section}",
        )
    with col_search:
        search_query = st.text_input(
            "Search node",
            placeholder="e.g. Natural Questions or RAG",
            key=f"graph_search_{active_section}",
        )

    filtered = filter_graph(
        full_graph,
        allowed_node_types=["Paper", *selected_types],
        search_query=search_query,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Nodes", filtered.number_of_nodes())
    m2.metric("Edges", filtered.number_of_edges())
    with m3:
        st.download_button(
            "Export Graph CSV",
            data=export_graph_csv(filtered),
            file_name=f"knowledge_graph_{active_section}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if filtered.number_of_nodes() == 0:
        st.info("No nodes match the current filter/search.")
    else:
        html = render_pyvis_html(filtered, height="600px")
        components.html(html, height=620, scrolling=True)

    st.divider()
    st.subheader("How Papers Are Related")
    rel_df = build_paper_relationships_dataframe(filtered)
    if rel_df.empty:
        st.info("No shared methods, datasets, authors, or topics connect two papers in this view yet.")
    else:
        st.dataframe(rel_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Shared Methods and Datasets")
    shared_df = build_shared_entities_dataframe(full_graph)
    if shared_df.empty:
        st.info("No methods or datasets are shared across 2 or more selected papers yet.")
    else:
        st.dataframe(shared_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Edge Evidence Details")
    edge_records = [
        rec
        for rec in extract_edge_records(filtered)
        if rec.relation in {"uses_method", "uses_dataset"}
    ]
    if not edge_records:
        st.caption("No method or dataset edges in the current view.")
    else:
        selected_idx = st.selectbox(
            "Inspect method/dataset edge",
            options=list(range(len(edge_records))),
            format_func=lambda idx: (
                f"{edge_records[idx].paper_title} —[{edge_records[idx].relation}]→ "
                f"{edge_records[idx].target_label}"
                + (" [unverified]" if edge_records[idx].unverified else " [verified]")
            ),
            key=f"graph_edge_select_{active_section}",
        )
        edge = edge_records[selected_idx]
        if edge.unverified:
            st.warning("This edge has no verified supporting quote (`unverified`).")
        evidences = get_edge_evidence(edge, library.db)
        if evidences:
            for ev in evidences:
                page_txt = (
                    f"page {ev.page}"
                    if ev.page is not None
                    else (ev.source_label or "page unknown")
                )
                badge = "Verified" if ev.verified else "Unverified"
                st.markdown(f"- [{badge} | {page_txt}] \"{ev.quote}\"")
        else:
            st.caption("No evidence quotes linked to this edge.")

    with st.expander("Edit Entity Aliases (aliases.json)", expanded=False):
        raw_aliases = st.text_area(
            "Aliases JSON",
            value=json.dumps(aliases, indent=2),
            height=220,
            key="graph_aliases_editor",
        )
        if st.button("Save aliases.json", key="btn_save_aliases"):
            try:
                parsed = json.loads(raw_aliases)
                save_aliases(parsed, target_aliases)
                st.success("Saved aliases.json.")
                st.rerun()
            except Exception as exc:
                st.error(f"Invalid aliases JSON: {exc}")
