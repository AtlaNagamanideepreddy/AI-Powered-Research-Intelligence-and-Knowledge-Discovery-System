# Streamlit Home dashboard matching the dark-navy Research AI template using real SQLite metrics.

from __future__ import annotations

import streamlit as st

from src.services.graph import build_knowledge_graph
from src.services.library import LibraryService


def _navigate_to(page_name: str) -> None:
    st.session_state["active_page"] = page_name


def render_home_page(library: LibraryService) -> None:
    """Render the Home dashboard with search bar, hero banner, real stats, quick actions, and previews."""
    papers = library.list_papers()
    extracted_count = sum(1 for p in papers if library.db.get_extraction(p.id) is not None)
    directions = library.db.list_directions()
    graph = build_knowledge_graph(papers, library.db) if papers else None
    graph_nodes = graph.number_of_nodes() if graph is not None else 0
    graph_edges = graph.number_of_edges() if graph is not None else 0

    # Top global search bar
    with st.form("home_top_search_form", clear_on_submit=False):
        col_s, col_go = st.columns([5.5, 1.2])
        with col_s:
            top_query = st.text_input(
                "Global Search",
                placeholder="Search research papers, topics, or authors...",
                label_visibility="collapsed",
                key="home_global_search_input",
            )
        with col_go:
            go_search = st.form_submit_button("Search", type="primary", use_container_width=True)

    if go_search and top_query.strip():
        st.session_state["last_search_query"] = top_query.strip()
        st.session_state["active_page"] = "Find online"
        st.rerun()

    # Hero banner
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-pill">Your AI Research Companion</div>
            <div class="hero-title">
                AI-Powered <span class="hero-gradient">Research Intelligence</span><br>
                and <span class="hero-gradient">Knowledge Discovery</span> System
            </div>
            <div class="hero-subtitle">
                Go beyond summaries. Discover deeper insights, find evidence-linked research directions,
                and explore connections across multiple research papers with verified page citations.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Start Exploring →", type="primary", key="home_start_exploring"):
        _navigate_to("Find online")
        st.rerun()

    # 4 Real Metric Cards (never invented numbers)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Research Papers", len(papers))
    m2.metric("Knowledge Nodes", graph_nodes)
    m3.metric("Research Directions", len(directions))
    m4.metric("Extracted Papers", extracted_count)

    # Quick Actions Row
    st.subheader("Quick Actions")
    qa_cols = st.columns(6)
    quick_actions = [
        ("Upload Papers\n(PDF)", "My uploads", "qa_act_upload"),
        ("Find Online\n(Search)", "Find online", "qa_act_online"),
        ("Open Library\n(Collection)", "Library", "qa_act_library"),
        ("Compare Papers\n(Table)", "Compare", "qa_act_compare"),
        ("Ask AI\n(Cited QA)", "Ask", "qa_act_ask"),
        ("Knowledge Graph\n(Explore)", "Graph", "qa_act_graph"),
    ]
    for col, (label, target, key) in zip(qa_cols, quick_actions):
        with col:
            if st.button(label, key=key, use_container_width=True):
                _navigate_to(target)
                st.rerun()

    st.write("")

    # 3-Column Preview Cards: Recent Papers | Knowledge Graph | Research Insights
    col_recent, col_graph, col_insights = st.columns([1.2, 1.1, 1.1])

    with col_recent:
        with st.container(border=True):
            h_l, h_r = st.columns([2.2, 1])
            h_l.subheader("Recent Papers")
            with h_r:
                if st.button("View All →", key="home_view_papers", use_container_width=True):
                    _navigate_to("Library")
                    st.rerun()

            if not papers:
                st.info("No papers saved yet. Upload a PDF or search online.")
            else:
                for p in list(reversed(papers))[:4]:
                    year_txt = str(p.year) if p.year is not None else "n.d."
                    st.markdown(f"**{p.title}**")
                    st.caption(f"Origin: `{p.origin}` · {year_txt} · `{p.text_status}`")

    with col_graph:
        with st.container(border=True):
            st.subheader("Knowledge Graph")
            st.caption("Content-based network of Papers, Authors, Topics, Methods, and Datasets.")
            g1, g2 = st.columns(2)
            g1.metric("Nodes", graph_nodes)
            g2.metric("Edges", graph_edges)
            if st.button("Explore Graph →", type="primary", key="home_explore_graph", use_container_width=True):
                _navigate_to("Graph")
                st.rerun()

    with col_insights:
        with st.container(border=True):
            i_l, i_r = st.columns([2.2, 1])
            i_l.subheader("Research Insights")
            with i_r:
                if st.button("View All →", key="home_view_dirs", use_container_width=True):
                    _navigate_to("Directions")
                    st.rerun()

            st.write(f"- **{len(papers)}** paper(s) in library")
            st.write(f"- **{extracted_count}** paper(s) extracted")
            st.write(f"- **{len(directions)}** research direction(s) saved")
            if directions:
                st.info(f"**Latest Direction:** {directions[-1].title}")
            else:
                st.info("Select papers in Library and generate Research Directions.")

    # Bottom AI Research Assistant Bar
    st.write("")
    with st.container(border=True):
        st.markdown("**AI Research Assistant** — Ask anything about your selected papers with `[paper, page]` citations")
        with st.form("home_assistant_form"):
            a_col, b_col = st.columns([5.5, 1.2])
            with a_col:
                quick_q = st.text_input(
                    "Quick question",
                    placeholder="e.g. What datasets and methods are used across the selected papers?",
                    label_visibility="collapsed",
                    key="home_quick_q_input",
                )
            with b_col:
                ask_go = st.form_submit_button("Ask →", type="primary", use_container_width=True)
        if ask_go and quick_q.strip():
            active_sec = st.session_state.get("active_section", "online")
            st.session_state[f"qa_question_input_{active_sec}"] = quick_q.strip()
            st.session_state["active_page"] = "Ask"
            st.rerun()
