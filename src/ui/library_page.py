# Streamlit Library page for viewing saved papers, removing entries, and selecting up to 20 for analysis.

from __future__ import annotations

import streamlit as st

from src.core.models import MISSING_FIELD_VALUE, Paper
from src.services.library import LibraryService, SelectionLimitError


def _handle_selection_change(library: LibraryService, paper_id: str, widget_key: str) -> None:
    desired = bool(st.session_state.get(widget_key, False))
    try:
        library.toggle_selection(paper_id, desired)
        st.session_state.pop("library_error", None)
    except (SelectionLimitError, ValueError) as exc:
        st.session_state[widget_key] = False
        st.session_state["library_error"] = str(exc)


def _render_library_card(paper: Paper, library: LibraryService, selected_ids: set[str]) -> None:
    select_key = f"lib_select_{paper.id}"
    # Sync directly from SQLite so selections always reflect persisted state across restarts and pages.
    st.session_state[select_key] = paper.id in selected_ids

    with st.container(border=True):
        left, right = st.columns([4, 1.4])
        with left:
            st.subheader(paper.title)
            authors_label = ", ".join(paper.authors) if paper.authors else MISSING_FIELD_VALUE
            year_label = str(paper.year) if paper.year is not None else MISSING_FIELD_VALUE
            sources_label = ", ".join(paper.sources) if paper.sources else MISSING_FIELD_VALUE
            st.caption(
                f"Authors: {authors_label}  |  "
                f"Year: {year_label}  |  "
                f"Sources: {sources_label}"
            )
            st.write(f"**Text status:** `{paper.text_status}`")
            meta_parts: list[str] = []
            if paper.doi:
                meta_parts.append(f"DOI: {paper.doi}")
            if paper.arxiv_id:
                meta_parts.append(f"arXiv: {paper.arxiv_id}")
            if meta_parts:
                st.caption("  |  ".join(meta_parts))

        with right:
            st.checkbox(
                "Select for analysis",
                key=select_key,
                on_change=_handle_selection_change,
                args=(library, paper.id, select_key),
            )
            if st.button("Remove", key=f"lib_remove_{paper.id}", use_container_width=True):
                library.remove_paper(paper.id)
                st.session_state.pop(select_key, None)
                st.session_state.pop("library_error", None)
                st.rerun()


def render_library_page(library: LibraryService) -> None:
    """Render saved papers with text_status, remove controls, and SQLite-backed selection."""
    st.header("Library")
    st.caption(
        f"Saved papers are stored in SQLite. Select up to **{library.max_selected}** papers "
        "for analysis; selections are shared across all pages and survive restarts."
    )

    err_msg = st.session_state.pop("library_error", None)
    if err_msg:
        st.error(err_msg)

    papers = library.list_papers()
    selected_ids = set(library.get_selected_ids())

    col_saved, col_selected = st.columns(2)
    col_saved.metric("Saved Papers", len(papers))
    col_selected.metric("Selected for Analysis", f"{len(selected_ids)} / {library.max_selected}")

    if not papers:
        st.info("Your library is empty. Use **Search** to find papers and click **Add to library**.")
        return

    for paper in papers:
        _render_library_card(paper, library, selected_ids)
