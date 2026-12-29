# Streamlit 'Find online' page for querying academic APIs and adding papers to the online section.

from __future__ import annotations

from urllib.parse import urlparse

import streamlit as st

from src.core.config import Settings
from src.core.models import MISSING_FIELD_VALUE, Paper
from src.services.library import LibraryService
from src.services.search import SearchResult


def _is_safe_http_url(url: str | None) -> bool:
    if not url:
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _format_authors(authors: list[str]) -> str:
    if not authors:
        return MISSING_FIELD_VALUE
    return ", ".join(authors)


def _render_result_card(paper: Paper, library: LibraryService, saved_ids: set[str], idx: int) -> None:
    with st.container(border=True):
        top_left, top_right = st.columns([4, 1])
        with top_left:
            st.subheader(paper.title)
            year_label = str(paper.year) if paper.year is not None else MISSING_FIELD_VALUE
            sources_label = ", ".join(paper.sources) if paper.sources else MISSING_FIELD_VALUE
            st.caption(
                f"Authors: {_format_authors(paper.authors)}  |  "
                f"Year: {year_label}  |  "
                f"Sources: {sources_label}"
            )
            meta_parts: list[str] = []
            if paper.doi:
                meta_parts.append(f"DOI: {paper.doi}")
            if paper.arxiv_id:
                meta_parts.append(f"arXiv: {paper.arxiv_id}")
            if meta_parts:
                st.caption("  |  ".join(meta_parts))

        with top_right:
            already_saved = paper.id in saved_ids
            if already_saved:
                st.button(
                    "In library",
                    key=f"add_paper_{idx}_{paper.id}",
                    disabled=True,
                    width="stretch",
                )
            elif st.button(
                "Add to library",
                key=f"add_paper_{idx}_{paper.id}",
                type="primary",
                width="stretch",
            ):
                online_paper = paper.model_copy(update={"origin": "online"})
                library.add_paper(online_paper)
                st.success("Added to Online papers.")
                st.rerun()

        abstract_text = paper.abstract if paper.abstract else MISSING_FIELD_VALUE
        with st.expander("Abstract", expanded=False):
            st.write(abstract_text)

        if _is_safe_http_url(paper.pdf_url):
            st.link_button("Open PDF", str(paper.pdf_url))
        else:
            st.caption(f"PDF link: {MISSING_FIELD_VALUE}")


def render_search_page(library: LibraryService, settings: Settings) -> None:
    """Render the Find online paper search screen and save selected results to SQLite."""
    st.header("Find online")
    st.caption(
        "Searches OpenAlex, Semantic Scholar, and arXiv, merges duplicates, and adds results "
        "to your **Online papers** section (`origin='online'`)."
    )

    pending_q = st.session_state.pop("pending_search_query", None)
    if pending_q:
        st.session_state["last_search_query"] = pending_q
        limit_val = int(st.session_state.get("last_search_limit", 10))
        with st.spinner("Searching OpenAlex, Semantic Scholar, and arXiv..."):
            st.session_state["last_search_result"] = library.search_online(
                pending_q,
                limit=limit_val,
                settings=settings,
            )

    with st.form("search_papers_form"):
        col_query, col_limit, col_btn = st.columns([5, 1.5, 1.2])
        with col_query:
            query = st.text_input(
                "Topic or keywords",
                value=st.session_state.get("last_search_query", ""),
                placeholder="e.g. retrieval augmented generation",
            )
        with col_limit:
            result_count = st.number_input(
                "Results per source",
                min_value=1,
                max_value=50,
                value=int(st.session_state.get("last_search_limit", 10)),
                step=1,
            )
        with col_btn:
            st.write("")
            st.write("")
            submitted = st.form_submit_button("Search", type="primary", width="stretch")

    if submitted:
        cleaned_query = query.strip()
        if not cleaned_query:
            st.warning("Enter a topic or keywords before searching.")
        else:
            with st.spinner("Searching OpenAlex, Semantic Scholar, and arXiv..."):
                result = library.search_online(
                    cleaned_query,
                    limit=int(result_count),
                    settings=settings,
                )
            st.session_state["last_search_query"] = cleaned_query
            st.session_state["last_search_limit"] = int(result_count)
            st.session_state["last_search_result"] = result

    raw_result = st.session_state.get("last_search_result")
    if raw_result is None:
        st.info("Enter a topic above and click **Search** to find papers.")
        return

    result: SearchResult = raw_result
    for source_name, err_message in result.errors.items():
        if (
            source_name == "semantic_scholar"
            and "429" in err_message
            and not settings.semantic_scholar_api_key
        ):
            st.warning(
                "Source notice — **semantic_scholar**: Rate-limited on the shared public pool (HTTP 429). "
                "Add `SEMANTIC_SCHOLAR_API_KEY` in `.env` for dedicated access; results from other sources are shown below."
            )
        else:
            st.warning(f"Source failed — **{source_name}**: {err_message}")

    last_query = st.session_state.get("last_search_query", "")
    if not result.papers:
        st.info(f"No papers found for **{last_query}**.")
        return

    st.write(f"Showing **{len(result.papers)}** merged paper(s) for **{last_query}**.")
    saved_ids = library.saved_paper_ids()
    for idx, paper in enumerate(result.papers):
        _render_result_card(paper, library, saved_ids, idx)
