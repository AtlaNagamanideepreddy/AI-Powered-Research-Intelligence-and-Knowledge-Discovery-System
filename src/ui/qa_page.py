# Streamlit Ask page for grounded question answering over selected papers with [paper, page] citations.

from __future__ import annotations

from typing import Optional

import streamlit as st

from src.core.config import Settings, load_settings
from src.core.models import PAPER_SECTIONS
from src.services.library import LibraryService, SECTION_BOTH
from src.services.qa import (
    DEFAULT_SIMILARITY_THRESHOLD,
    NOT_FOUND_MESSAGE,
    QAResult,
    answer_question,
)
from src.ui.section_switch import (
    SECTION_LABELS,
    render_scope_picker,
    render_section_switch,
)


def _go_to_library() -> None:
    st.session_state["active_page"] = "Library"


def render_qa_page(
    library: LibraryService,
    *,
    settings: Optional[Settings] = None,
) -> None:
    """Render the Ask page with section switch, threshold control, cited sentences, and source chunks."""
    active_settings = settings or load_settings()

    st.header("Ask")
    active_section = render_section_switch(key_prefix="ask")
    st.caption(
        f"Answers are grounded strictly in selected papers from **{SECTION_LABELS[active_section]}** "
        f"(max {library.max_selected} combined) with `[paper, page]` citations."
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
            "Unselect some papers in **Library** before asking questions."
        )
        return

    if active_section == SECTION_BOTH:
        dups = library.find_title_duplicates(selected_only=True)
        if dups:
            st.warning(
                f"Found **{len(dups)}** matching title(s) between uploaded and online selected papers. "
                "You can keep one copy in **Library**."
            )

    ticked_papers, ticked_sections = render_scope_picker(
        selected_papers,
        library.db,
        key_prefix="ask",
        active_section=active_section,
    )
    if not ticked_papers:
        st.warning("Tick at least one paper above to ask questions.")
        return

    unanalysed = [
        p.title for p in ticked_papers if not library.get_chunks(p.id)
    ]
    if unanalysed:
        col_warn, col_nav = st.columns([4, 1.3])
        with col_warn:
            st.warning(
                f"{len(unanalysed)} ticked paper(s) have no extracted text/chunks yet "
                f"({', '.join(unanalysed)}). Click **Analyse selected** in **Library** first."
            )
        with col_nav:
            st.button(
                "Go to Library →",
                key=f"ask_goto_lib_{active_section}",
                on_click=_go_to_library,
                width="stretch",
            )

    pending_q = st.session_state.pop("pending_qa_question", None)
    if pending_q:
        st.session_state[f"qa_question_input_{active_section}"] = pending_q

    with st.form("ask_question_form"):
        question = st.text_input(
            "Ask a question about the selected papers",
            placeholder="e.g. What datasets and metrics were used to evaluate RAG?",
            key=f"qa_question_input_{active_section}",
        )
        threshold = st.slider(
            "Minimum similarity threshold",
            min_value=0.0,
            max_value=0.9,
            value=DEFAULT_SIMILARITY_THRESHOLD,
            step=0.05,
            key=f"qa_threshold_{active_section}",
        )
        submitted = st.form_submit_button("Ask", type="primary")

    if submitted:
        if not question.strip():
            st.warning("Enter a question before submitting.")
        elif not ticked_sections:
            st.warning("Tick at least one section above to search.")
        elif not active_settings.gemini_api_key:
            st.error("Missing GEMINI_API_KEY in .env. Add your Gemini key to ask questions.")
        else:
            with st.spinner("Retrieving relevant chunks and generating cited answer..."):
                try:
                    sections_arg = (
                        None
                        if set(ticked_sections) == set(PAPER_SECTIONS)
                        else ticked_sections
                    )
                    qa_res = answer_question(
                        question,
                        ticked_papers,
                        library.db,
                        sections=sections_arg,
                        settings=active_settings,
                        similarity_threshold=float(threshold),
                    )
                    st.session_state["qa_answer"] = qa_res
                except Exception as exc:
                    st.error(f"Could not generate answer: {exc}")

    qa_result: Optional[QAResult] = st.session_state.get("qa_answer")
    if qa_result is None:
        return

    if not qa_result.answer.found or not qa_result.cited_sentences:
        st.warning(qa_result.message or NOT_FOUND_MESSAGE)
        return

    st.subheader("Answer")
    for idx, sent in enumerate(qa_result.cited_sentences, start=1):
        cites_str = " ".join(sent.citations)
        st.markdown(f"{idx}. {sent.text} **{cites_str}**")
        with st.expander(f"Source chunk(s) for sentence {idx}", expanded=False):
            for ch in sent.chunks:
                page_txt = f"page {ch.page}" if ch.page is not None else "abstract"
                st.caption(f"Chunk `{ch.id}` ({page_txt})")
                st.write(ch.text)
