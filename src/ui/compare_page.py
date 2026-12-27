# Streamlit Compare page with section/paper scope, table QA, connections explainer, and exports.

from __future__ import annotations

from typing import Optional

import streamlit as st

from src.core.config import Settings, load_settings
from src.services.comparison import (
    COLUMN_LABELS,
    COMPARISON_COLUMNS,
    EXTRACTION_FIELD_KEYS,
    build_comparison_dataframe,
    export_comparison_csv,
    export_comparison_excel,
    get_field_detail,
    load_extractions_map,
    update_field_value,
)
from src.services.connections import (
    ConnectionsResult,
    build_connections_dataframe,
    explain_connections,
)
from src.services.library import LibraryService, SECTION_BOTH
from src.services.qa import NOT_FOUND_MESSAGE, QAResult, ask_about_table
from src.ui.section_switch import (
    SECTION_LABELS,
    render_scope_picker,
    render_section_switch,
)


def _go_to_graph_page() -> None:
    st.session_state["active_page"] = "Graph"


def _go_to_library_page() -> None:
    st.session_state["active_page"] = "Library"


def render_compare_page(
    library: LibraryService,
    *,
    settings: Optional[Settings] = None,
) -> None:
    """Render the multi-paper comparison table, table QA, connections explainer, and field editor."""
    active_settings = settings or load_settings()

    st.header("Compare")
    active_section = render_section_switch(key_prefix="compare")
    st.caption(
        f"Comparing selected papers from **{SECTION_LABELS[active_section]}** "
        f"(max {library.max_selected} combined)."
    )

    selected_papers = library.get_selected_papers(section=active_section)
    if not selected_papers:
        st.info(
            f"No papers selected in **{SECTION_LABELS[active_section]}**. "
            "Go to **Library** to select papers and run extraction first."
        )
        return

    if active_section == SECTION_BOTH and len(selected_papers) > library.max_selected:
        st.error(
            f"Combined selection has {len(selected_papers)} papers (max {library.max_selected}). "
            "Unselect some papers in **Library** before comparing."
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
        key_prefix="compare",
        active_section=active_section,
    )
    if not ticked_papers:
        st.warning("Tick at least one paper above to display and analyse.")
        return

    chosen_columns = st.multiselect(
        "Columns to display",
        options=list(COMPARISON_COLUMNS),
        default=list(COMPARISON_COLUMNS),
        format_func=lambda col: COLUMN_LABELS[col],
        key=f"compare_columns_{active_section}",
    )
    if not chosen_columns:
        chosen_columns = list(COMPARISON_COLUMNS)

    extractions_by_id = load_extractions_map(library.db, ticked_papers)
    unextracted = [p.title for p in ticked_papers if extractions_by_id.get(p.id) is None]
    if unextracted:
        col_uwarn, col_unav = st.columns([4, 1.3])
        with col_uwarn:
            st.warning(
                f"{len(unextracted)} ticked paper(s) have not been analysed yet "
                f"({', '.join(unextracted)}), so their cells show `Not reported`."
            )
        with col_unav:
            st.button(
                "Go to Library →",
                key=f"compare_goto_lib_{active_section}",
                on_click=_go_to_library_page,
                use_container_width=True,
            )

    df = build_comparison_dataframe(
        ticked_papers,
        extractions_by_id,
        columns=chosen_columns,
        mark_unverified=True,
    )

    st.dataframe(df, use_container_width=True, hide_index=True)

    col_csv, col_xlsx = st.columns(2)
    with col_csv:
        st.download_button(
            "Export CSV",
            data=export_comparison_csv(df),
            file_name=f"comparison_{active_section}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_xlsx:
        st.download_button(
            "Export Excel (.xlsx with Evidence)",
            data=export_comparison_excel(df, ticked_papers, extractions_by_id),
            file_name=f"comparison_{active_section}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    # --- Ask about the table ---
    st.divider()
    st.subheader("Ask about the table")
    st.caption(
        "Asks Gemini using the visible table rows and chunks from your ticked papers & sections. "
        "Table cells alone are not evidence; every statement cites `[paper, section, page]`."
    )
    with st.form(f"compare_table_qa_form_{active_section}"):
        table_q = st.text_input(
            "Question about the comparison table",
            placeholder="e.g. How do the methods and datasets differ across these papers?",
            key=f"compare_table_q_{active_section}",
        )
        ask_table_btn = st.form_submit_button("Ask about table", type="primary")

    if ask_table_btn:
        if not table_q.strip():
            st.warning("Enter a question before submitting.")
        elif not ticked_sections:
            st.warning("Tick at least one section above to retrieve supporting chunks.")
        elif not active_settings.gemini_api_key:
            st.error("Missing GEMINI_API_KEY in .env. Add your Gemini key to ask about the table.")
        else:
            with st.spinner("Checking visible table and retrieving chunks from ticked sections..."):
                try:
                    t_res = ask_about_table(
                        table_q,
                        df,
                        ticked_papers,
                        library.db,
                        sections=ticked_sections,
                        settings=active_settings,
                    )
                    st.session_state["comparison_table_answer"] = t_res
                except Exception as exc:
                    st.error(f"Could not answer table question: {exc}")

    table_answer: Optional[QAResult] = st.session_state.get("comparison_table_answer")
    if table_answer is not None:
        if not table_answer.answer.found or not table_answer.cited_sentences:
            st.warning(table_answer.message or NOT_FOUND_MESSAGE)
        else:
            for idx, sent in enumerate(table_answer.cited_sentences, start=1):
                cites_str = " ".join(sent.citations)
                st.markdown(f"{idx}. {sent.text} **{cites_str}**")
                with st.expander(f"Source chunk(s) for point {idx}", expanded=False):
                    for ch in sent.chunks:
                        page_txt = f"page {ch.page}" if ch.page is not None else "abstract"
                        st.caption(f"Chunk `{ch.id}` ({ch.section}, {page_txt})")
                        st.write(ch.text)

    # --- Explain connections ---
    st.divider()
    st.subheader("Explain connections")
    col_conn_btn, col_graph_btn = st.columns([2, 1])
    with col_conn_btn:
        explain_clicked = st.button(
            "Explain connections",
            key=f"btn_explain_conn_{active_section}",
            disabled=len(ticked_papers) < 2,
            use_container_width=True,
        )
    with col_graph_btn:
        st.button(
            "Open Knowledge Graph →",
            key=f"btn_goto_graph_{active_section}",
            on_click=_go_to_graph_page,
            use_container_width=True,
        )

    if explain_clicked:
        if not ticked_sections:
            st.warning("Tick at least one section above to analyse connections.")
        elif not active_settings.gemini_api_key:
            st.error("Missing GEMINI_API_KEY in .env. Add your Gemini key to explain connections.")
        else:
            with st.spinner("Finding shared entities, similar passages, and generating cited explanation..."):
                try:
                    c_res = explain_connections(
                        ticked_papers,
                        library.db,
                        sections=ticked_sections,
                        settings=active_settings,
                    )
                    st.session_state["connections_explanation"] = c_res
                except Exception as exc:
                    st.error(f"Could not explain connections: {exc}")

    conn_result: Optional[ConnectionsResult] = st.session_state.get("connections_explanation")
    if conn_result is not None:
        if not conn_result.has_strong_connection and not conn_result.links:
            st.info(conn_result.message)
        else:
            if conn_result.links:
                conn_df = build_connections_dataframe(conn_result.links)
                st.dataframe(conn_df, use_container_width=True, hide_index=True)
            if conn_result.points:
                for idx, pt in enumerate(conn_result.points, start=1):
                    cites_str = " ".join(pt.citations)
                    st.markdown(f"{idx}. {pt.text} **{cites_str}**")
            elif conn_result.message:
                st.info(conn_result.message)

    # --- Inspect & Edit Field Evidence ---
    st.divider()
    st.subheader("Inspect & Edit Field Evidence")

    paper_by_id = {p.id: p for p in ticked_papers}
    col_p, col_f = st.columns([2, 1])
    with col_p:
        selected_paper_id = st.selectbox(
            "Paper",
            options=[p.id for p in ticked_papers],
            format_func=lambda pid: f"{paper_by_id[pid].title} ({paper_by_id[pid].origin})",
            key=f"compare_inspect_paper_{active_section}",
        )
    with col_f:
        selected_field = st.selectbox(
            "Field",
            options=list(EXTRACTION_FIELD_KEYS),
            format_func=lambda f: COLUMN_LABELS[f],
            key=f"compare_inspect_field_{active_section}",
        )

    target_paper = paper_by_id[selected_paper_id]
    detail = get_field_detail(
        target_paper,
        extractions_by_id.get(selected_paper_id),
        selected_field,
    )

    status_parts: list[str] = []
    if detail.unverified:
        status_parts.append("`unverified`")
    else:
        status_parts.append("`verified`")
    if detail.edited:
        status_parts.append("`edited`")
    st.write(f"**Current value** ({' | '.join(status_parts)}): {detail.value}")
    if detail.edited and detail.original_value is not None:
        st.caption(f"Original extracted value: {detail.original_value}")

    if detail.evidence:
        st.write("**Supporting quotes:**")
        for ev in detail.evidence:
            page_txt = (
                f"page {ev.page}"
                if ev.page is not None
                else (ev.source_label or "page unknown")
            )
            badge = "Verified" if ev.verified else "Unverified"
            st.markdown(f"- [{badge} | {page_txt}] \"{ev.quote}\"")
    else:
        st.caption("No evidence quotes stored for this field.")

    edit_key = f"compare_edit_{active_section}_{selected_paper_id}_{selected_field}"
    new_val = st.text_area(
        "Edit value (keeps original)",
        value=detail.value,
        key=edit_key,
    )
    if st.button("Save edit", key=f"compare_save_{active_section}_{selected_paper_id}_{selected_field}"):
        update_field_value(library.db, selected_paper_id, selected_field, new_val)
        st.success("Saved edit (marked `edited`, original preserved).")
        st.rerun()
