# Streamlit Compare page with section switch, column picker, field inspector/editor, and CSV/Excel exports.

from __future__ import annotations

import streamlit as st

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
from src.services.library import LibraryService, SECTION_BOTH
from src.ui.section_switch import SECTION_LABELS, render_section_switch


def render_compare_page(library: LibraryService) -> None:
    """Render the multi-paper comparison table, field evidence inspector, and exports."""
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

    chosen_columns = st.multiselect(
        "Columns to display",
        options=list(COMPARISON_COLUMNS),
        default=list(COMPARISON_COLUMNS),
        format_func=lambda col: COLUMN_LABELS[col],
        key=f"compare_columns_{active_section}",
    )
    if not chosen_columns:
        chosen_columns = list(COMPARISON_COLUMNS)

    extractions_by_id = load_extractions_map(library.db, selected_papers)
    df = build_comparison_dataframe(
        selected_papers,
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
            data=export_comparison_excel(df, selected_papers, extractions_by_id),
            file_name=f"comparison_{active_section}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    st.divider()
    st.subheader("Inspect & Edit Field Evidence")

    paper_by_id = {p.id: p for p in selected_papers}
    col_p, col_f = st.columns([2, 1])
    with col_p:
        selected_paper_id = st.selectbox(
            "Paper",
            options=[p.id for p in selected_papers],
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
