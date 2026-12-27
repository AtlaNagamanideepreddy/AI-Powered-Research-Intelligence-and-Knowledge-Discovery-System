# Streamlit Directions page displaying evidence-linked research directions ranked by paper count.

from __future__ import annotations

from typing import Optional

import streamlit as st

from src.core.config import Settings, load_settings
from src.services.directions import (
    DEFAULT_CLUSTER_THRESHOLD,
    DIRECTIONS_NOTICE,
    RankedDirection,
    export_directions_markdown,
    generate_directions,
)
from src.services.library import LibraryService, SECTION_BOTH
from src.ui.section_switch import SECTION_LABELS, render_section_switch


def render_directions_page(
    library: LibraryService,
    *,
    settings: Optional[Settings] = None,
) -> None:
    """Render the Research Directions page with section switch, notice, ranked suggestions, and Markdown export."""
    active_settings = settings or load_settings()

    st.header("Research Directions")
    st.info(DIRECTIONS_NOTICE)

    active_section = render_section_switch(key_prefix="directions")
    st.caption(
        f"Synthesizing verified limitation and future-work passages from **{SECTION_LABELS[active_section]}** "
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
            "Unselect some papers in **Library** first."
        )
        return

    if active_section == SECTION_BOTH:
        dups = library.find_title_duplicates(selected_only=True)
        if dups:
            st.warning(
                f"Found **{len(dups)}** matching title(s) between uploaded and online selected papers. "
                "You can keep one copy in **Library**."
            )

    col_thresh, col_btn = st.columns([2, 1])
    with col_thresh:
        threshold = st.slider(
            "Clustering similarity threshold",
            min_value=0.3,
            max_value=0.95,
            value=DEFAULT_CLUSTER_THRESHOLD,
            step=0.05,
            key=f"directions_thresh_{active_section}",
        )
    with col_btn:
        st.write("")
        st.write("")
        run_clicked = st.button(
            "Generate directions",
            type="primary",
            key=f"btn_gen_directions_{active_section}",
            use_container_width=True,
        )

    if run_clicked:
        if not active_settings.gemini_api_key:
            st.error("Missing GEMINI_API_KEY in .env. Add your Gemini key to generate directions.")
        else:
            with st.spinner("Clustering verified limitations & future work and generating directions..."):
                try:
                    results = generate_directions(
                        selected_papers,
                        library.db,
                        settings=active_settings,
                        similarity_threshold=float(threshold),
                    )
                    st.session_state["directions_results"] = results
                except Exception as exc:
                    st.error(f"Could not generate research directions: {exc}")

    results: Optional[list[RankedDirection]] = st.session_state.get("directions_results")
    if results is None:
        return

    if not results:
        st.warning(
            "No verified limitation or future-work passages produced valid directions. "
            "Ensure selected papers are extracted and have verified quotes."
        )
        return

    st.download_button(
        "Export Markdown",
        data=export_directions_markdown(
            results, section_label=SECTION_LABELS[active_section]
        ),
        file_name=f"research_directions_{active_section}.md",
        mime="text/markdown",
    )

    for idx, item in enumerate(results, start=1):
        d = item.direction
        with st.container(border=True):
            st.subheader(f"{idx}. {d.title}")
            st.caption(f"Supported by **{item.paper_count}** paper(s) | {len(item.passages)} passage(s)")
            st.write(f"**Why it matters:** {d.explanation}")
            st.write(f"**First experiment:** {d.first_experiment}")
            with st.expander(f"Supporting passages ({len(item.passages)})", expanded=False):
                for p in item.passages:
                    ev = p.evidence
                    page_txt = (
                        f"page {ev.page}"
                        if ev.page is not None
                        else (ev.source_label or "page unknown")
                    )
                    st.markdown(
                        f"- **{p.paper_title}** (`{p.paper_origin}`, {page_txt}, `{p.field_name}`): "
                        f"\"{ev.quote}\""
                    )
