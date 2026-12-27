# Shared section switch widget ('My uploads | Online papers | Both') that clears stale analysis state on change.

from __future__ import annotations

from typing import Sequence

import streamlit as st

from src.core.db import Database
from src.core.models import PAPER_SECTIONS, Paper
from src.services.library import SECTION_BOTH, SECTION_ONLINE, SECTION_UPLOAD
from src.services.qa import find_missing_sections

SECTION_LABELS: dict[str, str] = {
    SECTION_UPLOAD: "My uploads",
    SECTION_ONLINE: "Online papers",
    SECTION_BOTH: "Both",
}
LABEL_TO_SECTION: dict[str, str] = {label: key for key, label in SECTION_LABELS.items()}
ORDERED_SECTION_LABELS = ("My uploads", "Online papers", "Both")

_STALE_ANALYSIS_SESSION_KEYS = (
    "last_answer",
    "last_directions",
    "qa_answer",
    "qa_history",
    "directions_results",
    "comparison_table_answer",
    "connections_explanation",
)


def clear_stale_analysis_state() -> None:
    """Clear cached QA answers, directions, and connection outputs when the active section changes."""
    for key in _STALE_ANALYSIS_SESSION_KEYS:
        st.session_state.pop(key, None)


def render_section_switch(*, key_prefix: str = "global") -> str:
    """Render the My uploads | Online papers | Both switch and return the active section key."""
    current_section = st.session_state.get("active_section", SECTION_ONLINE)
    if current_section not in SECTION_LABELS:
        current_section = SECTION_ONLINE

    widget_key = f"{key_prefix}_section_switch"
    selected_label = st.radio(
        "Paper section",
        ORDERED_SECTION_LABELS,
        index=ORDERED_SECTION_LABELS.index(SECTION_LABELS[current_section]),
        horizontal=True,
        key=widget_key,
    )
    new_section = LABEL_TO_SECTION[selected_label]
    if new_section != current_section:
        st.session_state["active_section"] = new_section
        clear_stale_analysis_state()
    else:
        st.session_state["active_section"] = new_section
    return new_section


def render_scope_picker(
    selected_papers: Sequence[Paper],
    db: Database,
    *,
    key_prefix: str,
    active_section: str,
) -> tuple[list[Paper], list[str]]:
    """Render checkboxes to choose which selected papers and paper sections to analyse."""
    with st.expander("Choose what to analyse (papers & sections)", expanded=False):
        st.caption("Unticked papers and unticked sections are excluded from analysis.")
        col_papers, col_sections = st.columns(2)

        ticked_papers: list[Paper] = []
        with col_papers:
            st.write("**Papers**")
            for paper in selected_papers:
                p_key = f"{key_prefix}_tick_paper_{active_section}_{paper.id}"
                checked = st.checkbox(
                    f"{paper.title} ({paper.origin})",
                    value=st.session_state.get(p_key, True),
                    key=p_key,
                )
                if checked:
                    ticked_papers.append(paper)

        ticked_sections: list[str] = []
        with col_sections:
            st.write("**Sections**")
            sec_cols = st.columns(2)
            for idx, sec in enumerate(PAPER_SECTIONS):
                s_key = f"{key_prefix}_tick_sec_{active_section}_{sec}"
                with sec_cols[idx % 2]:
                    checked = st.checkbox(
                        sec,
                        value=st.session_state.get(s_key, True),
                        key=s_key,
                    )
                    if checked:
                        ticked_sections.append(sec)

        if ticked_papers and ticked_sections:
            missing_map = find_missing_sections(db, ticked_papers, ticked_sections)
            if missing_map:
                parts = [
                    f"**{title}** lacks: {', '.join(secs)}"
                    for title, secs in missing_map.items()
                ]
                st.info("Section availability notice: " + " | ".join(parts))

    return ticked_papers, ticked_sections
