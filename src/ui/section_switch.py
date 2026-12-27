# Shared section switch widget ('My uploads | Online papers | Both') that clears stale analysis state on change.

from __future__ import annotations

import streamlit as st

from src.services.library import SECTION_BOTH, SECTION_ONLINE, SECTION_UPLOAD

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
