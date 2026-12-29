# Streamlit entry point with Research AI sidebar, Home dashboard, and all 7 analysis pages.

from __future__ import annotations

import streamlit as st

from src.core.config import load_settings
from src.core.db import Database
from src.services.library import (
    LibraryService,
    SECTION_ONLINE,
    SECTION_UPLOAD,
)
from src.ui.compare_page import render_compare_page
from src.ui.directions_page import render_directions_page
from src.ui.graph_page import render_graph_page
from src.ui.home_page import render_home_page
from src.ui.library_page import render_library_page
from src.ui.qa_page import render_qa_page
from src.ui.search_page import render_search_page
from src.ui.section_switch import SECTION_LABELS
from src.ui.styles import apply_app_styles
from src.ui.uploads_page import render_uploads_page

PAGES = ("Home", "My uploads", "Find online", "Library", "Compare", "Ask", "Graph", "Directions")


def main() -> None:
    """Render the Streamlit application shell with separated upload and online workflows."""
    st.set_page_config(
        page_title="Research AI — Intelligence & Knowledge Discovery",
        layout="wide",
    )
    apply_app_styles()

    settings = load_settings()
    db = Database(settings.db_path)
    library = LibraryService(db)
    summary = settings.safe_summary()

    pending_page = st.session_state.pop("pending_page", None)
    if pending_page in PAGES:
        st.session_state["active_page"] = pending_page

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">Research AI</div>
                <div class="sidebar-brand-sub">Explore · Analyze · Discover</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio("Navigation", PAGES, key="active_page", label_visibility="collapsed")
        st.divider()
        active_section = st.session_state.get("active_section", SECTION_ONLINE)
        if active_section not in SECTION_LABELS:
            active_section = SECTION_ONLINE
        upload_selected = len(library.get_selected_ids(SECTION_UPLOAD))
        online_selected = len(library.get_selected_ids(SECTION_ONLINE))
        active_selected = len(library.get_selected_ids(active_section))

        st.metric(
            f"Active ({SECTION_LABELS[active_section]})",
            f"{active_selected} / {library.max_selected}",
        )
        st.caption(
            f"My uploads: {upload_selected}  |  Online: {online_selected}"
        )
        st.divider()
        st.subheader("API Keys")
        st.write(f"Gemini: {'Set' if summary['GEMINI_API_KEY'] else 'Not set'}")
        st.write(f"OpenAlex: {'Set' if summary['OPENALEX_API_KEY'] else 'Not set'}")
        st.write(
            f"Semantic Scholar: {'Set' if summary['SEMANTIC_SCHOLAR_API_KEY'] else 'Not set'}"
        )
        if summary["DEMO_MODE"]:
            st.info("DEMO_MODE=1 (cached data only)")
        st.markdown(
            """
            <div class="sidebar-promo">
                <div style="font-weight:700;color:#F8FAFC;font-size:0.95rem;">
                    Smarter Research.<br>Greater Discoveries.
                </div>
                <div class="sidebar-promo-badge">Powered by AI</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if page == "Home":
        render_home_page(library)
    elif page == "My uploads":
        render_uploads_page(library, pdfs_dir=settings.pdfs_dir)
    elif page == "Find online":
        render_search_page(library, settings)
    elif page == "Library":
        render_library_page(library, pdfs_dir=settings.pdfs_dir, settings=settings)
    elif page == "Compare":
        render_compare_page(library, settings=settings)
    elif page == "Ask":
        render_qa_page(library, settings=settings)
    elif page == "Graph":
        render_graph_page(library)
    elif page == "Directions":
        render_directions_page(library, settings=settings)


if __name__ == "__main__":
    main()
