# Streamlit entry point with My uploads, Find online, and Library pages.

from __future__ import annotations

import streamlit as st

from src.core.config import load_settings
from src.core.db import Database
from src.services.library import (
    LibraryService,
    SECTION_BOTH,
    SECTION_ONLINE,
    SECTION_UPLOAD,
)
from src.ui.compare_page import render_compare_page
from src.ui.library_page import render_library_page
from src.ui.search_page import render_search_page
from src.ui.section_switch import SECTION_LABELS
from src.ui.uploads_page import render_uploads_page

PAGES = ("My uploads", "Find online", "Library", "Compare")


def main() -> None:
    """Render the Streamlit application shell with separated upload and online workflows."""
    st.set_page_config(
        page_title="Research Intelligence & Knowledge Discovery",
        layout="wide",
    )

    settings = load_settings()
    db = Database(settings.db_path)
    library = LibraryService(db)
    summary = settings.safe_summary()

    st.title("AI-Powered Research Intelligence and Knowledge Discovery System")

    with st.sidebar:
        st.header("Navigation")
        page = st.radio("Go to", PAGES, key="active_page")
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
            f"My uploads selected: {upload_selected}  |  Online selected: {online_selected}"
        )
        st.divider()
        st.subheader("API Keys")
        st.write(f"Gemini: {'Set' if summary['GEMINI_API_KEY'] else 'Not set'}")
        st.write(f"OpenAlex: {'Set' if summary['OPENALEX_API_KEY'] else 'Not set'}")
        st.write(
            f"Semantic Scholar: {'Set' if summary['SEMANTIC_SCHOLAR_API_KEY'] else 'Not set'}"
        )

    if page == "My uploads":
        render_uploads_page(library, pdfs_dir=settings.pdfs_dir)
    elif page == "Find online":
        render_search_page(library, settings)
    elif page == "Library":
        render_library_page(library, pdfs_dir=settings.pdfs_dir, settings=settings)
    elif page == "Compare":
        render_compare_page(library)


if __name__ == "__main__":
    main()
