# Streamlit entry point connecting Search and Library pages over SQLite storage.

from __future__ import annotations

import streamlit as st

from src.core.config import load_settings
from src.core.db import Database
from src.services.library import LibraryService
from src.ui.library_page import render_library_page
from src.ui.search_page import render_search_page

PAGES = ("Search", "Library")


def main() -> None:
    """Render the Streamlit application shell with Search and Library pages."""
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
        selected_count = len(library.get_selected_ids())
        saved_count = len(library.list_papers())
        st.metric("Saved Papers", saved_count)
        st.metric("Selected for Analysis", f"{selected_count} / {library.max_selected}")
        st.divider()
        st.subheader("API Keys")
        st.write(f"Gemini: {'Set' if summary['GEMINI_API_KEY'] else 'Not set'}")
        st.write(f"OpenAlex: {'Set' if summary['OPENALEX_API_KEY'] else 'Not set'}")
        st.write(f"Semantic Scholar: {'Set' if summary['SEMANTIC_SCHOLAR_API_KEY'] else 'Not set'}")

    if page == "Search":
        render_search_page(library, settings)
    elif page == "Library":
        render_library_page(library, pdfs_dir=settings.pdfs_dir)


if __name__ == "__main__":
    main()
