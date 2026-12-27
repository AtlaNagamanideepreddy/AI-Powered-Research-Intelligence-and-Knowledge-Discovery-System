# Streamlit entry point for the AI-Powered Research Intelligence and Knowledge Discovery System.

from __future__ import annotations

import streamlit as st

from src.core.config import load_settings
from src.core.db import Database


def main() -> None:
    """Render the base Streamlit application shell."""
    st.set_page_config(
        page_title="Research Intelligence & Knowledge Discovery",
        layout="wide",
    )
    settings = load_settings()
    db = Database(settings.db_path)

    st.title("AI-Powered Research Intelligence and Knowledge Discovery System")
    st.caption("Foundation ready: configuration, Pydantic models, and SQLite storage initialized.")

    summary = settings.safe_summary()
    col1, col2, col3 = st.columns(3)
    col1.metric("Saved Papers", len(db.list_papers()))
    col2.metric("Selected Papers", len(db.get_selected_paper_ids()))
    col3.metric("Gemini Key", "Set" if summary["GEMINI_API_KEY"] else "Not set")

    with st.expander("Configuration Status (Secrets Redacted)"):
        st.json(summary)


if __name__ == "__main__":
    main()
