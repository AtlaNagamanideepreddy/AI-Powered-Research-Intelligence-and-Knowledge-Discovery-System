# Streamlit Library page with PDF upload, download/extraction, chunk counts, and SQLite selections.

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

import streamlit as st

from src.core.models import MISSING_FIELD_VALUE, Paper
from src.services.library import LibraryService, SelectionLimitError
from src.services.pdf_download import (
    DuplicatePDFError,
    PDFDownloadError,
    derive_title_from_filename,
)
from src.services.pdf_extract import PDFExtractionError


def _handle_selection_change(library: LibraryService, paper_id: str, widget_key: str) -> None:
    desired = bool(st.session_state.get(widget_key, False))
    try:
        library.toggle_selection(paper_id, desired)
        st.session_state.pop("library_error", None)
    except (SelectionLimitError, ValueError) as exc:
        st.session_state[widget_key] = False
        st.session_state["library_error"] = str(exc)


def _render_upload_section(library: LibraryService, pdfs_dir: Path) -> None:
    with st.expander("Upload PDF(s)", expanded=False):
        st.caption(
            "Upload one or more PDF files (max 25 MB each). Duplicates are rejected by SHA-256 hash."
        )
        uploaded_files = st.file_uploader(
            "Choose PDF file(s)",
            type=["pdf"],
            accept_multiple_files=True,
            key="library_pdf_uploader",
        )
        if not uploaded_files:
            return

        pending_titles: dict[str, tuple[str, bytes, str]] = {}
        for idx, up_file in enumerate(uploaded_files):
            raw = up_file.getvalue()
            digest = hashlib.sha256(raw).hexdigest()[:12]
            default_title = derive_title_from_filename(up_file.name)
            title_key = f"upload_title_{idx}_{digest}"
            edited_title = st.text_input(
                f"Title for {up_file.name}",
                value=st.session_state.get(title_key, default_title),
                key=title_key,
            )
            pending_titles[title_key] = (up_file.name, raw, edited_title)

        if st.button("Add uploaded PDF(s)", type="primary", key="btn_ingest_uploads"):
            successes: list[str] = []
            warnings: list[str] = []
            errors: list[str] = []
            for filename, raw_bytes, custom_title in pending_titles.values():
                try:
                    result = library.ingest_uploaded_pdf(
                        filename,
                        raw_bytes,
                        title=custom_title,
                        pdfs_dir=pdfs_dir,
                    )
                    successes.append(
                        f"Added **{result.paper.title}** (`{result.paper.text_status}`, "
                        f"{result.page_count} page(s), {result.chunk_count} chunk(s))."
                    )
                    if result.warning:
                        warnings.append(f"{result.paper.title}: {result.warning}")
                except (DuplicatePDFError, PDFDownloadError, PDFExtractionError, ValueError) as exc:
                    errors.append(f"{filename}: {exc}")

            st.session_state["upload_feedback"] = {
                "successes": successes,
                "warnings": warnings,
                "errors": errors,
            }
            if successes:
                st.rerun()

    feedback = st.session_state.pop("upload_feedback", None)
    if feedback:
        for msg in feedback.get("successes", []):
            st.success(msg)
        for msg in feedback.get("warnings", []):
            st.warning(msg)
        for msg in feedback.get("errors", []):
            st.error(msg)


def _render_library_card(
    paper: Paper,
    library: LibraryService,
    selected_ids: set[str],
    pdfs_dir: Path,
) -> None:
    select_key = f"lib_select_{paper.id}"
    # Sync directly from SQLite so selections always reflect persisted state across restarts and pages.
    st.session_state[select_key] = paper.id in selected_ids
    pages = library.get_pages(paper.id)
    chunks = library.get_chunks(paper.id)

    with st.container(border=True):
        left, right = st.columns([4, 1.8])
        with left:
            st.subheader(paper.title)
            authors_label = ", ".join(paper.authors) if paper.authors else MISSING_FIELD_VALUE
            year_label = str(paper.year) if paper.year is not None else MISSING_FIELD_VALUE
            sources_label = ", ".join(paper.sources) if paper.sources else MISSING_FIELD_VALUE
            st.caption(
                f"Authors: {authors_label}  |  "
                f"Year: {year_label}  |  "
                f"Sources: {sources_label}"
            )
            st.write(
                f"**Text status:** `{paper.text_status}`  |  "
                f"**Pages:** {len(pages)}  |  "
                f"**Chunks:** {len(chunks)}"
            )
            meta_parts: list[str] = []
            if paper.doi:
                meta_parts.append(f"DOI: {paper.doi}")
            if paper.arxiv_id:
                meta_parts.append(f"arXiv: {paper.arxiv_id}")
            if paper.pdf_sha256:
                meta_parts.append(f"SHA-256: {paper.pdf_sha256[:12]}...")
            if meta_parts:
                st.caption("  |  ".join(meta_parts))

        with right:
            st.checkbox(
                "Select for analysis",
                key=select_key,
                on_change=_handle_selection_change,
                args=(library, paper.id, select_key),
            )

            if paper.pdf_url and not paper.pdf_path:
                if st.button(
                    "Download & extract PDF",
                    key=f"lib_dl_{paper.id}",
                    use_container_width=True,
                ):
                    try:
                        res = library.download_and_extract_paper(paper.id, pdfs_dir=pdfs_dir)
                        msg = (
                            f"Processed **{res.paper.title}** (`{res.paper.text_status}`, "
                            f"{res.page_count} page(s), {res.chunk_count} chunk(s))."
                        )
                        st.session_state["library_notice"] = (
                            ("warning", f"{msg} {res.warning}") if res.warning else ("success", msg)
                        )
                        st.rerun()
                    except (DuplicatePDFError, PDFDownloadError, PDFExtractionError, ValueError) as exc:
                        st.session_state["library_error"] = str(exc)
                        st.rerun()

            if paper.pdf_path:
                if st.button(
                    "Re-extract text",
                    key=f"lib_reextract_{paper.id}",
                    use_container_width=True,
                ):
                    try:
                        res = library.extract_local_paper_pdf(paper.id)
                        msg = (
                            f"Re-extracted **{res.paper.title}** (`{res.paper.text_status}`, "
                            f"{res.page_count} page(s), {res.chunk_count} chunk(s))."
                        )
                        st.session_state["library_notice"] = (
                            ("warning", f"{msg} {res.warning}") if res.warning else ("success", msg)
                        )
                        st.rerun()
                    except (PDFDownloadError, PDFExtractionError, ValueError) as exc:
                        st.session_state["library_error"] = str(exc)
                        st.rerun()

            if paper.abstract and paper.text_status == "metadata_only":
                if st.button(
                    "Use abstract only",
                    key=f"lib_abs_{paper.id}",
                    use_container_width=True,
                ):
                    try:
                        res = library.use_abstract_only(paper.id)
                        st.session_state["library_notice"] = (
                            "success",
                            f"Stored abstract only for **{res.paper.title}** ({res.chunk_count} chunk(s), page=None).",
                        )
                        st.rerun()
                    except ValueError as exc:
                        st.session_state["library_error"] = str(exc)
                        st.rerun()

            if st.button("Remove", key=f"lib_remove_{paper.id}", use_container_width=True):
                library.remove_paper(paper.id)
                st.session_state.pop(select_key, None)
                st.session_state.pop("library_error", None)
                st.rerun()


def render_library_page(
    library: LibraryService,
    *,
    pdfs_dir: Optional[Path] = None,
) -> None:
    """Render saved papers with PDF upload/extraction, text_status, remove controls, and selection."""
    target_pdfs_dir = Path(pdfs_dir) if pdfs_dir is not None else Path("data/pdfs")

    st.header("Library")
    st.caption(
        f"Saved papers are stored in SQLite. Select up to **{library.max_selected}** papers "
        "for analysis; selections are shared across all pages and survive restarts."
    )

    err_msg = st.session_state.pop("library_error", None)
    if err_msg:
        st.error(err_msg)
    notice = st.session_state.pop("library_notice", None)
    if notice:
        level, text = notice
        if level == "warning":
            st.warning(text)
        else:
            st.success(text)

    _render_upload_section(library, target_pdfs_dir)

    papers = library.list_papers()
    selected_ids = set(library.get_selected_ids())

    col_saved, col_selected = st.columns(2)
    col_saved.metric("Saved Papers", len(papers))
    col_selected.metric("Selected for Analysis", f"{len(selected_ids)} / {library.max_selected}")

    if not papers:
        st.info(
            "Your library is empty. Use **Search** to find online papers or expand **Upload PDF(s)** above."
        )
        return

    for paper in papers:
        _render_library_card(paper, library, selected_ids, target_pdfs_dir)
