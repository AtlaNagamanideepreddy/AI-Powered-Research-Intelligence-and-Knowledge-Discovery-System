# Streamlit 'My uploads' page for uploading one or many local PDFs with editable titles and deduplication.

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

import streamlit as st

from src.services.library import LibraryService, SECTION_UPLOAD
from src.services.pdf_download import (
    DuplicatePDFError,
    PDFDownloadError,
    derive_title_from_filename,
)
from src.services.pdf_extract import PDFExtractionError


def render_uploads_page(
    library: LibraryService,
    *,
    pdfs_dir: Optional[Path] = None,
) -> None:
    """Render the My uploads screen for ingesting local PDFs into the upload section."""
    target_pdfs_dir = Path(pdfs_dir) if pdfs_dir is not None else Path("data/pdfs")

    st.header("My uploads")
    st.caption(
        "Upload one or more local PDF files (max 25 MB each). "
        "Uploaded papers are stored in the **My uploads** section (`origin='upload'`), "
        "and duplicate files are rejected by SHA-256 hash."
    )

    feedback = st.session_state.pop("upload_feedback", None)
    if feedback:
        for msg in feedback.get("successes", []):
            st.success(msg)
        for msg in feedback.get("warnings", []):
            st.warning(msg)
        for msg in feedback.get("errors", []):
            st.error(msg)

    uploaded_files = st.file_uploader(
        "Choose PDF file(s)",
        type=["pdf"],
        accept_multiple_files=True,
        key="my_uploads_pdf_uploader",
    )

    if uploaded_files:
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
                        pdfs_dir=target_pdfs_dir,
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

    st.divider()
    uploaded_papers = library.list_papers(section=SECTION_UPLOAD)
    st.subheader(f"Uploaded papers ({len(uploaded_papers)})")
    if not uploaded_papers:
        st.info("No uploaded PDFs yet. Choose one or more PDF files above to add them.")
        return

    for paper in uploaded_papers:
        pages = library.get_pages(paper.id)
        chunks = library.get_chunks(paper.id)
        with st.container(border=True):
            st.write(f"**{paper.title}**")
            sha_preview = paper.pdf_sha256[:12] + "..." if paper.pdf_sha256 else "n/a"
            st.caption(
                f"Origin: `{paper.origin}`  |  "
                f"Status: `{paper.text_status}`  |  "
                f"Pages: {len(pages)}  |  "
                f"Chunks: {len(chunks)}  |  "
                f"SHA-256: {sha_preview}"
            )
