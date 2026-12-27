# Streamlit Library page with My uploads | Online papers | Both switch, duplicate warnings, and CSV export.

from __future__ import annotations

from pathlib import Path
from typing import Optional

import streamlit as st

from src.core.config import Settings, load_settings
from src.core.models import MISSING_FIELD_VALUE, Paper
from src.services.library import (
    LibraryService,
    SECTION_BOTH,
    SECTION_ONLINE,
    SECTION_UPLOAD,
    SelectionLimitError,
)
from src.services.pdf_download import DuplicatePDFError, PDFDownloadError
from src.services.pdf_extract import PDFExtractionError
from src.services.pipeline import analyse_selected_papers
from src.ui.section_switch import SECTION_LABELS, render_section_switch


def _handle_selection_change(
    library: LibraryService,
    paper_id: str,
    widget_key: str,
    active_section: str,
) -> None:
    desired = bool(st.session_state.get(widget_key, False))
    try:
        library.toggle_selection(paper_id, desired, section=active_section)
        st.session_state.pop("library_error", None)
    except (SelectionLimitError, ValueError) as exc:
        st.session_state[widget_key] = False
        st.session_state["library_error"] = str(exc)


def _render_duplicate_title_warnings(library: LibraryService) -> None:
    duplicates = library.find_title_duplicates(selected_only=False)
    if not duplicates:
        return

    st.warning(
        f"Found **{len(duplicates)}** matching title(s) between **My uploads** and **Online papers**. "
        "Choose which copy to keep:"
    )
    for idx, pair in enumerate(duplicates):
        with st.container(border=True):
            st.write(f"**Matching title:** {pair.upload_paper.title}")
            col_up, col_on = st.columns(2)
            with col_up:
                st.caption(
                    f"Upload (`origin='upload'`, status=`{pair.upload_paper.text_status}`)"
                )
                if st.button(
                    "Keep upload (remove online)",
                    key=f"dup_keep_upload_{idx}_{pair.upload_paper.id}_{pair.online_paper.id}",
                    use_container_width=True,
                ):
                    library.keep_one_duplicate(pair.upload_paper.id, pair.online_paper.id)
                    st.rerun()
            with col_on:
                st.caption(
                    f"Online (`origin='online'`, status=`{pair.online_paper.text_status}`)"
                )
                if st.button(
                    "Keep online (remove upload)",
                    key=f"dup_keep_online_{idx}_{pair.online_paper.id}_{pair.upload_paper.id}",
                    use_container_width=True,
                ):
                    library.keep_one_duplicate(pair.online_paper.id, pair.upload_paper.id)
                    st.rerun()


def _render_library_card(
    paper: Paper,
    library: LibraryService,
    selected_ids: set[str],
    pdfs_dir: Path,
    active_section: str,
) -> None:
    select_key = f"lib_select_{active_section}_{paper.id}"
    # Sync directly from SQLite so selections always reflect persisted state across restarts and pages.
    st.session_state[select_key] = paper.id in selected_ids
    pages = library.get_pages(paper.id)
    chunks = library.get_chunks(paper.id)
    has_extraction = library.db.get_extraction(paper.id) is not None
    ext_badge = "`Analysed`" if has_extraction else "`Pending analysis`"

    with st.container(border=True):
        left, right = st.columns([4, 1.8])
        with left:
            st.subheader(paper.title)
            authors_label = ", ".join(paper.authors) if paper.authors else MISSING_FIELD_VALUE
            year_label = str(paper.year) if paper.year is not None else MISSING_FIELD_VALUE
            sources_label = ", ".join(paper.sources) if paper.sources else MISSING_FIELD_VALUE
            st.caption(
                f"Origin: **{paper.origin}**  |  "
                f"Authors: {authors_label}  |  "
                f"Year: {year_label}  |  "
                f"Sources: {sources_label}"
            )
            st.write(
                f"**Status:** {ext_badge}  |  "
                f"**Origin:** `{paper.origin}`  |  "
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
                args=(library, paper.id, select_key, active_section),
            )

            if paper.pdf_url and not paper.pdf_path:
                if st.button(
                    "Download & extract PDF",
                    key=f"lib_dl_{active_section}_{paper.id}",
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
                    key=f"lib_reextract_{active_section}_{paper.id}",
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
                    key=f"lib_abs_{active_section}_{paper.id}",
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

            if st.button(
                "Remove",
                key=f"lib_remove_{active_section}_{paper.id}",
                use_container_width=True,
            ):
                library.remove_paper(paper.id)
                st.session_state.pop(select_key, None)
                st.session_state.pop("library_error", None)
                st.rerun()


def render_library_page(
    library: LibraryService,
    *,
    pdfs_dir: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> None:
    """Render saved papers filtered by My uploads | Online papers | Both with isolated selections."""
    target_pdfs_dir = Path(pdfs_dir) if pdfs_dir is not None else Path("data/pdfs")
    active_settings = settings or load_settings()

    st.header("Library")
    active_section = render_section_switch(key_prefix="library")
    st.caption(
        f"Showing **{SECTION_LABELS[active_section]}**. Separate selections are stored for "
        "**My uploads** and **Online papers** (max **{library.max_selected}** papers combined)."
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

    papers = library.list_papers(section=active_section)
    selected_papers = library.get_selected_papers(section=active_section)
    selected_ids = {p.id for p in selected_papers}

    if active_section == SECTION_BOTH and len(selected_ids) > library.max_selected:
        st.error(
            f"Combined selection currently has {len(selected_ids)} papers, exceeding the "
            f"{library.max_selected}-paper limit. Unselect {len(selected_ids) - library.max_selected} paper(s)."
        )

    if active_section == SECTION_BOTH:
        _render_duplicate_title_warnings(library)

    col_saved, col_selected, col_extract, col_export = st.columns([1, 1, 1.2, 1.2])
    col_saved.metric("Papers in View", len(papers))
    col_selected.metric("Selected for Analysis", f"{len(selected_ids)} / {library.max_selected}")
    with col_extract:
        force_reextract = st.checkbox(
            "Re-extract existing",
            value=False,
            key=f"chk_force_reextract_{active_section}",
        )
        if st.button(
            "Analyse selected",
            type="primary",
            disabled=not selected_papers,
            key=f"btn_analyse_{active_section}",
            use_container_width=True,
        ):
            if len(selected_papers) > library.max_selected:
                st.error(
                    f"Cannot analyse {len(selected_papers)} papers at once (max {library.max_selected})."
                )
            elif not active_settings.demo_mode and not active_settings.gemini_api_key:
                st.error(
                    "Missing GEMINI_API_KEY in .env. Add your Gemini key to run analysis."
                )
            else:
                progress_bar = st.progress(0.0, text="Starting analysis...")

                def _on_progress(idx: int, count: int, status_text: str) -> None:
                    progress_bar.progress(idx / max(1, count), text=status_text)

                pipeline_res = analyse_selected_papers(
                    selected_papers,
                    library.db,
                    settings=active_settings,
                    progress_callback=_on_progress,
                    force_reextract=bool(force_reextract),
                )
                progress_bar.progress(1.0, text="Analysis finished.")
                st.session_state["library_analyse_report"] = {
                    "succeeded": len(pipeline_res.succeeded),
                    "skipped": pipeline_res.skipped,
                    "failed": pipeline_res.failed,
                }
                st.rerun()

    with col_export:
        export_target = selected_papers if selected_papers else papers
        if export_target:
            st.download_button(
                "Export CSV (with origin)",
                data=library.export_papers_csv(export_target),
                file_name=f"library_{active_section}.csv",
                mime="text/csv",
                use_container_width=True,
            )

    analyse_report = st.session_state.pop("library_analyse_report", None)
    if analyse_report:
        if analyse_report["succeeded"]:
            st.success(f"Analysed and saved {analyse_report['succeeded']} paper(s).")
        for pid, reason in analyse_report["skipped"].items():
            st.info(f"Skipped `{pid}`: {reason}")
        for pid, err in analyse_report["failed"].items():
            st.error(f"Failed `{pid}`: {err}")

    if not papers:
        if active_section == SECTION_UPLOAD:
            st.info("No uploaded papers yet. Go to **My uploads** to add PDFs.")
        elif active_section == SECTION_ONLINE:
            st.info("No online papers yet. Go to **Find online** to search and add papers.")
        else:
            st.info("Your library is empty. Add papers from **My uploads** or **Find online**.")
        return

    for paper in papers:
        _render_library_card(paper, library, selected_ids, target_pdfs_dir, active_section)
