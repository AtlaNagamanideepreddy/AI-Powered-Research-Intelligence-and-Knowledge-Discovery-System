# Library service managing saved papers, PDF ingestion, text extraction, chunking, and selections.

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

from pydantic import BaseModel

from src.core.config import Settings
from src.core.db import Database
from src.core.models import Chunk, Page, Paper
from src.services.chunking import chunk_abstract, chunk_pages
from src.services.pdf_download import (
    DuplicatePDFError,
    PDFDownloadError,
    derive_title_from_filename,
    download_open_access_pdf,
    save_pdf_bytes,
    validate_pdf_bytes,
)
from src.services.pdf_extract import extract_pdf
from src.services.search import SearchResult, search_all

MAX_SELECTED_PAPERS = 20
DEFAULT_SECTION = "default"


class SelectionLimitError(ValueError):
    """Raised when selecting a paper would exceed the maximum allowed count."""


class IngestResult(BaseModel):
    """Summary returned after uploading, downloading, or extracting a paper."""

    paper: Paper
    page_count: int = 0
    chunk_count: int = 0
    warning: Optional[str] = None


class LibraryService:
    """Provides CRUD, PDF ingestion, chunking, and selection operations over SQLite."""

    def __init__(self, db: Database, *, max_selected: int = MAX_SELECTED_PAPERS) -> None:
        self.db = db
        self.max_selected = max(1, int(max_selected))

    def search_online(
        self,
        query: str,
        limit: int = 10,
        *,
        settings: Optional[Settings] = None,
    ) -> SearchResult:
        """Run multi-source academic search using the shared database cache."""
        return search_all(query, limit=limit, settings=settings, db=self.db)

    def add_paper(self, paper: Paper) -> None:
        """Save or update a paper in the library."""
        self.db.save_paper(paper)

    def get_paper(self, paper_id: str) -> Optional[Paper]:
        """Fetch a single saved paper by ID."""
        return self.db.get_paper(paper_id)

    def list_papers(self) -> list[Paper]:
        """Return all saved papers in the library."""
        return self.db.list_papers()

    def saved_paper_ids(self) -> set[str]:
        """Return the set of IDs for all saved papers."""
        return {paper.id for paper in self.db.list_papers()}

    def get_pages(self, paper_id: str) -> list[Page]:
        """Return stored extracted pages for a paper."""
        return self.db.get_pages(paper_id)

    def get_chunks(self, paper_id: str) -> list[Chunk]:
        """Return stored chunks for a paper."""
        return self.db.get_chunks(paper_id)

    def remove_paper(self, paper_id: str) -> None:
        """Remove a paper and cascade-delete its dependent records and selections."""
        self.db.delete_paper(paper_id)

    # --- PDF ingestion, extraction, and chunking ---

    def ingest_uploaded_pdf(
        self,
        filename: str,
        raw_bytes: bytes,
        *,
        title: Optional[str] = None,
        pdfs_dir: Union[Path, str] = Path("data/pdfs"),
    ) -> IngestResult:
        """Validate, deduplicate, save, extract, and chunk an uploaded PDF."""
        sha256 = validate_pdf_bytes(raw_bytes)
        existing = self.db.get_paper_by_sha256(sha256)
        if existing is not None:
            raise DuplicatePDFError(sha256, existing.id)

        saved = save_pdf_bytes(raw_bytes, pdfs_dir)
        saved_path = Path(saved.path)
        paper_id = f"upload:{sha256[:16]}"
        clean_title = (title or "").strip() or derive_title_from_filename(filename)

        try:
            extraction = extract_pdf(saved_path, paper_id=paper_id)
        except Exception:
            if saved_path.exists() and self.db.get_paper_by_sha256(sha256) is None:
                saved_path.unlink(missing_ok=True)
            raise

        chunks = (
            chunk_pages(extraction.pages, paper_id=paper_id)
            if extraction.text_status == "full_text"
            else []
        )
        paper = Paper(
            id=paper_id,
            title=clean_title,
            sources=["upload"],
            pdf_path=saved.path,
            pdf_sha256=saved.sha256,
            text_status=extraction.text_status,
        )
        self.db.save_paper(paper)
        self.db.replace_pages_and_chunks(paper_id, extraction.pages, chunks)

        warning = (
            "PDF appears to be scanned (little or no embedded text). OCR is not enabled."
            if extraction.text_status == "scanned"
            else None
        )
        return IngestResult(
            paper=paper,
            page_count=len(extraction.pages),
            chunk_count=len(chunks),
            warning=warning,
        )

    def extract_local_paper_pdf(self, paper_id: str) -> IngestResult:
        """Extract text and rebuild chunks from a paper's already-saved local PDF."""
        paper = self.db.get_paper(paper_id)
        if paper is None:
            raise ValueError(f"Paper '{paper_id}' is not in the library.")
        if not paper.pdf_path:
            raise PDFDownloadError("This paper does not have a local PDF file.")

        extraction = extract_pdf(paper.pdf_path, paper_id=paper.id)
        chunks = (
            chunk_pages(extraction.pages, paper_id=paper.id)
            if extraction.text_status == "full_text"
            else []
        )
        updated = paper.model_copy(update={"text_status": extraction.text_status})
        self.db.save_paper(updated)
        self.db.replace_pages_and_chunks(paper.id, extraction.pages, chunks)
        warning = (
            "PDF appears to be scanned (little or no embedded text). OCR is not enabled."
            if extraction.text_status == "scanned"
            else None
        )
        return IngestResult(
            paper=updated,
            page_count=len(extraction.pages),
            chunk_count=len(chunks),
            warning=warning,
        )

    def use_abstract_only(self, paper_id: str) -> IngestResult:
        """Store a paper's abstract as page=None chunk(s) and mark text_status='abstract_only'."""
        paper = self.db.get_paper(paper_id)
        if paper is None:
            raise ValueError(f"Paper '{paper_id}' is not in the library.")
        if not (paper.abstract or "").strip():
            raise ValueError("This paper has no abstract available to store.")

        chunks = chunk_abstract(paper)
        updated = paper.model_copy(update={"text_status": "abstract_only"})
        self.db.save_paper(updated)
        self.db.replace_pages_and_chunks(paper.id, [], chunks)
        return IngestResult(paper=updated, page_count=0, chunk_count=len(chunks))

    def download_and_extract_paper(
        self,
        paper_id: str,
        *,
        pdfs_dir: Union[Path, str] = Path("data/pdfs"),
        http_get: Optional[Callable[..., Any]] = None,
        fallback_to_abstract: bool = True,
    ) -> IngestResult:
        """Download an online paper's open-access PDF, extract text, and chunk it."""
        paper = self.db.get_paper(paper_id)
        if paper is None:
            raise ValueError(f"Paper '{paper_id}' is not in the library.")

        if not paper.pdf_url:
            if fallback_to_abstract and (paper.abstract or "").strip():
                result = self.use_abstract_only(paper_id)
                return result.model_copy(
                    update={"warning": "No open-access PDF URL available; stored abstract only."}
                )
            raise PDFDownloadError("No open-access PDF URL is available for this paper.")

        try:
            saved = download_open_access_pdf(paper.pdf_url, pdfs_dir, http_get=http_get)
        except PDFDownloadError as exc:
            if fallback_to_abstract and (paper.abstract or "").strip():
                result = self.use_abstract_only(paper_id)
                return result.model_copy(
                    update={"warning": f"PDF download failed ({exc}); stored abstract only."}
                )
            raise

        existing = self.db.get_paper_by_sha256(saved.sha256)
        if existing is not None and existing.id != paper.id:
            raise DuplicatePDFError(saved.sha256, existing.id)

        try:
            extraction = extract_pdf(saved.path, paper_id=paper.id)
        except Exception as exc:
            if fallback_to_abstract and (paper.abstract or "").strip():
                result = self.use_abstract_only(paper_id)
                return result.model_copy(
                    update={"warning": f"PDF extraction failed ({exc}); stored abstract only."}
                )
            raise

        chunks = (
            chunk_pages(extraction.pages, paper_id=paper.id)
            if extraction.text_status == "full_text"
            else []
        )
        updated = paper.model_copy(
            update={
                "pdf_path": saved.path,
                "pdf_sha256": saved.sha256,
                "text_status": extraction.text_status,
            }
        )
        self.db.save_paper(updated)
        self.db.replace_pages_and_chunks(paper.id, extraction.pages, chunks)
        warning = (
            "PDF appears to be scanned (little or no embedded text). OCR is not enabled."
            if extraction.text_status == "scanned"
            else None
        )
        return IngestResult(
            paper=updated,
            page_count=len(extraction.pages),
            chunk_count=len(chunks),
            warning=warning,
        )

    # --- Selection ---

    def get_selected_ids(self, section: str = DEFAULT_SECTION) -> list[str]:
        """Return selected paper IDs persisted in SQLite for the given section."""
        return self.db.get_selected_paper_ids(section=section)

    def get_selected_papers(self, section: str = DEFAULT_SECTION) -> list[Paper]:
        """Return selected Paper models persisted in SQLite for the given section."""
        return self.db.get_selected_papers(section=section)

    def select_paper(self, paper_id: str, section: str = DEFAULT_SECTION) -> None:
        """Select a saved paper for analysis, enforcing the maximum selection cap."""
        if self.db.get_paper(paper_id) is None:
            raise ValueError(f"Paper '{paper_id}' is not in the library.")
        current = self.db.get_selected_paper_ids(section=section)
        if paper_id in current:
            return
        if len(current) >= self.max_selected:
            raise SelectionLimitError(
                f"You can select at most {self.max_selected} papers for analysis. "
                "Unselect another paper first."
            )
        self.db.select_paper(paper_id, section=section)

    def unselect_paper(self, paper_id: str, section: str = DEFAULT_SECTION) -> None:
        """Remove a paper from the active analysis selection."""
        self.db.unselect_paper(paper_id, section=section)

    def toggle_selection(
        self,
        paper_id: str,
        selected: bool,
        section: str = DEFAULT_SECTION,
    ) -> None:
        """Set a paper's selection state in SQLite."""
        if selected:
            self.select_paper(paper_id, section=section)
        else:
            self.unselect_paper(paper_id, section=section)

    def set_selection(
        self,
        paper_ids: Sequence[str],
        section: str = DEFAULT_SECTION,
    ) -> None:
        """Replace the selected papers for a section while enforcing the maximum cap."""
        unique_ids = list(dict.fromkeys(paper_ids))
        if len(unique_ids) > self.max_selected:
            raise SelectionLimitError(
                f"You can select at most {self.max_selected} papers for analysis."
            )
        saved_ids = self.saved_paper_ids()
        missing = [pid for pid in unique_ids if pid not in saved_ids]
        if missing:
            raise ValueError(f"Cannot select unsaved paper(s): {', '.join(missing)}")
        self.db.set_selected_papers(unique_ids, section=section)
