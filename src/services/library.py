# Library service managing saved papers, separate upload/online sections, PDF ingestion, and exports.

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

from pydantic import BaseModel

from src.api.base import normalize_title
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
SECTION_UPLOAD = "upload"
SECTION_ONLINE = "online"
SECTION_BOTH = "both"
VALID_SECTIONS = (SECTION_UPLOAD, SECTION_ONLINE, SECTION_BOTH)
DEFAULT_SECTION = SECTION_ONLINE


class SelectionLimitError(ValueError):
    """Raised when selecting a paper would exceed the maximum allowed count."""


class IngestResult(BaseModel):
    """Summary returned after uploading, downloading, or extracting a paper."""

    paper: Paper
    page_count: int = 0
    chunk_count: int = 0
    warning: Optional[str] = None


class TitleDuplicatePair(BaseModel):
    """Pair of an uploaded paper and an online paper that share the same normalized title."""

    normalized_title: str
    upload_paper: Paper
    online_paper: Paper


class LibraryService:
    """Provides CRUD, PDF ingestion, section-isolated selections, and exports over SQLite."""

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

    def list_papers(self, section: str = SECTION_BOTH) -> list[Paper]:
        """Return saved papers filtered by section ('upload', 'online', or 'both')."""
        if section not in VALID_SECTIONS:
            raise ValueError(f"Invalid section: '{section}'. Expected one of {VALID_SECTIONS}.")
        if section == SECTION_BOTH:
            return self.db.list_papers()
        return self.db.list_papers(origin=section)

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
        """Validate, deduplicate, save, extract, and chunk an uploaded PDF (origin='upload')."""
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
                try:
                    saved_path.unlink(missing_ok=True)
                except OSError:
                    pass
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
            origin="upload",
            pdf_path=saved.path,
            pdf_sha256=saved.sha256,
            text_status=extraction.text_status,
        )
        self.db.save_paper(paper)
        self.db.replace_pages_and_chunks(paper_id, extraction.pages, chunks)

        warning = (
            extraction.ocr_error
            or "PDF appears to be scanned (little or no embedded text) and OCR could not extract text."
            if extraction.text_status == "scanned"
            else ("Extracted text using Tesseract OCR." if extraction.ocr_used else None)
        )
        return IngestResult(
            paper=paper,
            page_count=len(extraction.pages),
            chunk_count=len(chunks),
            warning=warning,
        )

    def attach_pdf_to_paper(
        self,
        paper_id: str,
        raw_bytes: bytes,
        *,
        pdfs_dir: Union[Path, str] = Path("data/pdfs"),
    ) -> IngestResult:
        """Attach a local PDF to an existing paper while preserving its origin (e.g. 'online')."""
        paper = self.db.get_paper(paper_id)
        if paper is None:
            raise ValueError(f"Paper '{paper_id}' is not in the library.")

        sha256 = validate_pdf_bytes(raw_bytes)
        existing = self.db.get_paper_by_sha256(sha256)
        if existing is not None and existing.id != paper.id:
            raise DuplicatePDFError(sha256, existing.id)

        saved = save_pdf_bytes(raw_bytes, pdfs_dir)
        saved_path = Path(saved.path)
        try:
            extraction = extract_pdf(saved_path, paper_id=paper.id)
        except Exception:
            if saved_path.exists() and self.db.get_paper_by_sha256(sha256) is None:
                try:
                    saved_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

        chunks = (
            chunk_pages(extraction.pages, paper_id=paper.id)
            if extraction.text_status == "full_text"
            else []
        )
        updated = paper.model_copy(
            update={
                "origin": paper.origin,
                "pdf_path": saved.path,
                "pdf_sha256": saved.sha256,
                "text_status": extraction.text_status,
            }
        )
        self.db.save_paper(updated)
        self.db.replace_pages_and_chunks(paper.id, extraction.pages, chunks)
        warning = (
            extraction.ocr_error
            or "PDF appears to be scanned (little or no embedded text) and OCR could not extract text."
            if extraction.text_status == "scanned"
            else ("Extracted text using Tesseract OCR." if extraction.ocr_used else None)
        )
        return IngestResult(
            paper=updated,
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
            extraction.ocr_error
            or "PDF appears to be scanned (little or no embedded text) and OCR could not extract text."
            if extraction.text_status == "scanned"
            else ("Extracted text using Tesseract OCR." if extraction.ocr_used else None)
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

    def reprocess_existing_papers(self) -> int:
        """Re-extract or re-chunk existing saved papers so every chunk carries a section label."""
        count = 0
        for paper in self.db.list_papers():
            if paper.pdf_path and Path(paper.pdf_path).exists():
                self.extract_local_paper_pdf(paper.id)
                count += 1
            elif paper.text_status == "full_text":
                pages = self.db.get_pages(paper.id)
                if pages:
                    chunks = chunk_pages(pages, paper_id=paper.id)
                    self.db.replace_pages_and_chunks(paper.id, pages, chunks)
                    count += 1
            elif paper.text_status == "abstract_only" and (paper.abstract or "").strip():
                chunks = chunk_abstract(paper)
                self.db.replace_pages_and_chunks(paper.id, [], chunks)
                count += 1
        return count

    def download_and_extract_paper(
        self,
        paper_id: str,
        *,
        pdfs_dir: Union[Path, str] = Path("data/pdfs"),
        http_get: Optional[Callable[..., Any]] = None,
        fallback_to_abstract: bool = True,
    ) -> IngestResult:
        """Download an online paper's open-access PDF, extract text, and chunk it while preserving origin."""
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
                "origin": paper.origin,
                "pdf_path": saved.path,
                "pdf_sha256": saved.sha256,
                "text_status": extraction.text_status,
            }
        )
        self.db.save_paper(updated)
        self.db.replace_pages_and_chunks(paper.id, extraction.pages, chunks)
        warning = (
            extraction.ocr_error
            or "PDF appears to be scanned (little or no embedded text) and OCR could not extract text."
            if extraction.text_status == "scanned"
            else ("Extracted text using Tesseract OCR." if extraction.ocr_used else None)
        )
        return IngestResult(
            paper=updated,
            page_count=len(extraction.pages),
            chunk_count=len(chunks),
            warning=warning,
        )

    # --- Section-isolated selections ---

    def _validate_section(self, section: str) -> str:
        if section not in VALID_SECTIONS:
            raise ValueError(f"Invalid section: '{section}'. Expected one of {VALID_SECTIONS}.")
        return section

    def get_selected_ids(self, section: str = DEFAULT_SECTION) -> list[str]:
        """Return selected paper IDs for 'upload', 'online', or 'both'."""
        sec = self._validate_section(section)
        if sec == SECTION_BOTH:
            upload_ids = self.db.get_selected_paper_ids(section=SECTION_UPLOAD)
            online_ids = self.db.get_selected_paper_ids(section=SECTION_ONLINE)
            return list(dict.fromkeys([*upload_ids, *online_ids]))
        return [p.id for p in self.get_selected_papers(section=sec)]

    def get_selected_papers(self, section: str = DEFAULT_SECTION) -> list[Paper]:
        """Return selected Paper models strictly belonging to the requested section."""
        sec = self._validate_section(section)
        if sec == SECTION_BOTH:
            uploads = [
                p
                for p in self.db.get_selected_papers(section=SECTION_UPLOAD)
                if p.origin == SECTION_UPLOAD
            ]
            onlines = [
                p
                for p in self.db.get_selected_papers(section=SECTION_ONLINE)
                if p.origin == SECTION_ONLINE
            ]
            return [*uploads, *onlines]
        return [
            p
            for p in self.db.get_selected_papers(section=sec)
            if p.origin == sec
        ]

    def get_analysis_papers(self, section: str = DEFAULT_SECTION) -> list[Paper]:
        """Return selected papers for analysis, enforcing the combined 20-paper cap."""
        papers = self.get_selected_papers(section=section)
        if len(papers) > self.max_selected:
            raise SelectionLimitError(
                f"Combined selection has {len(papers)} papers, exceeding the {self.max_selected}-paper limit. "
                "Unselect some papers before running analysis."
            )
        return papers

    def select_paper(self, paper_id: str, section: Optional[str] = None) -> None:
        """Select a saved paper in its origin section, enforcing the max-20 cap."""
        paper = self.db.get_paper(paper_id)
        if paper is None:
            raise ValueError(f"Paper '{paper_id}' is not in the library.")

        target_section = paper.origin if section in (None, SECTION_BOTH) else self._validate_section(section)
        if paper.origin != target_section:
            raise ValueError(
                f"Paper '{paper.title}' has origin '{paper.origin}' and cannot be selected in '{target_section}'."
            )

        current_section_ids = self.db.get_selected_paper_ids(section=target_section)
        if paper_id in current_section_ids:
            return

        if section == SECTION_BOTH:
            combined_ids = self.get_selected_ids(SECTION_BOTH)
            if len(combined_ids) >= self.max_selected:
                raise SelectionLimitError(
                    f"You can select at most {self.max_selected} papers combined across uploads and online papers."
                )
        elif len(current_section_ids) >= self.max_selected:
            raise SelectionLimitError(
                f"You can select at most {self.max_selected} papers in this section. "
                "Unselect another paper first."
            )

        self.db.select_paper(paper_id, section=target_section)

    def unselect_paper(self, paper_id: str, section: Optional[str] = None) -> None:
        """Remove a paper from the active section's selection."""
        if section in (None, SECTION_BOTH):
            self.db.unselect_paper(paper_id, section=SECTION_UPLOAD)
            self.db.unselect_paper(paper_id, section=SECTION_ONLINE)
            return
        sec = self._validate_section(section)
        self.db.unselect_paper(paper_id, section=sec)

    def toggle_selection(
        self,
        paper_id: str,
        selected: bool,
        section: str = DEFAULT_SECTION,
    ) -> None:
        """Set a paper's selection state in SQLite for the active section."""
        if selected:
            self.select_paper(paper_id, section=section)
        else:
            self.unselect_paper(paper_id, section=section)

    def set_selection(
        self,
        paper_ids: Sequence[str],
        section: str = DEFAULT_SECTION,
    ) -> None:
        """Replace the selected papers for a section while enforcing origin and max-20 limits."""
        sec = self._validate_section(section)
        unique_ids = list(dict.fromkeys(paper_ids))
        if len(unique_ids) > self.max_selected:
            raise SelectionLimitError(
                f"You can select at most {self.max_selected} papers for analysis."
            )

        papers_by_id = {p.id: p for p in self.db.list_papers()}
        missing = [pid for pid in unique_ids if pid not in papers_by_id]
        if missing:
            raise ValueError(f"Cannot select unsaved paper(s): {', '.join(missing)}")

        if sec == SECTION_BOTH:
            upload_ids = [pid for pid in unique_ids if papers_by_id[pid].origin == SECTION_UPLOAD]
            online_ids = [pid for pid in unique_ids if papers_by_id[pid].origin == SECTION_ONLINE]
            self.db.set_selected_papers(upload_ids, section=SECTION_UPLOAD)
            self.db.set_selected_papers(online_ids, section=SECTION_ONLINE)
            return

        wrong_origin = [pid for pid in unique_ids if papers_by_id[pid].origin != sec]
        if wrong_origin:
            raise ValueError(
                f"Paper(s) {wrong_origin} do not belong to section '{sec}'."
            )
        self.db.set_selected_papers(unique_ids, section=sec)

    # --- Duplicate title detection in Both & CSV export ---

    def find_title_duplicates(self, *, selected_only: bool = False) -> list[TitleDuplicatePair]:
        """Find pairs of uploaded and online papers that share the same normalized title."""
        if selected_only:
            uploads = self.get_selected_papers(SECTION_UPLOAD)
            onlines = self.get_selected_papers(SECTION_ONLINE)
        else:
            uploads = self.list_papers(SECTION_UPLOAD)
            onlines = self.list_papers(SECTION_ONLINE)

        online_by_title: dict[str, list[Paper]] = {}
        for online_paper in onlines:
            norm = normalize_title(online_paper.title)
            if norm:
                online_by_title.setdefault(norm, []).append(online_paper)

        pairs: list[TitleDuplicatePair] = []
        for upload_paper in uploads:
            norm = normalize_title(upload_paper.title)
            if not norm or norm not in online_by_title:
                continue
            for online_paper in online_by_title[norm]:
                pairs.append(
                    TitleDuplicatePair(
                        normalized_title=norm,
                        upload_paper=upload_paper,
                        online_paper=online_paper,
                    )
                )
        return pairs

    def keep_one_duplicate(self, keep_paper_id: str, drop_paper_id: str) -> None:
        """Keep one paper from a duplicate-title pair and remove the other from the library."""
        if keep_paper_id == drop_paper_id:
            raise ValueError("keep_paper_id and drop_paper_id must be different.")
        if self.db.get_paper(keep_paper_id) is None:
            raise ValueError(f"Paper '{keep_paper_id}' is not in the library.")
        self.remove_paper(drop_paper_id)

    @staticmethod
    def export_papers_csv(papers: Sequence[Paper]) -> str:
        """Serialize papers to CSV including the origin column."""
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(
            [
                "id",
                "title",
                "authors",
                "year",
                "origin",
                "sources",
                "text_status",
                "doi",
                "arxiv_id",
                "pdf_url",
            ]
        )
        for paper in papers:
            writer.writerow(
                [
                    paper.id,
                    paper.title,
                    "; ".join(paper.authors),
                    paper.year if paper.year is not None else "",
                    paper.origin,
                    "; ".join(paper.sources),
                    paper.text_status,
                    paper.doi or "",
                    paper.arxiv_id or "",
                    paper.pdf_url or "",
                ]
            )
        return output.getvalue()
