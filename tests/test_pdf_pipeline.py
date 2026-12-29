# Tests for PDF download, upload deduplication, PyMuPDF extraction, and page-bounded chunking using generated PDFs.

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Optional

import pymupdf
import pytest

from src.core.db import Database
from src.core.models import Page, Paper
from src.services.chunking import chunk_abstract, chunk_pages
from src.services.library import LibraryService
from src.services.pdf_download import (
    DuplicatePDFError,
    PDFDownloadError,
    download_open_access_pdf,
    validate_pdf_bytes,
)
from src.services.pdf_extract import (
    CorruptPDFError,
    EmptyPDFError,
    EncryptedPDFError,
    extract_pdf,
)


def _make_single_column_pdf(path: Path, pages_text: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page(width=595, height=842)
        page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), text, fontsize=11)
    raw = doc.tobytes()
    doc.close()
    path.write_bytes(raw)
    return raw


def _make_two_column_pdf(path: Path) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    # Full-width title block at the top.
    page.insert_textbox(
        pymupdf.Rect(40, 40, 560, 90),
        "A Two-Column Study on Retrieval Systems",
        fontsize=14,
    )
    # Left column text (x: 40..280).
    page.insert_textbox(
        pymupdf.Rect(40, 120, 280, 320),
        "LEFT_COL_START first paragraph with a hyphenated algo-\nrithm word across lines.",
        fontsize=11,
    )
    # Right column text (x: 320..560) at the same y coordinates.
    page.insert_textbox(
        pymupdf.Rect(320, 120, 560, 320),
        "RIGHT_COL_START second column follows after the left column.",
        fontsize=11,
    )
    raw = doc.tobytes()
    doc.close()
    path.write_bytes(raw)
    return raw


def _make_scanned_pdf(path: Path) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=200)
    # Minimal 2x2 RGB pixmap inserted as an image with no embedded text.
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 2, 2), False)
    pix.set_rect(pix.irect, (200, 200, 200))
    page.insert_image(pymupdf.Rect(20, 20, 180, 180), pixmap=pix)
    raw = doc.tobytes()
    doc.close()
    path.write_bytes(raw)
    return raw


def _make_encrypted_pdf(path: Path) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Secret content")
    doc.save(
        str(path),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="secret123",
        owner_pw="owner123",
    )
    doc.close()
    return path.read_bytes()


class _FakeDownloadResponse:
    def __init__(
        self,
        status_code: int,
        body: bytes = b"",
        headers: Optional[dict[str, str]] = None,
    ) -> None:
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}

    def iter_content(self, chunk_size: int = 65536):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i : i + chunk_size]

    def close(self) -> None:
        return None


def test_pdf_download_validation_magic_size_and_paywall(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    pdf_bytes = _make_single_column_pdf(pdf_path, ["Page one content."])
    expected_sha = hashlib.sha256(pdf_bytes).hexdigest()

    saved = download_open_access_pdf(
        "https://arxiv.org/pdf/2005.11401.pdf",
        tmp_path / "pdfs",
        http_get=lambda *a, **kw: _FakeDownloadResponse(200, pdf_bytes),
    )
    assert saved.sha256 == expected_sha
    assert Path(saved.path).exists()
    assert Path(saved.path).read_bytes() == pdf_bytes

    # Reject non-%PDF payload (e.g. HTML login page).
    with pytest.raises(PDFDownloadError, match="%PDF"):
        download_open_access_pdf(
            "https://example.org/paper.pdf",
            tmp_path / "pdfs",
            http_get=lambda *a, **kw: _FakeDownloadResponse(200, b"<html>Login required</html>"),
        )

    # Reject paywall / auth status codes without bypassing.
    with pytest.raises(PDFDownloadError, match="paywall|authorization"):
        download_open_access_pdf(
            "https://example.org/paywalled.pdf",
            tmp_path / "pdfs",
            http_get=lambda *a, **kw: _FakeDownloadResponse(403, b"Forbidden"),
        )

    # Enforce 25 MB limit (tested with custom max_bytes and real validate_pdf_bytes).
    with pytest.raises(PDFDownloadError, match="size limit"):
        validate_pdf_bytes(pdf_bytes, max_bytes=10)

    with pytest.raises(PDFDownloadError, match="size limit"):
        download_open_access_pdf(
            "https://example.org/huge.pdf",
            tmp_path / "pdfs",
            max_bytes=100,
            http_get=lambda *a, **kw: _FakeDownloadResponse(
                200, pdf_bytes, headers={"Content-Length": str(len(pdf_bytes))}
            ),
        )


def test_pdf_extract_two_column_dehyphenation_and_error_cases(tmp_path: Path) -> None:
    two_col_path = tmp_path / "two_col.pdf"
    _make_two_column_pdf(two_col_path)

    res = extract_pdf(two_col_path, paper_id="p-twocol")
    assert res.text_status == "full_text"
    assert len(res.pages) == 1
    assert res.pages[0].page == 1
    text = res.pages[0].text
    assert "A Two-Column Study on Retrieval Systems" in text
    assert "algorithm" in text
    assert "algo-\nrithm" not in text
    assert text.index("LEFT_COL_START") < text.index("RIGHT_COL_START")

    # Scanned PDF (image only, no text) with OCR disabled -> marked scanned
    scanned_path = tmp_path / "scanned.pdf"
    _make_scanned_pdf(scanned_path)
    scanned_res = extract_pdf(scanned_path, paper_id="p-scanned", enable_ocr=False)
    assert scanned_res.text_status == "scanned"
    assert scanned_res.pages == []
    assert scanned_res.ocr_used is False

    # Scanned PDF with Tesseract OCR callback -> extracted as full_text
    ocr_res = extract_pdf(
        scanned_path,
        paper_id="p-scanned-ocr",
        enable_ocr=True,
        ocr_fn=lambda _page: (
            "1. Introduction\n"
            "This scanned research paper evaluates retrieval-augmented generation on Natural Questions."
        ),
    )
    assert ocr_res.text_status == "full_text"
    assert ocr_res.ocr_used is True
    assert len(ocr_res.pages) == 1
    assert "retrieval-augmented generation" in ocr_res.pages[0].text

    # Encrypted PDF
    enc_path = tmp_path / "encrypted.pdf"
    _make_encrypted_pdf(enc_path)
    with pytest.raises(EncryptedPDFError):
        extract_pdf(enc_path, paper_id="p-enc")

    # Corrupt PDF
    corrupt_path = tmp_path / "corrupt.pdf"
    corrupt_path.write_bytes(b"%PDF-1.4\ncorrupted binary garbage")
    with pytest.raises(CorruptPDFError):
        extract_pdf(corrupt_path, paper_id="p-corrupt")

    # Empty 0-byte PDF
    empty_bytes_path = tmp_path / "empty_bytes.pdf"
    empty_bytes_path.write_bytes(b"")
    with pytest.raises(EmptyPDFError):
        extract_pdf(empty_bytes_path, paper_id="p-empty-0")

    # Blank page PDF (no text, no images)
    blank_pdf = tmp_path / "blank_page.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(str(blank_pdf))
    doc.close()
    with pytest.raises(EmptyPDFError):
        extract_pdf(blank_pdf, paper_id="p-blank")


def test_chunking_word_counts_overlap_and_page_boundaries() -> None:
    p1_words = [f"p1w{i}" for i in range(320)]
    p2_words = [f"p2w{i}" for i in range(210)]
    pages = [
        Page(paper_id="p1", page=1, text=" ".join(p1_words)),
        Page(paper_id="p1", page=2, text=" ".join(p2_words)),
    ]

    chunks = chunk_pages(pages, paper_id="p1")
    p1_chunks = [c for c in chunks if c.page == 1]
    p2_chunks = [c for c in chunks if c.page == 2]

    assert len(p1_chunks) == 2
    assert len(p2_chunks) == 2

    # First chunk of each page has 180 words (within 150-180) and 30-word overlap with next chunk.
    assert len(p1_chunks[0].text.split()) == 180
    assert p1_chunks[0].text.split()[-30:] == p1_chunks[1].text.split()[:30]
    assert len(p2_chunks[0].text.split()) == 180
    assert p2_chunks[0].text.split()[-30:] == p2_chunks[1].text.split()[:30]

    # Chunks never cross page boundaries.
    assert all("p2w" not in c.text for c in p1_chunks)
    assert all("p1w" not in c.text for c in p2_chunks)

    # Abstract-only chunks have page=None.
    abs_paper = Paper(
        id="abs-1",
        title="Abstract Only",
        abstract=" ".join(f"absw{i}" for i in range(40)),
        text_status="abstract_only",
    )
    abs_chunks = chunk_abstract(abs_paper)
    assert len(abs_chunks) == 1
    assert abs_chunks[0].page is None
    assert len(abs_chunks[0].text.split()) == 40


def test_library_upload_dedup_download_and_abstract_only_end_to_end(tmp_path: Path) -> None:
    db = Database(tmp_path / "step4.db")
    service = LibraryService(db)
    pdfs_dir = tmp_path / "pdfs"

    p1_text = " ".join(f"alpha{i}" for i in range(190))
    p2_text = " ".join(f"beta{i}" for i in range(190))
    pdf_bytes = _make_single_column_pdf(tmp_path / "gen.pdf", [p1_text, p2_text])

    # 1. Upload with custom editable title.
    res = service.ingest_uploaded_pdf(
        "my_uploaded_paper.pdf",
        pdf_bytes,
        title="Custom Editable Title",
        pdfs_dir=pdfs_dir,
    )
    assert res.paper.title == "Custom Editable Title"
    assert res.paper.text_status == "full_text"
    assert res.page_count == 2
    assert res.chunk_count == 4

    pages = service.get_pages(res.paper.id)
    assert [p.page for p in pages] == [1, 2]
    chunks = service.get_chunks(res.paper.id)
    assert all(c.page in {1, 2} for c in chunks)
    assert all("beta" not in c.text for c in chunks if c.page == 1)
    assert all("alpha" not in c.text for c in chunks if c.page == 2)

    # 2. Duplicate SHA-256 upload must be rejected.
    with pytest.raises(DuplicatePDFError):
        service.ingest_uploaded_pdf(
            "renamed_copy.pdf",
            pdf_bytes,
            title="Duplicate Copy",
            pdfs_dir=pdfs_dir,
        )

    # 3. Online paper with no PDF URL falls back to abstract_only with page=None chunk.
    online_abs = Paper(
        id="online-abs",
        title="Online Abstract Paper",
        abstract="This paper only exposes an abstract.",
        sources=["openalex"],
    )
    service.add_paper(online_abs)
    abs_res = service.download_and_extract_paper("online-abs", pdfs_dir=pdfs_dir)
    assert abs_res.paper.text_status == "abstract_only"
    abs_chunks = service.get_chunks("online-abs")
    assert len(abs_chunks) == 1
    assert abs_chunks[0].page is None

    # 4. Online paper with a valid open-access PDF downloads and extracts pages/chunks.
    online_pdf_bytes = _make_single_column_pdf(
        tmp_path / "online.pdf",
        ["Online page one text.", "Online page two text."],
    )
    online_paper = Paper(
        id="online-pdf",
        title="Online Full PDF Paper",
        pdf_url="https://arxiv.org/pdf/2401.00001.pdf",
        sources=["arxiv"],
    )
    service.add_paper(online_paper)
    dl_res = service.download_and_extract_paper(
        "online-pdf",
        pdfs_dir=pdfs_dir,
        http_get=lambda *a, **kw: _FakeDownloadResponse(200, online_pdf_bytes),
    )
    assert dl_res.paper.text_status == "full_text"
    assert dl_res.page_count == 2
    assert dl_res.chunk_count == 2
    assert [c.page for c in service.get_chunks("online-pdf")] == [1, 2]
