# Open-access PDF downloader and local upload validator enforcing %PDF header, 25 MB cap, and SHA-256 deduplication.

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable, Optional, Union
from urllib.parse import urlparse

import requests
from pydantic import BaseModel

MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB
DOWNLOAD_TIMEOUT_SECONDS = 30.0
DOWNLOAD_CHUNK_SIZE = 64 * 1024
PDF_MAGIC = b"%PDF"
DEFAULT_USER_AGENT = "ResearchIntelligenceDiscoverySystem/1.0"


class PDFDownloadError(RuntimeError):
    """Raised when downloading or validating a PDF fails."""


class DuplicatePDFError(PDFDownloadError):
    """Raised when a PDF has the same SHA-256 hash as an already saved PDF."""

    def __init__(self, sha256: str, existing_paper_id: str) -> None:
        self.sha256 = sha256
        self.existing_paper_id = existing_paper_id
        super().__init__(
            f"Duplicate PDF detected (SHA-256 {sha256[:12]}... matches existing paper '{existing_paper_id}')."
        )


class SavedPDF(BaseModel):
    """Location, size, and SHA-256 hash of a validated local PDF file."""

    path: str
    sha256: str
    size_bytes: int


def _validate_pdf_url(pdf_url: str) -> str:
    cleaned = (pdf_url or "").strip()
    if not cleaned:
        raise PDFDownloadError("No open-access PDF URL is available for this paper.")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise PDFDownloadError(f"Unsupported PDF URL scheme or host: '{cleaned}'.")
    return cleaned


def validate_pdf_bytes(raw_bytes: bytes, *, max_bytes: int = MAX_PDF_BYTES) -> str:
    """Validate non-empty PDF magic bytes and size limit, returning its SHA-256 hex digest."""
    if not raw_bytes:
        raise PDFDownloadError("PDF file is empty (0 bytes).")
    if len(raw_bytes) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise PDFDownloadError(f"PDF exceeds the {limit_mb:.0f} MB size limit.")
    if not raw_bytes.startswith(PDF_MAGIC):
        raise PDFDownloadError(
            "File is not a valid PDF (missing %PDF header; may be an HTML or paywall page)."
        )
    return hashlib.sha256(raw_bytes).hexdigest()


def save_pdf_bytes(
    raw_bytes: bytes,
    pdfs_dir: Union[Path, str],
    *,
    max_bytes: int = MAX_PDF_BYTES,
) -> SavedPDF:
    """Validate PDF bytes and save them atomically under pdfs_dir using the SHA-256 digest."""
    sha256 = validate_pdf_bytes(raw_bytes, max_bytes=max_bytes)
    target_dir = Path(pdfs_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / f"{sha256[:16]}.pdf"
    if not target_path.exists():
        tmp_path = target_dir / f".{sha256[:16]}.tmp"
        tmp_path.write_bytes(raw_bytes)
        tmp_path.replace(target_path)
    return SavedPDF(path=str(target_path), sha256=sha256, size_bytes=len(raw_bytes))


def derive_title_from_filename(filename: str) -> str:
    """Derive a clean default paper title from an uploaded PDF filename."""
    stem = Path(filename).stem.replace("_", " ").replace("-", " ")
    cleaned = " ".join(stem.split()).strip()
    return cleaned or "Untitled PDF"


def download_open_access_pdf(
    pdf_url: str,
    pdfs_dir: Union[Path, str],
    *,
    max_bytes: int = MAX_PDF_BYTES,
    timeout: float = DOWNLOAD_TIMEOUT_SECONDS,
    http_get: Optional[Callable[..., Any]] = None,
) -> SavedPDF:
    """Download an open-access PDF URL strictly without bypassing paywalls or auth."""
    url = _validate_pdf_url(pdf_url)
    getter = http_get or requests.get

    try:
        response = getter(
            url,
            stream=True,
            timeout=timeout,
            allow_redirects=True,
            headers={"User-Agent": DEFAULT_USER_AGENT},
        )
    except requests.RequestException as exc:
        raise PDFDownloadError(f"Could not download PDF: {exc}") from None

    try:
        status = int(response.status_code)
        if status in {401, 402, 403}:
            raise PDFDownloadError(
                f"PDF requires authorization or is behind a paywall (HTTP {status}). "
                "Upload the PDF manually if you have permission."
            )
        if status >= 400:
            raise PDFDownloadError(f"PDF download failed with HTTP {status}.")

        content_length = response.headers.get("Content-Length") if response.headers else None
        if content_length:
            try:
                declared_size = int(content_length)
            except ValueError:
                declared_size = 0
            if declared_size > max_bytes:
                limit_mb = max_bytes / (1024 * 1024)
                raise PDFDownloadError(
                    f"PDF exceeds the {limit_mb:.0f} MB size limit (reported {declared_size} bytes)."
                )

        buffer = bytearray()
        for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
            if not chunk:
                continue
            buffer.extend(chunk)
            if len(buffer) > max_bytes:
                limit_mb = max_bytes / (1024 * 1024)
                raise PDFDownloadError(f"PDF exceeds the {limit_mb:.0f} MB size limit.")
            if len(buffer) >= len(PDF_MAGIC) and not bytes(buffer[: len(PDF_MAGIC)]).startswith(
                PDF_MAGIC
            ):
                raise PDFDownloadError(
                    "Downloaded file is not a valid PDF (missing %PDF header; may be an HTML or paywall page)."
                )
    finally:
        close_fn = getattr(response, "close", None)
        if callable(close_fn):
            close_fn()

    return save_pdf_bytes(bytes(buffer), pdfs_dir, max_bytes=max_bytes)
