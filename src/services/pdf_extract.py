# PyMuPDF page-by-page extractor with two-column reading order, dehyphenation, and status checks.

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Callable, Optional, Union

import pymupdf
from pydantic import BaseModel, Field

from src.core.models import Page, TextStatus

SCANNED_MIN_CHARS = 40
_GUTTER_MARGIN_RATIO = 0.08

_HEADING_PREFIX_RE = re.compile(
    r"^\s*(?:(?:\d+(?:\.\d+)*|[IVXLCDM]+|[A-Z])[\.\):]\s+|\d+(?:\.\d+)*\s+)"
)

_SECTION_SYNONYMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Abstract", ("abstract",)),
    ("Introduction", ("introduction", "overview")),
    ("Related work", ("related work", "related works", "background", "literature review", "prior work")),
    ("Method", ("method", "methods", "methodology", "approach", "proposed method", "proposed approach", "proposed system", "system architecture", "architecture")),
    ("Dataset", ("dataset", "datasets", "data", "data availability", "experimental setup", "corpus")),
    ("Results", ("results", "experiments", "experimental results", "evaluation", "findings")),
    ("Discussion", ("discussion", "analysis")),
    ("Limitations", ("limitations", "limitation", "threats to validity")),
    ("Future work", ("future work", "future directions", "future research")),
    ("Conclusion", ("conclusion", "conclusions", "concluding remarks", "summary")),
)


def detect_heading_section(line: str) -> Optional[str]:
    """Detect whether a short line is a standard academic section heading."""
    cleaned = re.sub(r"[ \t]+", " ", (line or "")).strip()
    if not cleaned or len(cleaned) > 80 or len(cleaned.split()) > 8:
        return None
    # Strip trailing colon or punctuation.
    stripped = _HEADING_PREFIX_RE.sub("", cleaned).rstrip(".:- ").strip().lower()
    if not stripped:
        return None
    for canonical, aliases in _SECTION_SYNONYMS:
        if stripped in aliases:
            return canonical
    return None


class PDFExtractionError(RuntimeError):
    """Base error raised when a PDF cannot be extracted cleanly."""


class EncryptedPDFError(PDFExtractionError):
    """Raised when a PDF requires a password to read."""


class CorruptPDFError(PDFExtractionError):
    """Raised when a PDF file is unreadable or structurally corrupt."""


class EmptyPDFError(PDFExtractionError):
    """Raised when a PDF has 0 bytes, 0 pages, or no text and no images."""


class ExtractionResult(BaseModel):
    """Extracted 1-indexed pages and detected text status for a single PDF."""

    paper_id: str
    text_status: TextStatus
    pages: list[Page] = Field(default_factory=list)
    ocr_used: bool = False
    ocr_error: Optional[str] = None


def clean_extracted_text(raw_text: str) -> str:
    """Join line-break hyphenated words and normalize whitespace without altering page text."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove Unicode soft hyphens across line breaks and standalone soft hyphens.
    text = re.sub(r"\u00ad\s*\n\s*", "", text)
    text = text.replace("\u00ad", "")
    # Join words split across a line break with a trailing hyphen (e.g., "algo-\nrithm").
    text = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", text)
    # Collapse single line breaks inside paragraphs while preserving blank-line breaks and heading lines.
    paragraphs = re.split(r"\n\s*\n+", text)
    cleaned_paragraphs: list[str] = []
    for para in paragraphs:
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in para.split("\n")]
        buffer: list[str] = []
        for ln in lines:
            if not ln:
                continue
            if detect_heading_section(ln) is not None:
                if buffer:
                    cleaned_paragraphs.append(" ".join(buffer))
                    buffer = []
                cleaned_paragraphs.append(ln)
            else:
                buffer.append(ln)
        if buffer:
            cleaned_paragraphs.append(" ".join(buffer))
    return "\n\n".join(cleaned_paragraphs)


def _has_vertical_overlap(
    left_blocks: list[tuple[float, float, float, float, str]],
    right_blocks: list[tuple[float, float, float, float, str]],
) -> bool:
    for _, ly0, _, ly1, _ in left_blocks:
        for _, ry0, _, ry1, _ in right_blocks:
            overlap = min(ly1, ry1) - max(ly0, ry0)
            if overlap > 0:
                return True
    return False


def _order_column_band(
    blocks: list[tuple[float, float, float, float, str]],
    page_width: float,
) -> list[tuple[float, float, float, float, str]]:
    if len(blocks) < 2:
        return sorted(blocks, key=lambda b: (b[1], b[0]))

    mid_x = page_width / 2.0
    margin = page_width * _GUTTER_MARGIN_RATIO
    left: list[tuple[float, float, float, float, str]] = []
    right: list[tuple[float, float, float, float, str]] = []
    center_wide: list[tuple[float, float, float, float, str]] = []

    for blk in blocks:
        x0, y0, x1, y1, _ = blk
        if x1 <= mid_x + margin:
            left.append(blk)
        elif x0 >= mid_x - margin:
            right.append(blk)
        else:
            center_wide.append(blk)

    if left and right and _has_vertical_overlap(left, right):
        ordered = sorted(left, key=lambda b: (b[1], b[0]))
        ordered.extend(sorted(right, key=lambda b: (b[1], b[0])))
        if center_wide:
            ordered.extend(sorted(center_wide, key=lambda b: (b[1], b[0])))
        return ordered

    return sorted(blocks, key=lambda b: (round(b[1], 1), b[0]))


def extract_page_text_reading_order(page: pymupdf.Page) -> str:
    """Extract text from a single PyMuPDF page respecting two-column reading order."""
    raw_blocks = page.get_text("blocks")
    text_blocks: list[tuple[float, float, float, float, str]] = []
    for blk in raw_blocks:
        if len(blk) < 7 or blk[6] != 0:
            continue
        text = str(blk[4] or "").strip()
        if not text:
            continue
        text_blocks.append((float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3]), text))

    if not text_blocks:
        return ""

    page_width = float(page.rect.width) if page.rect and page.rect.width else 0.0
    if page_width <= 0:
        ordered = sorted(text_blocks, key=lambda b: (round(b[1], 1), b[0]))
        return clean_extracted_text("\n\n".join(b[4] for b in ordered))

    mid_x = page_width / 2.0
    margin = page_width * _GUTTER_MARGIN_RATIO

    full_width = sorted(
        [b for b in text_blocks if b[0] < mid_x - margin and b[2] > mid_x + margin],
        key=lambda b: (b[1], b[0]),
    )
    non_full = [b for b in text_blocks if not (b[0] < mid_x - margin and b[2] > mid_x + margin)]

    left_all = [b for b in non_full if b[2] <= mid_x + margin]
    right_all = [b for b in non_full if b[0] >= mid_x - margin]

    # Single-column page: simple top-to-bottom reading order.
    if not (left_all and right_all and _has_vertical_overlap(left_all, right_all)):
        ordered = sorted(text_blocks, key=lambda b: (round(b[1], 1), b[0]))
        return clean_extracted_text("\n\n".join(b[4] for b in ordered))

    # Split into horizontal bands around full-width blocks (title/abstract, mid headers, footers).
    ordered_final: list[tuple[float, float, float, float, str]] = []
    remaining = list(non_full)
    for fw in full_width:
        fw_top = fw[1]
        above = [b for b in remaining if b[3] <= fw_top + 4.0]
        if above:
            ordered_final.extend(_order_column_band(above, page_width))
            above_ids = {id(b) for b in above}
            remaining = [b for b in remaining if id(b) not in above_ids]
        ordered_final.append(fw)
    if remaining:
        ordered_final.extend(_order_column_band(remaining, page_width))

    return clean_extracted_text("\n\n".join(b[4] for b in ordered_final))


def find_tesseract_tessdata() -> Optional[str]:
    """Locate the Tesseract tessdata directory from env, PATH, or standard install locations."""
    env_prefix = (os.environ.get("TESSDATA_PREFIX") or "").strip()
    if env_prefix:
        p = Path(env_prefix)
        if (p / "eng.traineddata").exists():
            return str(p)
        if (p / "tessdata" / "eng.traineddata").exists():
            return str(p / "tessdata")

    which_bin = shutil.which("tesseract")
    candidates: list[Path] = []
    if which_bin:
        bin_dir = Path(which_bin).resolve().parent
        candidates.extend([bin_dir / "tessdata", bin_dir.parent / "share" / "tessdata"])

    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates.extend(
        [
            Path(r"C:\Program Files\Tesseract-OCR\tessdata"),
            Path(r"C:\Program Files (x86)\Tesseract-OCR\tessdata"),
            Path(local_app) / "Programs" / "Tesseract-OCR" / "tessdata" if local_app else Path(),
            Path("/usr/share/tesseract-ocr/5/tessdata"),
            Path("/usr/share/tesseract-ocr/4.00/tessdata"),
            Path("/usr/share/tesseract-ocr/tessdata"),
            Path("/usr/share/tessdata"),
            Path("/opt/homebrew/share/tessdata"),
        ]
    )
    for cand in candidates:
        if cand and (cand / "eng.traineddata").exists():
            return str(cand)
    return None


def ocr_page_with_tesseract(
    page: pymupdf.Page,
    *,
    language: str = "eng",
    dpi: int = 300,
    tessdata: Optional[str] = None,
) -> str:
    """Run Tesseract OCR on a single PyMuPDF page and return cleaned text."""
    resolved_tessdata = tessdata or find_tesseract_tessdata()
    kwargs: dict[str, object] = {"language": language, "dpi": dpi, "full": True}
    if resolved_tessdata:
        kwargs["tessdata"] = resolved_tessdata
    tp = page.get_textpage_ocr(**kwargs)
    raw_text = page.get_text("text", textpage=tp)
    return clean_extracted_text(str(raw_text or ""))


def extract_pdf(
    pdf_path: Union[Path, str],
    *,
    paper_id: str,
    enable_ocr: bool = True,
    ocr_fn: Optional[Callable[[pymupdf.Page], str]] = None,
) -> ExtractionResult:
    """Extract text page by page (1-indexed), falling back to Tesseract OCR for scanned PDFs."""
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise CorruptPDFError(f"PDF file not found: '{path}'.")
    if path.stat().st_size == 0:
        raise EmptyPDFError("PDF file is empty (0 bytes).")

    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:
        raise CorruptPDFError(f"Could not open PDF file (corrupt or invalid PDF): {exc}") from None

    try:
        if doc.needs_pass:
            raise EncryptedPDFError(
                "PDF is password-protected or encrypted and cannot be extracted."
            )
        if doc.page_count == 0:
            raise EmptyPDFError("PDF contains no pages.")

        extracted_pages: list[Page] = []
        total_non_ws_chars = 0
        total_images = 0

        for idx in range(doc.page_count):
            page = doc.load_page(idx)
            page_num = idx + 1
            text = extract_page_text_reading_order(page)
            non_ws = len(re.sub(r"\s+", "", text))
            total_non_ws_chars += non_ws
            try:
                total_images += len(page.get_images())
            except Exception:
                pass
            if text:
                extracted_pages.append(Page(paper_id=paper_id, page=page_num, text=text))

        if total_non_ws_chars == 0 and total_images == 0:
            raise EmptyPDFError("PDF contains no extractable text or images.")

        if total_non_ws_chars < SCANNED_MIN_CHARS and total_images > 0:
            if not enable_ocr:
                return ExtractionResult(
                    paper_id=paper_id,
                    text_status="scanned",
                    pages=[],
                    ocr_used=False,
                )

            tessdata_dir = None if ocr_fn is not None else find_tesseract_tessdata()
            if ocr_fn is None and tessdata_dir is None:
                return ExtractionResult(
                    paper_id=paper_id,
                    text_status="scanned",
                    pages=[],
                    ocr_used=False,
                    ocr_error=(
                        "Tesseract OCR is not installed or tessdata was not found. "
                        "Install Tesseract OCR to extract scanned PDFs."
                    ),
                )

            ocr_pages: list[Page] = []
            ocr_chars = 0
            try:
                for idx in range(doc.page_count):
                    page = doc.load_page(idx)
                    page_num = idx + 1
                    ocr_text = (
                        clean_extracted_text(ocr_fn(page))
                        if ocr_fn is not None
                        else ocr_page_with_tesseract(page, tessdata=tessdata_dir)
                    )
                    ocr_chars += len(re.sub(r"\s+", "", ocr_text))
                    if ocr_text:
                        ocr_pages.append(Page(paper_id=paper_id, page=page_num, text=ocr_text))
            except Exception as exc:
                return ExtractionResult(
                    paper_id=paper_id,
                    text_status="scanned",
                    pages=[],
                    ocr_used=False,
                    ocr_error=f"Tesseract OCR failed: {exc}",
                )

            if ocr_chars >= SCANNED_MIN_CHARS and ocr_pages:
                return ExtractionResult(
                    paper_id=paper_id,
                    text_status="full_text",
                    pages=ocr_pages,
                    ocr_used=True,
                )
            return ExtractionResult(
                paper_id=paper_id,
                text_status="scanned",
                pages=[],
                ocr_used=False,
                ocr_error="Tesseract OCR found insufficient readable text in this scanned PDF.",
            )
    finally:
        doc.close()

    if total_non_ws_chars == 0:
        raise EmptyPDFError("PDF contains no extractable text.")

    return ExtractionResult(paper_id=paper_id, text_status="full_text", pages=extracted_pages)
