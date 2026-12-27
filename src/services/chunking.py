# Word-based chunker creating 150-180 word overlapping chunks tagged with page and detected section.

from __future__ import annotations

import re
from typing import Optional, Sequence

from src.core.models import Chunk, Page, Paper
from src.services.pdf_extract import detect_heading_section

DEFAULT_MIN_WORDS = 150
DEFAULT_MAX_WORDS = 180
DEFAULT_OVERLAP_WORDS = 30


def _slice_words_to_chunks(
    text: str,
    *,
    paper_id: str,
    page: Optional[int],
    section: str,
    prefix: str,
    min_words: int = DEFAULT_MIN_WORDS,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[Chunk]:
    if min_words < 1 or max_words < min_words:
        raise ValueError("Require 1 <= min_words <= max_words.")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("Require 0 <= overlap_words < max_words.")

    words = text.split()
    if not words:
        return []

    if len(words) <= max_words:
        return [
            Chunk(
                id=f"{paper_id}:{prefix}:c000",
                paper_id=paper_id,
                page=page,
                section=section,
                text=" ".join(words),
            )
        ]

    step = max_words - overlap_words
    chunks: list[Chunk] = []
    start = 0
    chunk_idx = 0
    total = len(words)

    while start < total:
        end = min(start + max_words, total)
        chunk_words = words[start:end]
        chunks.append(
            Chunk(
                id=f"{paper_id}:{prefix}:c{chunk_idx:03d}",
                paper_id=paper_id,
                page=page,
                section=section,
                text=" ".join(chunk_words),
            )
        )
        chunk_idx += 1
        if end >= total:
            break
        start += step

    return chunks


def _split_page_by_section(
    page_text: str,
    initial_section: str,
) -> tuple[list[tuple[str, str]], str]:
    """Split a single page's text into (section, text) segments and return the trailing active section."""
    segments: list[tuple[str, list[str]]] = []
    current_section = initial_section

    blocks = re.split(r"\n\s*\n+", page_text.strip()) if page_text.strip() else []
    for block in blocks:
        for line in block.split("\n"):
            cleaned = line.strip()
            if not cleaned:
                continue
            detected = detect_heading_section(cleaned)
            if detected is not None:
                current_section = detected
                if not segments or segments[-1][0] != current_section:
                    segments.append((current_section, [cleaned]))
                else:
                    segments[-1][1].append(cleaned)
            else:
                if not segments or segments[-1][0] != current_section:
                    segments.append((current_section, [cleaned]))
                else:
                    segments[-1][1].append(cleaned)

    joined_segments = [(sec, " ".join(parts)) for sec, parts in segments if parts]
    return joined_segments, current_section


def chunk_pages(
    pages: Sequence[Page],
    *,
    paper_id: str,
    min_words: int = DEFAULT_MIN_WORDS,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[Chunk]:
    """Split extracted pages into overlapping chunks tagged with section, never crossing page boundaries."""
    all_chunks: list[Chunk] = []
    active_section = "Other"

    for page in sorted(pages, key=lambda p: p.page):
        segments, active_section = _split_page_by_section(page.text, active_section)
        if not segments:
            continue
        if len(segments) == 1:
            sec, seg_text = segments[0]
            all_chunks.extend(
                _slice_words_to_chunks(
                    seg_text,
                    paper_id=paper_id,
                    page=page.page,
                    section=sec,
                    prefix=f"p{page.page}",
                    min_words=min_words,
                    max_words=max_words,
                    overlap_words=overlap_words,
                )
            )
        else:
            for seg_idx, (sec, seg_text) in enumerate(segments):
                all_chunks.extend(
                    _slice_words_to_chunks(
                        seg_text,
                        paper_id=paper_id,
                        page=page.page,
                        section=sec,
                        prefix=f"p{page.page}:s{seg_idx}",
                        min_words=min_words,
                        max_words=max_words,
                        overlap_words=overlap_words,
                    )
                )
    return all_chunks


def chunk_abstract(
    paper: Paper,
    *,
    min_words: int = DEFAULT_MIN_WORDS,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[Chunk]:
    """Create abstract-only chunk(s) with page=None and section='Abstract'."""
    abstract = (paper.abstract or "").strip()
    if not abstract:
        return []
    return _slice_words_to_chunks(
        abstract,
        paper_id=paper.id,
        page=None,
        section="Abstract",
        prefix="abstract",
        min_words=min_words,
        max_words=max_words,
        overlap_words=overlap_words,
    )
