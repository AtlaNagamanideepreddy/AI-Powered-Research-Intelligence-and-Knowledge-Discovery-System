# Word-based chunker creating 150-180 word overlapping chunks strictly within single pages or abstracts.

from __future__ import annotations

from typing import Optional, Sequence

from src.core.models import Chunk, Page, Paper

DEFAULT_MIN_WORDS = 150
DEFAULT_MAX_WORDS = 180
DEFAULT_OVERLAP_WORDS = 30


def _slice_words_to_chunks(
    text: str,
    *,
    paper_id: str,
    page: Optional[int],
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
                text=" ".join(chunk_words),
            )
        )
        chunk_idx += 1
        if end >= total:
            break
        start += step

    return chunks


def chunk_pages(
    pages: Sequence[Page],
    *,
    paper_id: str,
    min_words: int = DEFAULT_MIN_WORDS,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[Chunk]:
    """Split extracted pages into overlapping chunks without ever crossing a page boundary."""
    all_chunks: list[Chunk] = []
    for page in sorted(pages, key=lambda p: p.page):
        all_chunks.extend(
            _slice_words_to_chunks(
                page.text,
                paper_id=paper_id,
                page=page.page,
                prefix=f"p{page.page}",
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
    """Create abstract-only chunk(s) with page=None when full text is unavailable."""
    abstract = (paper.abstract or "").strip()
    if not abstract:
        return []
    return _slice_words_to_chunks(
        abstract,
        paper_id=paper.id,
        page=None,
        prefix="abstract",
        min_words=min_words,
        max_words=max_words,
        overlap_words=overlap_words,
    )
