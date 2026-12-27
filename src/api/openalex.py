# OpenAlex API client for searching works and rebuilding abstracts from inverted indexes.

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Optional

from src.api.base import (
    BaseAPIClient,
    collapse_whitespace,
    normalize_arxiv_id,
    normalize_doi,
)
from src.core.db import Database
from src.core.models import Paper

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
OPENALEX_SOURCE = "openalex"
OPENALEX_MIN_INTERVAL_SECONDS = 0.1
OPENALEX_MAX_PER_PAGE = 100


def reconstruct_abstract(inverted_index: Optional[Mapping[str, list[int]]]) -> Optional[str]:
    """Rebuild plaintext abstract from an OpenAlex abstract_inverted_index dictionary."""
    if not inverted_index or not isinstance(inverted_index, Mapping):
        return None
    positioned_words: dict[int, str] = {}
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int) and pos >= 0:
                positioned_words[pos] = str(word)
    if not positioned_words:
        return None
    max_pos = max(positioned_words.keys())
    tokens = [positioned_words[idx] for idx in range(max_pos + 1) if idx in positioned_words]
    return collapse_whitespace(" ".join(tokens))


def _extract_pdf_url(work: Mapping[str, Any]) -> Optional[str]:
    best_oa = work.get("best_oa_location")
    if isinstance(best_oa, Mapping):
        pdf_url = collapse_whitespace(best_oa.get("pdf_url"))
        if pdf_url:
            return pdf_url

    primary = work.get("primary_location")
    if isinstance(primary, Mapping) and primary.get("is_oa"):
        pdf_url = collapse_whitespace(primary.get("pdf_url"))
        if pdf_url:
            return pdf_url

    locations = work.get("locations")
    if isinstance(locations, list):
        for loc in locations:
            if isinstance(loc, Mapping) and loc.get("is_oa"):
                pdf_url = collapse_whitespace(loc.get("pdf_url"))
                if pdf_url:
                    return pdf_url
    return None


def _extract_authors(work: Mapping[str, Any]) -> list[str]:
    authors: list[str] = []
    seen: set[str] = set()
    for authorship in work.get("authorships") or []:
        if not isinstance(authorship, Mapping):
            continue
        author = authorship.get("author")
        if not isinstance(author, Mapping):
            continue
        name = collapse_whitespace(author.get("display_name"))
        if name and name.lower() not in seen:
            seen.add(name.lower())
            authors.append(name)
    return authors


def _extract_topics(work: Mapping[str, Any]) -> list[str]:
    topics: list[str] = []
    seen: set[str] = set()
    for topic in work.get("topics") or []:
        if not isinstance(topic, Mapping):
            continue
        name = collapse_whitespace(topic.get("display_name"))
        if name and name.lower() not in seen:
            seen.add(name.lower())
            topics.append(name)
    return topics


def _parse_year(raw_year: Any) -> Optional[int]:
    if raw_year is None:
        return None
    try:
        year = int(raw_year)
    except (TypeError, ValueError):
        return None
    return year if year > 0 else None


def _build_paper_id(
    work: Mapping[str, Any],
    doi: Optional[str],
    arxiv_id: Optional[str],
    title: str,
) -> str:
    if doi:
        return f"doi:{doi}"
    if arxiv_id:
        return f"arxiv:{arxiv_id}"
    raw_id = collapse_whitespace(work.get("id"))
    if raw_id:
        short_id = raw_id.rstrip("/").split("/")[-1]
        if short_id:
            return f"openalex:{short_id}"
    digest = hashlib.sha256(title.encode("utf-8")).hexdigest()[:16]
    return f"openalex:{digest}"


def parse_openalex_response(payload: Mapping[str, Any]) -> list[Paper]:
    """Convert an OpenAlex /works JSON payload into Paper models."""
    results = payload.get("results") or []
    if not isinstance(results, list):
        return []

    papers: list[Paper] = []
    for work in results:
        if not isinstance(work, Mapping):
            continue
        title = collapse_whitespace(work.get("title") or work.get("display_name"))
        if not title:
            continue

        doi = normalize_doi(work.get("doi"))
        ids = work.get("ids")
        arxiv_id = None
        if isinstance(ids, Mapping):
            arxiv_id = normalize_arxiv_id(ids.get("arxiv"))
            if not doi:
                doi = normalize_doi(ids.get("doi"))

        paper = Paper(
            id=_build_paper_id(work, doi, arxiv_id, title),
            title=title,
            authors=_extract_authors(work),
            year=_parse_year(work.get("publication_year")),
            abstract=reconstruct_abstract(work.get("abstract_inverted_index")),
            doi=doi,
            arxiv_id=arxiv_id,
            topics=_extract_topics(work),
            sources=[OPENALEX_SOURCE],
            pdf_url=_extract_pdf_url(work),
            text_status="metadata_only",
        )
        papers.append(paper)
    return papers


def search(
    query: str,
    limit: int = 10,
    *,
    api_key: Optional[str] = None,
    db: Optional[Database] = None,
    client: Optional[BaseAPIClient] = None,
) -> list[Paper]:
    """Search OpenAlex works matching query and return mapped Paper objects."""
    cleaned_query = collapse_whitespace(query)
    if not cleaned_query:
        return []

    per_page = min(max(1, int(limit)), OPENALEX_MAX_PER_PAGE)
    params: dict[str, Any] = {
        "search": cleaned_query,
        "per_page": per_page,
    }
    if api_key and api_key.strip():
        params["api_key"] = api_key.strip()

    http_client = client or BaseAPIClient(
        OPENALEX_SOURCE,
        min_interval=OPENALEX_MIN_INTERVAL_SECONDS,
        db=db,
    )
    payload = http_client.get(OPENALEX_WORKS_URL, params=params, response_type="json")
    if not isinstance(payload, Mapping):
        return []
    return parse_openalex_response(payload)
