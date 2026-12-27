# Semantic Scholar Graph API client for searching papers with optional API key header.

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

SEMANTIC_SCHOLAR_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
SEMANTIC_SCHOLAR_SOURCE = "semantic_scholar"
SEMANTIC_SCHOLAR_FIELDS = "title,abstract,year,authors,externalIds,openAccessPdf"
SEMANTIC_SCHOLAR_MIN_INTERVAL_SECONDS = 1.0
SEMANTIC_SCHOLAR_MAX_LIMIT = 100


def _extract_authors(item: Mapping[str, Any]) -> list[str]:
    authors: list[str] = []
    seen: set[str] = set()
    for author in item.get("authors") or []:
        if not isinstance(author, Mapping):
            continue
        name = collapse_whitespace(author.get("name"))
        if name and name.lower() not in seen:
            seen.add(name.lower())
            authors.append(name)
    return authors


def _extract_external_ids(item: Mapping[str, Any]) -> tuple[Optional[str], Optional[str]]:
    external = item.get("externalIds")
    if not isinstance(external, Mapping):
        return None, None
    lower_map = {str(k).lower(): v for k, v in external.items()}
    doi = normalize_doi(lower_map.get("doi"))
    arxiv_id = normalize_arxiv_id(lower_map.get("arxiv"))
    return doi, arxiv_id


def _extract_pdf_url(item: Mapping[str, Any]) -> Optional[str]:
    oa_pdf = item.get("openAccessPdf")
    if isinstance(oa_pdf, Mapping):
        return collapse_whitespace(oa_pdf.get("url"))
    return None


def _parse_year(raw_year: Any) -> Optional[int]:
    if raw_year is None:
        return None
    try:
        year = int(raw_year)
    except (TypeError, ValueError):
        return None
    return year if year > 0 else None


def _build_paper_id(
    item: Mapping[str, Any],
    doi: Optional[str],
    arxiv_id: Optional[str],
    title: str,
) -> str:
    if doi:
        return f"doi:{doi}"
    if arxiv_id:
        return f"arxiv:{arxiv_id}"
    paper_id = collapse_whitespace(item.get("paperId"))
    if paper_id:
        return f"s2:{paper_id}"
    digest = hashlib.sha256(title.encode("utf-8")).hexdigest()[:16]
    return f"s2:{digest}"


def parse_semantic_scholar_response(payload: Mapping[str, Any]) -> list[Paper]:
    """Convert a Semantic Scholar /paper/search JSON payload into Paper models."""
    rows = payload.get("data") or []
    if not isinstance(rows, list):
        return []

    papers: list[Paper] = []
    for item in rows:
        if not isinstance(item, Mapping):
            continue
        title = collapse_whitespace(item.get("title"))
        if not title:
            continue

        doi, arxiv_id = _extract_external_ids(item)
        paper = Paper(
            id=_build_paper_id(item, doi, arxiv_id, title),
            title=title,
            authors=_extract_authors(item),
            year=_parse_year(item.get("year")),
            abstract=collapse_whitespace(item.get("abstract")),
            doi=doi,
            arxiv_id=arxiv_id,
            topics=[],
            sources=[SEMANTIC_SCHOLAR_SOURCE],
            pdf_url=_extract_pdf_url(item),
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
    """Search Semantic Scholar papers matching query and return mapped Paper objects."""
    cleaned_query = collapse_whitespace(query)
    if not cleaned_query:
        return []

    params: dict[str, Any] = {
        "query": cleaned_query,
        "limit": min(max(1, int(limit)), SEMANTIC_SCHOLAR_MAX_LIMIT),
        "fields": SEMANTIC_SCHOLAR_FIELDS,
    }
    headers: dict[str, str] = {}
    if api_key and api_key.strip():
        headers["x-api-key"] = api_key.strip()

    http_client = client or BaseAPIClient(
        SEMANTIC_SCHOLAR_SOURCE,
        min_interval=SEMANTIC_SCHOLAR_MIN_INTERVAL_SECONDS,
        db=db,
    )
    payload = http_client.get(
        SEMANTIC_SCHOLAR_SEARCH_URL,
        params=params,
        headers=headers or None,
        response_type="json",
    )
    if not isinstance(payload, Mapping):
        return []
    return parse_semantic_scholar_response(payload)
