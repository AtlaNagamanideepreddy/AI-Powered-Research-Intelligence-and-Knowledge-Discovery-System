# arXiv Atom XML API client respecting the 3-second minimum interval between requests.

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from typing import Optional

from src.api.base import (
    APIError,
    BaseAPIClient,
    collapse_whitespace,
    normalize_arxiv_id,
    normalize_doi,
)
from src.core.db import Database
from src.core.models import Paper

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_SOURCE = "arxiv"
ARXIV_MIN_INTERVAL_SECONDS = 3.0

_ATOM_NS = "http://www.w3.org/2005/Atom"
_ARXIV_NS = "http://arxiv.org/schemas/atom"
_NS = {"atom": _ATOM_NS, "arxiv": _ARXIV_NS}


def _extract_year(published: Optional[str]) -> Optional[int]:
    if not published or len(published) < 4:
        return None
    try:
        year = int(published[:4])
    except ValueError:
        return None
    return year if year > 0 else None


def _extract_pdf_url(entry: ET.Element, arxiv_id: Optional[str]) -> Optional[str]:
    for link in entry.findall("atom:link", _NS):
        href = collapse_whitespace(link.attrib.get("href"))
        if not href:
            continue
        title = (link.attrib.get("title") or "").lower()
        link_type = (link.attrib.get("type") or "").lower()
        if title == "pdf" or link_type == "application/pdf":
            if href.startswith("http://arxiv.org/"):
                return "https://" + href[len("http://") :]
            return href
    if arxiv_id:
        return f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    return None


def _extract_authors(entry: ET.Element) -> list[str]:
    authors: list[str] = []
    seen: set[str] = set()
    for author_el in entry.findall("atom:author", _NS):
        name_el = author_el.find("atom:name", _NS)
        name = collapse_whitespace(name_el.text if name_el is not None else None)
        if name and name.lower() not in seen:
            seen.add(name.lower())
            authors.append(name)
    return authors


def _extract_topics(entry: ET.Element) -> list[str]:
    topics: list[str] = []
    seen: set[str] = set()
    for cat_el in entry.findall("atom:category", _NS):
        term = collapse_whitespace(cat_el.attrib.get("term"))
        if term and term.lower() not in seen:
            seen.add(term.lower())
            topics.append(term)
    return topics


def parse_arxiv_feed(xml_text: str) -> list[Paper]:
    """Parse an arXiv Atom XML feed string into Paper models."""
    if not xml_text or not xml_text.strip():
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise APIError(ARXIV_SOURCE, f"Invalid Atom XML response: {exc}") from None

    papers: list[Paper] = []
    for entry in root.findall("atom:entry", _NS):
        id_el = entry.find("atom:id", _NS)
        raw_id = collapse_whitespace(id_el.text if id_el is not None else None)
        title_el = entry.find("atom:title", _NS)
        title = collapse_whitespace(title_el.text if title_el is not None else None)

        if raw_id and "/api/errors" in raw_id:
            summary_el = entry.find("atom:summary", _NS)
            err_msg = collapse_whitespace(summary_el.text if summary_el is not None else None)
            raise APIError(ARXIV_SOURCE, err_msg or "arXiv API returned an error entry")

        if not title:
            continue

        summary_el = entry.find("atom:summary", _NS)
        abstract = collapse_whitespace(summary_el.text if summary_el is not None else None)
        published_el = entry.find("atom:published", _NS)
        year = _extract_year(published_el.text if published_el is not None else None)
        doi_el = entry.find("arxiv:doi", _NS)
        doi = normalize_doi(doi_el.text if doi_el is not None else None)
        arxiv_id = normalize_arxiv_id(raw_id)

        if doi:
            paper_id = f"doi:{doi}"
        elif arxiv_id:
            paper_id = f"arxiv:{arxiv_id}"
        else:
            digest = hashlib.sha256(title.encode("utf-8")).hexdigest()[:16]
            paper_id = f"arxiv:{digest}"

        paper = Paper(
            id=paper_id,
            title=title,
            authors=_extract_authors(entry),
            year=year,
            abstract=abstract,
            doi=doi,
            arxiv_id=arxiv_id,
            topics=_extract_topics(entry),
            sources=[ARXIV_SOURCE],
            pdf_url=_extract_pdf_url(entry, arxiv_id),
            text_status="metadata_only",
        )
        papers.append(paper)
    return papers


def search(
    query: str,
    limit: int = 10,
    *,
    db: Optional[Database] = None,
    client: Optional[BaseAPIClient] = None,
) -> list[Paper]:
    """Search arXiv matching query and return mapped Paper objects."""
    cleaned_query = collapse_whitespace(query)
    if not cleaned_query:
        return []

    params = {
        "search_query": f"all:{cleaned_query}",
        "start": 0,
        "max_results": max(1, int(limit)),
    }
    http_client = client or BaseAPIClient(
        ARXIV_SOURCE,
        min_interval=ARXIV_MIN_INTERVAL_SECONDS,
        db=db,
    )
    xml_text = http_client.get(ARXIV_API_URL, params=params, response_type="text")
    return parse_arxiv_feed(str(xml_text))
