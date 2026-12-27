# Multi-source academic search service that merges results by DOI, arXiv ID, and title+year.

from __future__ import annotations

import argparse
from typing import Callable, Mapping, Optional, Sequence

from pydantic import BaseModel, Field

from src.api import arxiv, openalex, semantic_scholar
from src.api.base import normalize_arxiv_id, normalize_doi, normalize_title, redact_secrets
from src.core.config import Settings, load_settings
from src.core.db import Database
from src.core.models import Paper

SearcherFn = Callable[[str, int], list[Paper]]


class SearchResult(BaseModel):
    """Combined search output containing deduplicated papers and any per-source errors."""

    papers: list[Paper] = Field(default_factory=list)
    errors: dict[str, str] = Field(default_factory=dict)


def _merge_unique_strings(existing: Sequence[str], incoming: Sequence[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for item in (*existing, *incoming):
        cleaned = item.strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            merged.append(cleaned)
    return merged


def _merge_two_papers(base: Paper, extra: Paper) -> Paper:
    doi = normalize_doi(base.doi) or normalize_doi(extra.doi)
    arxiv_id = normalize_arxiv_id(base.arxiv_id) or normalize_arxiv_id(extra.arxiv_id)
    title = base.title if len(base.title) >= len(extra.title) else extra.title
    authors = (
        list(base.authors)
        if len(base.authors) >= len(extra.authors)
        else list(extra.authors)
    )
    year = base.year if base.year is not None else extra.year
    base_abs = base.abstract or ""
    extra_abs = extra.abstract or ""
    abstract = (base_abs if len(base_abs) >= len(extra_abs) else extra_abs) or None
    topics = _merge_unique_strings(base.topics, extra.topics)
    sources = _merge_unique_strings(base.sources, extra.sources)
    pdf_url = base.pdf_url or extra.pdf_url
    pdf_path = base.pdf_path or extra.pdf_path
    pdf_sha256 = base.pdf_sha256 or extra.pdf_sha256
    text_status = base.text_status if base.text_status != "metadata_only" else extra.text_status

    if doi:
        canonical_id = f"doi:{doi}"
    elif arxiv_id:
        canonical_id = f"arxiv:{arxiv_id}"
    else:
        canonical_id = base.id

    return Paper(
        id=canonical_id,
        title=title,
        authors=authors,
        year=year,
        abstract=abstract,
        doi=doi,
        arxiv_id=arxiv_id,
        topics=topics,
        sources=sources,
        pdf_url=pdf_url,
        pdf_path=pdf_path,
        pdf_sha256=pdf_sha256,
        text_status=text_status,
    )


def _match_keys(paper: Paper) -> list[tuple[str, str]]:
    keys: list[tuple[str, str]] = []
    doi = normalize_doi(paper.doi)
    if doi:
        keys.append(("doi", doi))
    arxiv_id = normalize_arxiv_id(paper.arxiv_id)
    if arxiv_id:
        keys.append(("arxiv", arxiv_id))
    norm_title = normalize_title(paper.title)
    if norm_title and paper.year is not None:
        keys.append(("title_year", f"{norm_title}::{paper.year}"))
    return keys


def merge_papers(papers: Sequence[Paper]) -> list[Paper]:
    """Merge duplicate papers using DOI first, then arXiv ID, then normalized title+year."""
    merged: list[Optional[Paper]] = []
    key_to_index: dict[tuple[str, str], int] = {}
    keys_by_index: dict[int, set[tuple[str, str]]] = {}

    for paper in papers:
        incoming_keys = _match_keys(paper)
        matched_indices: list[int] = []
        # Check priority order: doi, arxiv, title_year
        for kind in ("doi", "arxiv", "title_year"):
            for key in incoming_keys:
                if key[0] == kind and key in key_to_index:
                    idx = key_to_index[key]
                    if idx not in matched_indices:
                        matched_indices.append(idx)

        if not matched_indices:
            new_idx = len(merged)
            normalized = paper.model_copy(
                update={
                    "doi": normalize_doi(paper.doi),
                    "arxiv_id": normalize_arxiv_id(paper.arxiv_id),
                }
            )
            merged.append(normalized)
            keys_by_index[new_idx] = set(incoming_keys)
            for key in incoming_keys:
                key_to_index[key] = new_idx
            continue

        primary_idx = min(matched_indices)
        current = merged[primary_idx]
        assert current is not None
        combined = _merge_two_papers(current, paper)
        all_keys = set(keys_by_index[primary_idx])
        all_keys.update(incoming_keys)

        for other_idx in matched_indices:
            if other_idx == primary_idx:
                continue
            other = merged[other_idx]
            if other is not None:
                combined = _merge_two_papers(combined, other)
                all_keys.update(keys_by_index.get(other_idx, set()))
                merged[other_idx] = None
                keys_by_index.pop(other_idx, None)

        merged[primary_idx] = combined
        keys_by_index[primary_idx] = all_keys
        for key in all_keys:
            key_to_index[key] = primary_idx

    return [paper for paper in merged if paper is not None]


def search_all(
    query: str,
    limit: int = 10,
    *,
    settings: Optional[Settings] = None,
    db: Optional[Database] = None,
    searchers: Optional[Mapping[str, SearcherFn]] = None,
) -> SearchResult:
    """Query OpenAlex, Semantic Scholar, and arXiv, isolating errors and merging duplicates."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return SearchResult()

    active_settings = settings or load_settings()
    active_db = db if db is not None else Database(active_settings.db_path)
    secrets = [
        active_settings.gemini_api_key,
        active_settings.openalex_api_key,
        active_settings.semantic_scholar_api_key,
    ]

    if searchers is None:
        from src.api.base import BaseAPIClient

        cache_only = bool(active_settings.demo_mode)
        oa_client = BaseAPIClient(
            openalex.OPENALEX_SOURCE,
            min_interval=openalex.OPENALEX_MIN_INTERVAL_SECONDS,
            db=active_db,
            cache_only=cache_only,
        )
        s2_client = BaseAPIClient(
            semantic_scholar.SEMANTIC_SCHOLAR_SOURCE,
            min_interval=semantic_scholar.SEMANTIC_SCHOLAR_MIN_INTERVAL_SECONDS,
            db=active_db,
            cache_only=cache_only,
        )
        ax_client = BaseAPIClient(
            arxiv.ARXIV_SOURCE,
            min_interval=arxiv.ARXIV_MIN_INTERVAL_SECONDS,
            db=active_db,
            cache_only=cache_only,
        )
        active_searchers: dict[str, SearcherFn] = {
            "openalex": lambda q, n: openalex.search(
                q, n, api_key=active_settings.openalex_api_key, db=active_db, client=oa_client
            ),
            "semantic_scholar": lambda q, n: semantic_scholar.search(
                q, n, api_key=active_settings.semantic_scholar_api_key, db=active_db, client=s2_client
            ),
            "arxiv": lambda q, n: arxiv.search(q, n, db=active_db, client=ax_client),
        }
    else:
        active_searchers = dict(searchers)

    collected: list[Paper] = []
    errors: dict[str, str] = {}

    for source_name, searcher in active_searchers.items():
        try:
            source_papers = searcher(cleaned_query, limit)
            collected.extend(source_papers)
        except Exception as exc:
            errors[source_name] = redact_secrets(str(exc), secrets)

    return SearchResult(papers=merge_papers(collected), errors=errors)


def _format_paper(index: int, paper: Paper) -> str:
    year_str = str(paper.year) if paper.year is not None else "n.d."
    authors_str = ", ".join(paper.authors[:3])
    if len(paper.authors) > 3:
        authors_str += " et al."
    if not authors_str:
        authors_str = "Unknown authors"
    sources_str = ", ".join(paper.sources)
    ids = []
    if paper.doi:
        ids.append(f"DOI:{paper.doi}")
    if paper.arxiv_id:
        ids.append(f"arXiv:{paper.arxiv_id}")
    id_str = " | ".join(ids) if ids else paper.id
    return f"{index}. {paper.title} ({year_str})\n   Authors: {authors_str}\n   Sources: {sources_str} | {id_str}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point to search and print merged papers."""
    parser = argparse.ArgumentParser(description="Search academic APIs and print merged papers.")
    parser.add_argument("query", help="Search topic or keywords.")
    parser.add_argument("--limit", type=int, default=5, help="Maximum results per source.")
    args = parser.parse_args(argv)

    result = search_all(args.query, limit=args.limit)
    print(f"Found {len(result.papers)} merged paper(s) for: {args.query}")
    for idx, paper in enumerate(result.papers, start=1):
        print(_format_paper(idx, paper))

    if result.errors:
        print("\nSource warnings:")
        for source_name, err in result.errors.items():
            print(f"- {source_name}: {err}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
