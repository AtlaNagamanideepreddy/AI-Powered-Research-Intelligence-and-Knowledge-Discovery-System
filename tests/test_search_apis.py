# Offline unit tests for BaseAPIClient, OpenAlex, Semantic Scholar, arXiv, and search merging.

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import pytest
import requests

from src.api import arxiv, openalex, semantic_scholar
from src.api.base import (
    APIError,
    BaseAPIClient,
    DEFAULT_CACHE_TTL_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    normalize_arxiv_id,
    normalize_doi,
    reset_rate_limit_state,
)
from src.core.config import Settings
from src.core.db import Database
from src.core.models import Paper
from src.services.search import main as search_cli_main, merge_papers, search_all

FIXTURES_DIR = Path(__file__).parent / "fixtures"


class _FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        *,
        json_data: Any = None,
        text: str = "",
        headers: Optional[dict[str, str]] = None,
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data
        self.text = text
        self.headers = headers or {}

    def json(self) -> Any:
        if self._json_data is None:
            raise ValueError("No JSON body")
        return self._json_data


class _FakeSession:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def get(
        self,
        url: str,
        *,
        params: Any = None,
        headers: Any = None,
        timeout: Any = None,
    ) -> _FakeResponse:
        self.calls.append(
            {
                "url": url,
                "params": dict(params) if params else None,
                "headers": dict(headers) if headers else None,
                "timeout": timeout,
            }
        )
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture(autouse=True)
def _clear_rate_limits() -> None:
    reset_rate_limit_state()


def test_id_normalization_helpers() -> None:
    assert normalize_doi("https://doi.org/10.1000/ABC.123") == "10.1000/abc.123"
    assert normalize_doi("doi:10.1000/XYZ") == "10.1000/xyz"
    assert normalize_doi("   ") is None
    assert normalize_arxiv_id("https://arxiv.org/abs/2005.11401v4") == "2005.11401"
    assert normalize_arxiv_id("arXiv:2104.07567v2") == "2104.07567"
    assert normalize_arxiv_id("http://arxiv.org/pdf/2312.10997.pdf") == "2312.10997"


def test_base_client_retries_429_and_5xx_then_succeeds() -> None:
    session = _FakeSession(
        [
            _FakeResponse(429, headers={"Retry-After": "2"}),
            _FakeResponse(503),
            _FakeResponse(200, json_data={"ok": True}),
        ]
    )
    sleeps: list[float] = []
    client = BaseAPIClient(
        "test_src",
        timeout=DEFAULT_TIMEOUT_SECONDS,
        max_retries=3,
        session=session,  # type: ignore[arg-type]
        sleep_fn=sleeps.append,
    )

    data = client.get("https://example.test/api", params={"q": "rag"})

    assert data == {"ok": True}
    assert len(session.calls) == 3
    assert session.calls[0]["timeout"] == 30.0
    assert sleeps == [2.0, 2.0]


def test_base_client_stops_after_3_retries_and_does_not_retry_400() -> None:
    retry_session = _FakeSession([_FakeResponse(500) for _ in range(4)])
    sleeps: list[float] = []
    client = BaseAPIClient(
        "test_500",
        max_retries=3,
        session=retry_session,  # type: ignore[arg-type]
        sleep_fn=sleeps.append,
    )
    with pytest.raises(APIError) as exc_info:
        client.get("https://example.test/api")
    assert exc_info.value.status_code == 500
    assert len(retry_session.calls) == 4  # 1 initial + 3 retries
    assert sleeps == [1.0, 2.0, 4.0]

    bad_req_session = _FakeSession([_FakeResponse(404)])
    client_404 = BaseAPIClient(
        "test_404",
        max_retries=3,
        session=bad_req_session,  # type: ignore[arg-type]
        sleep_fn=sleeps.append,
    )
    with pytest.raises(APIError) as exc_404:
        client_404.get("https://example.test/missing")
    assert exc_404.value.status_code == 404
    assert len(bad_req_session.calls) == 1


def test_base_client_rate_limit_and_sqlite_cache_excludes_secrets(tmp_path: Path) -> None:
    db = Database(tmp_path / "cache.db")
    clock_value = [100.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return clock_value[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock_value[0] += seconds

    session = _FakeSession(
        [
            _FakeResponse(200, json_data={"results": [1]}),
            _FakeResponse(200, json_data={"results": [2]}),
        ]
    )
    client = BaseAPIClient(
        "paced_src",
        min_interval=3.0,
        cache_ttl=DEFAULT_CACHE_TTL_SECONDS,
        db=db,
        session=session,  # type: ignore[arg-type]
        sleep_fn=fake_sleep,
        clock_fn=fake_clock,
    )

    first = client.get("https://example.test/works", params={"search": "rag", "api_key": "SECRET"})
    # Same query with a different key must hit the exact same cache entry without HTTP call.
    second = client.get("https://example.test/works", params={"search": "rag", "api_key": "OTHER"})
    assert first == {"results": [1]}
    assert second == {"results": [1]}
    assert len(session.calls) == 1

    # Different query triggers rate-limit wait of 3.0 s.
    third = client.get("https://example.test/works", params={"search": "nlp"})
    assert third == {"results": [2]}
    assert sleeps == [3.0]
    assert len(session.calls) == 2

    # Confirm cache key does not contain the secret.
    cache_key = client.make_cache_key(
        "https://example.test/works", {"search": "rag", "api_key": "SECRET"}
    )
    assert "SECRET" not in cache_key
    # Expire the cache entry and confirm a re-fetch happens.
    db.set_api_cache(cache_key, "paced_src", {"results": [99]}, created_at=time.time() - 90000)
    assert db.get_api_cache(cache_key, max_age_seconds=DEFAULT_CACHE_TTL_SECONDS) is None


def test_base_client_redacts_api_key_from_network_error() -> None:
    secret = "my-secret-openalex-key"
    session = _FakeSession(
        [requests.ConnectionError(f"Failed for url https://api.openalex.org/works?api_key={secret}")]
    )
    client = BaseAPIClient(
        "openalex",
        max_retries=0,
        session=session,  # type: ignore[arg-type]
    )
    with pytest.raises(APIError) as exc_info:
        client.get("https://api.openalex.org/works", params={"search": "rag", "api_key": secret})
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_openalex_search_maps_fields_and_rebuilds_abstract() -> None:
    fixture = json.loads((FIXTURES_DIR / "openalex_sample.json").read_text(encoding="utf-8"))
    session = _FakeSession([_FakeResponse(200, json_data=fixture)])
    client = BaseAPIClient(
        openalex.OPENALEX_SOURCE,
        min_interval=openalex.OPENALEX_MIN_INTERVAL_SECONDS,
        session=session,  # type: ignore[arg-type]
    )

    papers = openalex.search("retrieval augmented generation", limit=250, api_key="oa-key", client=client)

    assert session.calls[0]["url"] == openalex.OPENALEX_WORKS_URL
    assert session.calls[0]["params"] == {
        "search": "retrieval augmented generation",
        "per_page": 100,
        "api_key": "oa-key",
    }
    assert len(papers) == 2

    rag = papers[0]
    assert rag.title == "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
    assert rag.authors == ["Patrick Lewis", "Ethan Perez"]
    assert rag.year == 2020
    assert rag.doi == "10.48550/arxiv.2005.11401"
    assert rag.arxiv_id == "2005.11401"
    assert rag.topics == ["Natural Language Processing", "Information Retrieval"]
    assert rag.pdf_url == "https://arxiv.org/pdf/2005.11401.pdf"
    assert rag.abstract == "We explore retrieval-augmented generation for NLP tasks."
    assert rag.sources == ["openalex"]

    closed = papers[1]
    assert closed.pdf_url is None  # Closed-access URL must not be used.
    assert closed.abstract is None


def test_semantic_scholar_header_only_when_key_set() -> None:
    fixture = json.loads(
        (FIXTURES_DIR / "semantic_scholar_sample.json").read_text(encoding="utf-8")
    )
    session_no_key = _FakeSession([_FakeResponse(200, json_data=fixture)])
    client_no_key = BaseAPIClient(
        semantic_scholar.SEMANTIC_SCHOLAR_SOURCE,
        min_interval=semantic_scholar.SEMANTIC_SCHOLAR_MIN_INTERVAL_SECONDS,
        session=session_no_key,  # type: ignore[arg-type]
    )
    papers = semantic_scholar.search("rag", limit=5, client=client_no_key)
    assert "x-api-key" not in session_no_key.calls[0]["headers"]
    assert session_no_key.calls[0]["params"] == {
        "query": "rag",
        "limit": 5,
        "fields": "title,abstract,year,authors,externalIds,openAccessPdf",
    }
    assert len(papers) == 2
    assert papers[0].doi == "10.48550/arxiv.2005.11401"
    assert papers[0].arxiv_id == "2005.11401"
    assert papers[0].pdf_url == "https://arxiv.org/pdf/2005.11401.pdf"
    assert papers[0].sources == ["semantic_scholar"]

    session_with_key = _FakeSession([_FakeResponse(200, json_data=fixture)])
    client_with_key = BaseAPIClient(
        semantic_scholar.SEMANTIC_SCHOLAR_SOURCE,
        min_interval=semantic_scholar.SEMANTIC_SCHOLAR_MIN_INTERVAL_SECONDS,
        session=session_with_key,  # type: ignore[arg-type]
    )
    semantic_scholar.search("rag", limit=5, api_key="s2-secret", client=client_with_key)
    assert session_with_key.calls[0]["headers"]["x-api-key"] == "s2-secret"
    assert semantic_scholar.SEMANTIC_SCHOLAR_MIN_INTERVAL_SECONDS == 1.0


def test_arxiv_search_parses_atom_xml_and_handles_errors() -> None:
    xml_text = (FIXTURES_DIR / "arxiv_sample.xml").read_text(encoding="utf-8")
    session = _FakeSession([_FakeResponse(200, text=xml_text)])
    client = BaseAPIClient(
        arxiv.ARXIV_SOURCE,
        min_interval=arxiv.ARXIV_MIN_INTERVAL_SECONDS,
        session=session,  # type: ignore[arg-type]
    )

    papers = arxiv.search("retrieval augmented generation", limit=3, client=client)

    assert session.calls[0]["url"] == arxiv.ARXIV_API_URL
    assert session.calls[0]["params"] == {
        "search_query": "all:retrieval augmented generation",
        "start": 0,
        "max_results": 3,
    }
    assert arxiv.ARXIV_MIN_INTERVAL_SECONDS == 3.0
    assert len(papers) == 3

    rag = papers[0]
    assert rag.title == "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
    assert rag.year == 2020
    assert rag.doi == "10.48550/arxiv.2005.11401"
    assert rag.arxiv_id == "2005.11401"
    assert rag.pdf_url == "https://arxiv.org/pdf/2005.11401v4"
    assert rag.topics == ["cs.CL", "cs.AI"]
    assert rag.sources == ["arxiv"]
    assert "parametric and non-parametric memory" in (rag.abstract or "")

    # Fallback PDF URL when no <link title="pdf"> exists.
    assert papers[2].pdf_url == "https://arxiv.org/pdf/2312.10997.pdf"

    error_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/api/errors#incorrect_id_format</id>
        <title>Error</title>
        <summary>Invalid query syntax</summary>
      </entry>
    </feed>"""
    with pytest.raises(APIError):
        arxiv.parse_arxiv_feed(error_xml)

    with pytest.raises(APIError):
        arxiv.parse_arxiv_feed("<not-valid-xml")


def test_search_all_merges_by_doi_arxiv_and_title_year_and_isolates_errors(
    tmp_path: Path,
) -> None:
    oa_fixture = json.loads((FIXTURES_DIR / "openalex_sample.json").read_text(encoding="utf-8"))
    s2_fixture = json.loads(
        (FIXTURES_DIR / "semantic_scholar_sample.json").read_text(encoding="utf-8")
    )
    ax_fixture = (FIXTURES_DIR / "arxiv_sample.xml").read_text(encoding="utf-8")

    db = Database(tmp_path / "search.db")
    settings = Settings(db_path=tmp_path / "search.db", openalex_api_key="oa-secret")

    result = search_all(
        "retrieval augmented generation",
        limit=5,
        settings=settings,
        db=db,
        searchers={
            "openalex": lambda q, n: openalex.parse_openalex_response(oa_fixture),
            "semantic_scholar": lambda q, n: semantic_scholar.parse_semantic_scholar_response(
                s2_fixture
            ),
            "arxiv": lambda q, n: arxiv.parse_arxiv_feed(ax_fixture),
        },
    )

    assert result.errors == {}
    # RAG merges across all 3 sources; DPR merges across S2 + arXiv via title+year;
    # Closed Access Survey (OA) and Modular RAG Survey (arXiv) stay separate -> 4 papers.
    assert len(result.papers) == 4
    rag = result.papers[0]
    assert rag.sources == ["openalex", "semantic_scholar", "arxiv"]
    assert "cs.CL" in rag.topics
    assert "Natural Language Processing" in rag.topics
    assert len(rag.authors) == 3

    dpr = [p for p in result.papers if "Dense Passage Retrieval" in p.title][0]
    assert dpr.sources == ["semantic_scholar", "arxiv"]
    assert dpr.arxiv_id == "2104.07567"
    assert dpr.pdf_url == "https://arxiv.org/pdf/2104.07567v2"

    # Failure in one source must not stop the others and must redact secrets.
    def failing_oa(q: str, n: int) -> list[Paper]:
        raise APIError("openalex", "failed with key oa-secret")

    partial = search_all(
        "rag",
        limit=5,
        settings=settings,
        db=db,
        searchers={
            "openalex": failing_oa,
            "semantic_scholar": lambda q, n: semantic_scholar.parse_semantic_scholar_response(
                s2_fixture
            ),
            "arxiv": lambda q, n: arxiv.parse_arxiv_feed(ax_fixture),
        },
    )
    assert "openalex" in partial.errors
    assert "oa-secret" not in partial.errors["openalex"]
    assert len(partial.papers) == 3


def test_merge_papers_priority_and_transitivity() -> None:
    p_doi = Paper(
        id="p1", title="Study A", year=2022, doi="10.1000/test", sources=["openalex"]
    )
    p_arxiv = Paper(
        id="p2", title="Study A", year=2022, arxiv_id="2201.00001", sources=["arxiv"]
    )
    p_bridge = Paper(
        id="p3",
        title="Study A (Extended)",
        year=2022,
        doi="10.1000/test",
        arxiv_id="2201.00001",
        sources=["semantic_scholar"],
    )
    merged = merge_papers([p_doi, p_arxiv, p_bridge])
    assert len(merged) == 1
    assert merged[0].id == "doi:10.1000/test"
    assert merged[0].doi == "10.1000/test"
    assert merged[0].arxiv_id == "2201.00001"
    assert merged[0].sources == ["openalex", "arxiv", "semantic_scholar"]


def test_search_cli_prints_merged_papers(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from src.services import search as search_mod

    fake_paper = Paper(
        id="doi:10.48550/arxiv.2005.11401",
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        authors=["Patrick Lewis", "Ethan Perez"],
        year=2020,
        doi="10.48550/arxiv.2005.11401",
        sources=["openalex", "arxiv"],
    )
    monkeypatch.setattr(
        search_mod,
        "search_all",
        lambda q, limit=5: search_mod.SearchResult(papers=[fake_paper], errors={}),
    )

    exit_code = search_cli_main(["retrieval augmented generation", "--limit", "2"])
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "Found 1 merged paper(s)" in out
    assert "Retrieval-Augmented Generation" in out
    assert "openalex, arxiv" in out
