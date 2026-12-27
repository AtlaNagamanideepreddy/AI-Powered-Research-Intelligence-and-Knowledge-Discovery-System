# External API Reference

This document explains each external academic API used by the system in plain English. All API calls live under `src/api/`, one file per API, and share retry, timeout, pacing, and 24-hour SQLite caching from `src/api/base.py`.

---

## Shared HTTP Layer (`src/api/base.py`)

- **Timeout:** 30 seconds per request.
- **Retries:** Up to 3 retries on HTTP `429` (too many requests), HTTP `5xx` (server errors), or transient network errors. Respects numeric `Retry-After` headers when present (capped at 60 seconds), otherwise uses exponential backoff (1 s, 2 s, 4 s).
- **Rate limiting:** Enforces a minimum delay between consecutive requests per source.
- **Cache:** Saves responses in SQLite (`api_cache`) for 24 hours. Cache keys never include API keys or auth headers.
- **Secret protection:** API keys are scrubbed from error messages before being returned or printed.

---

## 1. OpenAlex

- **Address:** `https://api.openalex.org/works`
- **Key:** Optional free key stored in `.env` as `OPENALEX_API_KEY`. Sent only if set, as the `api_key` query parameter.
- **What we send:**
  - `search`: the user's topic or query string
  - `per_page`: number of papers requested (1 to 100)
  - `api_key`: included only when `OPENALEX_API_KEY` is set
- **What comes back:** JSON containing a `results` list of scholarly works. We map:
  - `title` (or `display_name`) → `Paper.title`
  - `authorships[].author.display_name` → `Paper.authors`
  - `publication_year` → `Paper.year`
  - `doi` / `ids.doi` → `Paper.doi` (normalized)
  - `ids.arxiv` → `Paper.arxiv_id` (normalized)
  - `topics[].display_name` → `Paper.topics`
  - `best_oa_location.pdf_url` (or open-access fallback in `primary_location` / `locations`) → `Paper.pdf_url`
  - `abstract_inverted_index` → rebuilt into plain text `Paper.abstract`
- **Limits:** Up to 100 results per page; OpenAlex caps burst traffic at 100 requests/second and uses daily free-tier credits (shared pool without a key, higher quota with a key). Our client waits at least **0.1 s** between calls and caches results for 24 hours.
- **File that uses it:** `src/api/openalex.py`

---

## 2. Semantic Scholar

- **Address:** `https://api.semanticscholar.org/graph/v1/paper/search`
- **Key:** Optional free key stored in `.env` as `SEMANTIC_SCHOLAR_API_KEY`. Sent only if set, in the `x-api-key` HTTP header.
- **What we send:**
  - `query`: the user's topic or query string
  - `limit`: number of papers requested (1 to 100)
  - `fields`: `title,abstract,year,authors,externalIds,openAccessPdf`
  - Header `x-api-key`: included only when `SEMANTIC_SCHOLAR_API_KEY` is set
- **What comes back:** JSON containing a `data` list of paper objects. We map:
  - `title` → `Paper.title`
  - `abstract` → `Paper.abstract`
  - `year` → `Paper.year`
  - `authors[].name` → `Paper.authors`
  - `externalIds.DOI` → `Paper.doi` (normalized)
  - `externalIds.ArXiv` → `Paper.arxiv_id` (normalized)
  - `openAccessPdf.url` → `Paper.pdf_url`
- **Limits:** Up to 100 results per page (and 1,000 total via paging). Free API keys typically allow 1 request/second; unauthenticated requests share a stricter public pool and can return `429`. Our client waits at least **1.0 s** between calls and caches results for 24 hours.
- **File that uses it:** `src/api/semantic_scholar.py`

---

## 3. arXiv

- **Address:** `https://export.arxiv.org/api/query`
- **Key:** No API key required.
- **What we send:**
  - `search_query`: `all:<user query>`
  - `start`: `0`
  - `max_results`: number of papers requested
- **What comes back:** Atom 1.0 XML feed containing `<entry>` elements. We map:
  - `<title>` → `Paper.title`
  - `<summary>` → `Paper.abstract`
  - `<author><name>` → `Paper.authors`
  - `<published>` (first 4 digits) → `Paper.year`
  - `<id>` → `Paper.arxiv_id` (normalized, version stripped)
  - `<arxiv:doi>` → `Paper.doi` (normalized, if present)
  - `<category term="...">` → `Paper.topics`
  - `<link title="pdf" href="...">` (or `application/pdf` link) → `Paper.pdf_url`
- **Limits:** arXiv asks clients to wait **at least 3 seconds** between requests and avoid concurrent requests. Our client waits at least **3.0 s** between calls and caches results for 24 hours.
- **File that uses it:** `src/api/arxiv.py`
