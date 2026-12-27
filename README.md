# AI-Powered Research Intelligence and Knowledge Discovery System (Team 16A)

A local Python 3.11 + Streamlit application that discovers research papers from academic APIs or local PDFs, extracts structured fields with Gemini, verifies every supporting quote against its source page, compares papers side-by-side, answers questions with `[paper, page]` citations, builds an interactive content-based knowledge graph, and suggests evidence-linked research directions.

---

## Features

- **My uploads & Find online (separated sections):** Upload local PDFs (`origin="upload"`, duplicate-checked by SHA-256) and search OpenAlex, Semantic Scholar, and arXiv (`origin="online"`), with a `My uploads | Online papers | Both` switch across Library, Compare, Ask, Graph, and Directions.
- **PDF Processing & Section Detection:** PyMuPDF page-by-page extraction with two-column reading order, dehyphenation, 150–180 word page-bounded chunking, and automatic heading detection (`Abstract`, `Introduction`, `Related work`, `Method`, `Dataset`, `Results`, `Discussion`, `Limitations`, `Future work`, `Conclusion`, `Other`).
- **Unified Pipeline (`Analyse selected`):** Runs PDF download, text extraction, chunking, embeddings, Gemini structured extraction, and quote verification while skipping already-finished stages and isolating per-paper failures.
- **Evidence Verification:** Normalizes ligatures, Unicode, hyphens, and whitespace; verifies exact/fuzzy matches while enforcing exact numbers and negations; marks unsupported fields `unverified`.
- **Compare, Ask the Table & Explain Connections:** Multi-paper comparison table with field editing (preserving original values), CSV/Excel export (with `Evidence` sheet and formula-injection escaping), table-grounded QA, and code-first cross-paper connection explanations.
- **Knowledge Graph & Research Directions:** Interactive PyVis graph (`Paper`, `Author`, `Topic`, `Method`, `Dataset`) with editable `data/aliases.json`, plus embedding-clustered research directions linked to verified limitation/future-work passages.

---

## Setup

1. **Create and activate a Python 3.11 virtual environment:**
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies:**
   ```powershell
   python -m pip install -r requirements.txt
   ```
3. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your keys:
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   GEMINI_MODEL=gemini-2.5-flash
   OPENALEX_API_KEY=
   SEMANTIC_SCHOLAR_API_KEY=
   EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
   ```
   - `GEMINI_API_KEY` is required for extraction, QA, and direction synthesis.
   - `OPENALEX_API_KEY` and `SEMANTIC_SCHOLAR_API_KEY` are optional (they increase search rate limits).
   - Set `DEMO_MODE=1` in `.env` to run strictly from cached SQLite data without live API calls.

---

## Running the App and Tests

- **Launch the Streamlit dashboard:**
  ```powershell
  .\.venv\Scripts\streamlit.exe run app.py
  ```
- **Run the automated test suite (offline, uses `FakeClient` and generated PDFs):**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  ```
- **Run the search CLI:**
  ```powershell
  .\.venv\Scripts\python.exe -m src.services.search "retrieval augmented generation"
  ```

---

## Folder Structure

```text
├── app.py                  # Streamlit entry point (7 pages + sidebar status)
├── requirements.txt        # Python dependencies
├── .env.example            # Template environment configuration
├── src/
│   ├── api/                # External API clients (base, openalex, semantic_scholar, arxiv, gemini)
│   ├── core/               # Config (.env), Pydantic models, SQLite persistence (db.py)
│   ├── services/           # Business logic (search, library, pdf_download, pdf_extract,
│   │                       # chunking, extraction, evidence, comparison, qa, graph,
│   │                       # directions, connections, pipeline)
│   └── ui/                 # Streamlit pages (uploads, search, library, compare, qa, graph, directions)
├── tests/                  # Offline pytest unit, UI (AppTest), and end-to-end tests
├── docs/                   # API documentation (docs/API.md)
├── eval/                   # Manual evaluation scripts and gold sheets
└── data/                   # Git-ignored runtime artifacts (SQLite DB, PDFs, embeddings, timings.csv)
```

---

## Limitations

- Maximum **20 selected papers** per analysis (combined across `My uploads` and `Online papers` in `Both` mode).
- Maximum **25 MB** per uploaded or downloaded PDF; paywalled PDFs are never bypassed.
- Scanned image-only PDFs are marked `scanned` (OCR is not enabled by default).
- Research directions reflect patterns within the user's selected papers, not proof of a globally new research gap.

---

## Troubleshooting

- **`Missing GEMINI_API_KEY in .env`:** Ensure `.env` exists in the project root with `GEMINI_API_KEY=...` and restart Streamlit.
- **HTTP `429` / Quota Exceeded:** Academic APIs and Gemini free tiers enforce rate limits. Wait a moment and retry, add `OPENALEX_API_KEY` / `SEMANTIC_SCHOLAR_API_KEY` to `.env`, or enable `DEMO_MODE=1` to use cached responses.
- **Scanned PDF warning:** The PDF has no embedded text layer; upload a text-based PDF or rely on the paper's abstract (`Use abstract only`).
- **Windows `faiss-cpu` DLL load error:** `tests/conftest.py` sets `KMP_DUPLICATE_LIB_OK=TRUE` and imports `faiss` early. If running custom scripts on Windows, import `faiss` before other native extensions.
