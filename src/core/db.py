# SQLite persistence layer for papers, pages, chunks, evidence, extractions, answers, directions, selections, and caches.

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence, Union

from src.core.models import (
    Answer,
    AnswerSentence,
    Chunk,
    Direction,
    Evidence,
    Extraction,
    Field,
    Page,
    Paper,
)

_EXTRACTION_FIELD_NAMES = (
    "objective",
    "method",
    "dataset",
    "metrics",
    "results",
    "limitations",
    "future_work",
)


class Database:
    """Manages SQLite schema creation and CRUD operations for all domain models."""

    def __init__(self, db_path: Union[Path, str]) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path: Union[Path, str] = ":memory:" if self._is_memory else Path(db_path)
        self._mem_conn: Optional[sqlite3.Connection] = None
        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self._is_memory:
            if self._mem_conn is None:
                self._mem_conn = sqlite3.connect(":memory:")
                self._mem_conn.row_factory = sqlite3.Row
                self._mem_conn.execute("PRAGMA foreign_keys = ON;")
            conn = self._mem_conn
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            return

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def close(self) -> None:
        """Close an in-memory connection if one is open."""
        if self._mem_conn is not None:
            self._mem_conn.close()
            self._mem_conn = None

    def init_db(self) -> None:
        """Create all required tables and indexes if they do not exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS papers (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    authors_json TEXT NOT NULL,
                    year INTEGER,
                    abstract TEXT,
                    doi TEXT,
                    arxiv_id TEXT,
                    topics_json TEXT NOT NULL,
                    sources_json TEXT NOT NULL,
                    origin TEXT NOT NULL DEFAULT 'online' CHECK (origin IN ('upload', 'online')),
                    pdf_url TEXT,
                    pdf_path TEXT,
                    pdf_sha256 TEXT,
                    text_status TEXT NOT NULL CHECK (
                        text_status IN ('metadata_only', 'full_text', 'abstract_only', 'scanned')
                    ),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS pages (
                    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
                    page INTEGER NOT NULL CHECK (page >= 1),
                    text TEXT NOT NULL,
                    PRIMARY KEY (paper_id, page)
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
                    page INTEGER CHECK (page IS NULL OR page >= 1),
                    section TEXT NOT NULL DEFAULT 'Other',
                    text TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_paper_page ON chunks(paper_id, page);

                CREATE TABLE IF NOT EXISTS evidence (
                    id TEXT PRIMARY KEY,
                    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
                    page INTEGER CHECK (page IS NULL OR page >= 1),
                    quote TEXT NOT NULL,
                    verified INTEGER NOT NULL DEFAULT 0 CHECK (verified IN (0, 1)),
                    source_label TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_evidence_paper ON evidence(paper_id);

                CREATE TABLE IF NOT EXISTS extractions (
                    paper_id TEXT PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
                    objective_json TEXT NOT NULL,
                    method_json TEXT NOT NULL,
                    dataset_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    results_json TEXT NOT NULL,
                    limitations_json TEXT NOT NULL,
                    future_work_json TEXT NOT NULL,
                    method_names_json TEXT NOT NULL,
                    dataset_names_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS answers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    found INTEGER NOT NULL CHECK (found IN (0, 1)),
                    sentences_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS directions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    first_experiment TEXT NOT NULL,
                    evidence_ids_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS selected_papers (
                    section TEXT NOT NULL DEFAULT 'default',
                    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
                    selected_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (section, paper_id)
                );

                CREATE TABLE IF NOT EXISTS api_cache (
                    cache_key TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    schema_name TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(papers)").fetchall()
            }
            if "origin" not in cols:
                conn.execute(
                    "ALTER TABLE papers ADD COLUMN origin TEXT NOT NULL DEFAULT 'online'"
                )
            ev_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(evidence)").fetchall()
            }
            if "source_label" not in ev_cols:
                conn.execute("ALTER TABLE evidence ADD COLUMN source_label TEXT")
            chunk_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(chunks)").fetchall()
            }
            if "section" not in chunk_cols:
                conn.execute(
                    "ALTER TABLE chunks ADD COLUMN section TEXT NOT NULL DEFAULT 'Other'"
                )

    # --- Papers ---

    @staticmethod
    def _row_to_paper(row: sqlite3.Row) -> Paper:
        row_keys = row.keys()
        origin = row["origin"] if "origin" in row_keys and row["origin"] else "online"
        return Paper(
            id=row["id"],
            title=row["title"],
            authors=json.loads(row["authors_json"]),
            year=row["year"],
            abstract=row["abstract"],
            doi=row["doi"],
            arxiv_id=row["arxiv_id"],
            topics=json.loads(row["topics_json"]),
            sources=json.loads(row["sources_json"]),
            origin=origin,
            pdf_url=row["pdf_url"],
            pdf_path=row["pdf_path"],
            pdf_sha256=row["pdf_sha256"],
            text_status=row["text_status"],
        )

    def save_paper(self, paper: Paper) -> None:
        """Insert or update a Paper record."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO papers (
                    id, title, authors_json, year, abstract, doi, arxiv_id,
                    topics_json, sources_json, origin, pdf_url, pdf_path, pdf_sha256,
                    text_status, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title,
                    authors_json = excluded.authors_json,
                    year = excluded.year,
                    abstract = excluded.abstract,
                    doi = excluded.doi,
                    arxiv_id = excluded.arxiv_id,
                    topics_json = excluded.topics_json,
                    sources_json = excluded.sources_json,
                    origin = excluded.origin,
                    pdf_url = excluded.pdf_url,
                    pdf_path = excluded.pdf_path,
                    pdf_sha256 = excluded.pdf_sha256,
                    text_status = excluded.text_status,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    paper.id,
                    paper.title,
                    json.dumps(paper.authors),
                    paper.year,
                    paper.abstract,
                    paper.doi,
                    paper.arxiv_id,
                    json.dumps(paper.topics),
                    json.dumps(paper.sources),
                    paper.origin,
                    paper.pdf_url,
                    paper.pdf_path,
                    paper.pdf_sha256,
                    paper.text_status,
                ),
            )

    def get_paper(self, paper_id: str) -> Optional[Paper]:
        """Fetch one Paper by ID."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
        return self._row_to_paper(row) if row is not None else None

    def get_paper_by_sha256(self, pdf_sha256: str) -> Optional[Paper]:
        """Fetch one Paper matching a PDF SHA-256 digest."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM papers WHERE pdf_sha256 = ? LIMIT 1",
                (pdf_sha256,),
            ).fetchone()
        return self._row_to_paper(row) if row is not None else None

    def replace_pages_and_chunks(
        self,
        paper_id: str,
        pages: Sequence[Page],
        chunks: Sequence[Chunk],
    ) -> None:
        """Atomically replace all stored pages and chunks for a paper."""
        with self._connect() as conn:
            conn.execute("DELETE FROM pages WHERE paper_id = ?", (paper_id,))
            conn.execute("DELETE FROM chunks WHERE paper_id = ?", (paper_id,))
            if pages:
                conn.executemany(
                    "INSERT INTO pages (paper_id, page, text) VALUES (?, ?, ?)",
                    [(p.paper_id, p.page, p.text) for p in pages],
                )
            if chunks:
                conn.executemany(
                    "INSERT INTO chunks (id, paper_id, page, section, text) VALUES (?, ?, ?, ?, ?)",
                    [(c.id, c.paper_id, c.page, c.section, c.text) for c in chunks],
                )

    def list_papers(self, origin: Optional[str] = None) -> list[Paper]:
        """Return saved papers ordered by creation time then title, optionally filtered by origin."""
        with self._connect() as conn:
            if origin in {"upload", "online"}:
                rows = conn.execute(
                    "SELECT * FROM papers WHERE origin = ? ORDER BY created_at, title",
                    (origin,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM papers ORDER BY created_at, title").fetchall()
        return [self._row_to_paper(row) for row in rows]

    def delete_paper(self, paper_id: str) -> None:
        """Delete a paper and its dependent records."""
        with self._connect() as conn:
            conn.execute("DELETE FROM papers WHERE id = ?", (paper_id,))

    # --- Pages ---

    def save_page(self, page: Page) -> None:
        """Insert or update a single Page."""
        self.save_pages([page])

    def save_pages(self, pages: Sequence[Page]) -> None:
        """Insert or update a sequence of Page records."""
        if not pages:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO pages (paper_id, page, text)
                VALUES (?, ?, ?)
                ON CONFLICT(paper_id, page) DO UPDATE SET
                    text = excluded.text
                """,
                [(p.paper_id, p.page, p.text) for p in pages],
            )

    def get_pages(self, paper_id: str) -> list[Page]:
        """Return all pages for a paper ordered by page number."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT paper_id, page, text FROM pages WHERE paper_id = ? ORDER BY page",
                (paper_id,),
            ).fetchall()
        return [Page(paper_id=r["paper_id"], page=r["page"], text=r["text"]) for r in rows]

    # --- Chunks ---

    def save_chunk(self, chunk: Chunk) -> None:
        """Insert or update a single Chunk."""
        self.save_chunks([chunk])

    def save_chunks(self, chunks: Sequence[Chunk]) -> None:
        """Insert or update a sequence of Chunk records."""
        if not chunks:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO chunks (id, paper_id, page, section, text)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    paper_id = excluded.paper_id,
                    page = excluded.page,
                    section = excluded.section,
                    text = excluded.text
                """,
                [(c.id, c.paper_id, c.page, c.section, c.text) for c in chunks],
            )

    def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        """Fetch one Chunk by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, paper_id, page, section, text FROM chunks WHERE id = ?",
                (chunk_id,),
            ).fetchone()
        if row is None:
            return None
        row_keys = row.keys()
        section = row["section"] if "section" in row_keys and row["section"] else "Other"
        return Chunk(
            id=row["id"],
            paper_id=row["paper_id"],
            page=row["page"],
            section=section,
            text=row["text"],
        )

    def get_chunks(self, paper_id: str) -> list[Chunk]:
        """Return all chunks for a paper ordered by page then ID."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, paper_id, page, section, text
                FROM chunks
                WHERE paper_id = ?
                ORDER BY COALESCE(page, 0), id
                """,
                (paper_id,),
            ).fetchall()
        return [
            Chunk(
                id=r["id"],
                paper_id=r["paper_id"],
                page=r["page"],
                section=r["section"] if "section" in r.keys() and r["section"] else "Other",
                text=r["text"],
            )
            for r in rows
        ]

    # --- Evidence ---

    @staticmethod
    def _row_to_evidence(row: sqlite3.Row) -> Evidence:
        row_keys = row.keys()
        source_label = row["source_label"] if "source_label" in row_keys else None
        return Evidence(
            id=row["id"],
            paper_id=row["paper_id"],
            page=row["page"],
            quote=row["quote"],
            verified=bool(row["verified"]),
            source_label=source_label,
        )

    def _upsert_evidences_conn(
        self, conn: sqlite3.Connection, evidences: Sequence[Evidence]
    ) -> None:
        if not evidences:
            return
        conn.executemany(
            """
            INSERT INTO evidence (id, paper_id, page, quote, verified, source_label)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                paper_id = excluded.paper_id,
                page = excluded.page,
                quote = excluded.quote,
                verified = excluded.verified,
                source_label = excluded.source_label
            """,
            [
                (
                    ev.id,
                    ev.paper_id,
                    ev.page,
                    ev.quote,
                    1 if ev.verified else 0,
                    ev.source_label,
                )
                for ev in evidences
            ],
        )

    def save_evidence(self, evidence: Evidence) -> None:
        """Insert or update a single Evidence record."""
        self.save_evidences([evidence])

    def save_evidences(self, evidences: Sequence[Evidence]) -> None:
        """Insert or update multiple Evidence records."""
        if not evidences:
            return
        with self._connect() as conn:
            self._upsert_evidences_conn(conn, evidences)

    def get_evidence(self, evidence_id: str) -> Optional[Evidence]:
        """Fetch one Evidence record by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, paper_id, page, quote, verified, source_label FROM evidence WHERE id = ?",
                (evidence_id,),
            ).fetchone()
        return self._row_to_evidence(row) if row is not None else None

    def get_evidence_for_paper(self, paper_id: str) -> list[Evidence]:
        """Fetch all Evidence records belonging to a paper."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, paper_id, page, quote, verified, source_label
                FROM evidence
                WHERE paper_id = ?
                ORDER BY COALESCE(page, 0), id
                """,
                (paper_id,),
            ).fetchall()
        return [self._row_to_evidence(row) for row in rows]

    # --- Extractions ---

    def save_extraction(self, extraction: Extraction) -> None:
        """Save an Extraction and upsert all nested Evidence records."""
        all_evidence: list[Evidence] = []
        serialized_fields: dict[str, str] = {}
        for field_name in _EXTRACTION_FIELD_NAMES:
            field_obj: Field = getattr(extraction, field_name)
            all_evidence.extend(field_obj.evidence)
            serialized_fields[field_name] = json.dumps(
                {
                    "value": field_obj.value,
                    "edited": field_obj.edited,
                    "unverified": field_obj.unverified,
                    "original_value": field_obj.original_value,
                    "evidence_ids": [ev.id for ev in field_obj.evidence],
                }
            )

        with self._connect() as conn:
            self._upsert_evidences_conn(conn, all_evidence)
            conn.execute(
                """
                INSERT INTO extractions (
                    paper_id, objective_json, method_json, dataset_json,
                    metrics_json, results_json, limitations_json, future_work_json,
                    method_names_json, dataset_names_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(paper_id) DO UPDATE SET
                    objective_json = excluded.objective_json,
                    method_json = excluded.method_json,
                    dataset_json = excluded.dataset_json,
                    metrics_json = excluded.metrics_json,
                    results_json = excluded.results_json,
                    limitations_json = excluded.limitations_json,
                    future_work_json = excluded.future_work_json,
                    method_names_json = excluded.method_names_json,
                    dataset_names_json = excluded.dataset_names_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    extraction.paper_id,
                    serialized_fields["objective"],
                    serialized_fields["method"],
                    serialized_fields["dataset"],
                    serialized_fields["metrics"],
                    serialized_fields["results"],
                    serialized_fields["limitations"],
                    serialized_fields["future_work"],
                    json.dumps(extraction.method_names),
                    json.dumps(extraction.dataset_names),
                ),
            )

    def get_extraction(self, paper_id: str) -> Optional[Extraction]:
        """Reload an Extraction and resolve its nested Evidence records."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM extractions WHERE paper_id = ?",
                (paper_id,),
            ).fetchone()
            if row is None:
                return None

            ev_rows = conn.execute(
                "SELECT id, paper_id, page, quote, verified, source_label FROM evidence WHERE paper_id = ?",
                (paper_id,),
            ).fetchall()
            evidence_by_id = {r["id"]: self._row_to_evidence(r) for r in ev_rows}

        fields_kwargs: dict[str, Field] = {}
        for field_name in _EXTRACTION_FIELD_NAMES:
            raw = json.loads(row[f"{field_name}_json"])
            ev_list = [
                evidence_by_id[eid]
                for eid in raw.get("evidence_ids", [])
                if eid in evidence_by_id
            ]
            fields_kwargs[field_name] = Field(
                value=raw.get("value", "Not reported"),
                evidence=ev_list,
                edited=bool(raw.get("edited", False)),
                unverified=bool(raw.get("unverified", False)),
                original_value=raw.get("original_value"),
            )

        return Extraction(
            paper_id=row["paper_id"],
            method_names=json.loads(row["method_names_json"]),
            dataset_names=json.loads(row["dataset_names_json"]),
            **fields_kwargs,
        )

    # --- Answers ---

    @staticmethod
    def _row_to_answer(row: sqlite3.Row) -> Answer:
        raw_sentences = json.loads(row["sentences_json"])
        sentences = [AnswerSentence(**item) for item in raw_sentences]
        return Answer(
            question=row["question"],
            found=bool(row["found"]),
            sentences=sentences,
        )

    def save_answer(self, answer: Answer) -> int:
        """Save an Answer and return its SQLite row ID."""
        sentences_payload = [s.model_dump() for s in answer.sentences]
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO answers (question, found, sentences_json)
                VALUES (?, ?, ?)
                """,
                (answer.question, 1 if answer.found else 0, json.dumps(sentences_payload)),
            )
            return int(cursor.lastrowid)

    def get_answer(self, answer_id: int) -> Optional[Answer]:
        """Fetch one Answer by row ID."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM answers WHERE id = ?", (answer_id,)).fetchone()
        return self._row_to_answer(row) if row is not None else None

    def list_answers(self) -> list[Answer]:
        """List all saved Answers in insertion order."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM answers ORDER BY id").fetchall()
        return [self._row_to_answer(row) for row in rows]

    # --- Directions ---

    @staticmethod
    def _row_to_direction(row: sqlite3.Row) -> Direction:
        return Direction(
            title=row["title"],
            explanation=row["explanation"],
            first_experiment=row["first_experiment"],
            evidence_ids=json.loads(row["evidence_ids_json"]),
        )

    def save_direction(self, direction: Direction) -> int:
        """Save a Direction and return its SQLite row ID."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO directions (title, explanation, first_experiment, evidence_ids_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    direction.title,
                    direction.explanation,
                    direction.first_experiment,
                    json.dumps(direction.evidence_ids),
                ),
            )
            return int(cursor.lastrowid)

    def get_direction(self, direction_id: int) -> Optional[Direction]:
        """Fetch one Direction by row ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM directions WHERE id = ?",
                (direction_id,),
            ).fetchone()
        return self._row_to_direction(row) if row is not None else None

    def list_directions(self) -> list[Direction]:
        """List all saved Directions in insertion order."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM directions ORDER BY id").fetchall()
        return [self._row_to_direction(row) for row in rows]

    # --- Selected Papers ---

    def select_paper(self, paper_id: str, section: str = "default") -> None:
        """Mark a paper as selected in the given section."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO selected_papers (section, paper_id)
                VALUES (?, ?)
                ON CONFLICT(section, paper_id) DO NOTHING
                """,
                (section, paper_id),
            )

    def unselect_paper(self, paper_id: str, section: str = "default") -> None:
        """Remove a paper from the selected set for the given section."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM selected_papers WHERE section = ? AND paper_id = ?",
                (section, paper_id),
            )

    def set_selected_papers(
        self, paper_ids: Sequence[str], section: str = "default"
    ) -> None:
        """Replace the selected paper IDs for a section."""
        with self._connect() as conn:
            conn.execute("DELETE FROM selected_papers WHERE section = ?", (section,))
            conn.executemany(
                "INSERT INTO selected_papers (section, paper_id) VALUES (?, ?)",
                [(section, pid) for pid in paper_ids],
            )

    def get_selected_paper_ids(self, section: str = "default") -> list[str]:
        """Return selected paper IDs for a section."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT paper_id
                FROM selected_papers
                WHERE section = ?
                ORDER BY selected_at, paper_id
                """,
                (section,),
            ).fetchall()
        return [r["paper_id"] for r in rows]

    def get_selected_papers(self, section: str = "default") -> list[Paper]:
        """Return full Paper models for all selected papers in a section."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.*
                FROM papers p
                INNER JOIN selected_papers s ON s.paper_id = p.id
                WHERE s.section = ?
                ORDER BY s.selected_at, p.title
                """,
                (section,),
            ).fetchall()
        return [self._row_to_paper(row) for row in rows]

    # --- API Cache ---

    def set_api_cache(
        self,
        cache_key: str,
        source: str,
        payload: Any,
        created_at: Optional[float] = None,
    ) -> None:
        """Store a JSON-serializable API response in api_cache."""
        timestamp = time.time() if created_at is None else created_at
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO api_cache (cache_key, source, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    source = excluded.source,
                    payload_json = excluded.payload_json,
                    created_at = excluded.created_at
                """,
                (cache_key, source, json.dumps(payload), timestamp),
            )

    def get_api_cache(
        self, cache_key: str, max_age_seconds: Optional[float] = None
    ) -> Optional[Any]:
        """Return cached API JSON payload if present and not expired."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json, created_at FROM api_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            if max_age_seconds is not None and (time.time() - float(row["created_at"])) > max_age_seconds:
                conn.execute("DELETE FROM api_cache WHERE cache_key = ?", (cache_key,))
                return None
            return json.loads(row["payload_json"])

    # --- LLM Cache ---

    def set_llm_cache(
        self,
        cache_key: str,
        model: str,
        schema_name: str,
        response_text: str,
        created_at: Optional[float] = None,
    ) -> None:
        """Store a cached LLM response JSON string in llm_cache."""
        timestamp = time.time() if created_at is None else created_at
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO llm_cache (cache_key, model, schema_name, response_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    model = excluded.model,
                    schema_name = excluded.schema_name,
                    response_json = excluded.response_json,
                    created_at = excluded.created_at
                """,
                (cache_key, model, schema_name, response_text, timestamp),
            )

    def get_llm_cache(self, cache_key: str) -> Optional[str]:
        """Return cached LLM response string if present."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT response_json FROM llm_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        return str(row["response_json"]) if row is not None else None
