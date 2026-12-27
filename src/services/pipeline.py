# Unified analysis pipeline running download, text, chunks, embeddings, extraction, and verification.

from __future__ import annotations

import csv
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field as PydanticField

from src.api.base import redact_secrets
from src.api.gemini import GeminiClient
from src.core.config import Settings, load_settings
from src.core.db import Database
from src.core.models import Paper
from src.services.extraction import LLMClient, extract_paper
from src.services.library import LibraryService
from src.services.qa import Embedder, SentenceTransformerEmbedder, normalize_vectors


class PaperPipelineOutcome(BaseModel):
    """Per-paper status for each pipeline stage."""

    paper_id: str
    paper_title: str
    text_stage: str = "skipped"       # "processed" | "skipped" | "failed"
    embeddings_stage: str = "skipped" # "computed" | "skipped" | "failed"
    extraction_stage: str = "skipped" # "extracted" | "skipped" | "failed"
    warnings: list[str] = PydanticField(default_factory=list)


class PipelineResult(BaseModel):
    """Aggregated outcome across all selected papers, including stage timings."""

    succeeded: list[str] = PydanticField(default_factory=list)
    skipped: dict[str, str] = PydanticField(default_factory=dict)
    failed: dict[str, str] = PydanticField(default_factory=dict)
    outcomes: list[PaperPipelineOutcome] = PydanticField(default_factory=list)
    timings: list[dict[str, Any]] = PydanticField(default_factory=list)


def _embedding_cache_file(embeddings_dir: Path, paper_id: str) -> Path:
    digest = hashlib.sha256(paper_id.encode("utf-8")).hexdigest()[:16]
    return embeddings_dir / f"{digest}.npy"


def log_stage_timings(
    timings: Sequence[dict[str, Any]],
    timings_path: Path,
) -> None:
    """Append stage durations to data/timings.csv without logging API keys or paper text."""
    if not timings:
        return
    timings_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not timings_path.exists() or timings_path.stat().st_size == 0
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    fieldnames = ["timestamp_utc", "paper_id", "stage", "duration_s", "status"]
    with timings_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for row in timings:
            writer.writerow(
                {
                    "timestamp_utc": now_utc,
                    "paper_id": str(row.get("paper_id", "")),
                    "stage": str(row.get("stage", "")),
                    "duration_s": float(row.get("duration_s", 0.0)),
                    "status": str(row.get("status", "")),
                }
            )


def analyse_selected_papers(
    papers: Sequence[Paper],
    db: Database,
    *,
    settings: Optional[Settings] = None,
    llm_client: Optional[LLMClient] = None,
    embedder: Optional[Embedder] = None,
    http_get: Optional[Callable[..., Any]] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    force_reextract: bool = False,
) -> PipelineResult:
    """Run download, text, chunks, embeddings, extraction, and verification for selected papers."""
    active_settings = settings or load_settings()
    library = LibraryService(db)
    embeddings_dir = Path(active_settings.data_dir) / "embeddings"
    secrets = [
        active_settings.gemini_api_key,
        active_settings.openalex_api_key,
        active_settings.semantic_scholar_api_key,
    ]

    active_embedder: Optional[Embedder] = embedder
    active_llm: Optional[LLMClient] = llm_client

    result = PipelineResult()
    total = len(papers)

    for idx, paper in enumerate(papers, start=1):
        current_paper = db.get_paper(paper.id) or paper
        outcome = PaperPipelineOutcome(paper_id=current_paper.id, paper_title=current_paper.title)

        if progress_callback is not None:
            progress_callback(idx, total, f"Analysing ({idx}/{total}): {current_paper.title[:55]}")

        # --- Stage 1: Download, text extraction, and chunking ---
        t0 = time.perf_counter()
        try:
            existing_chunks = db.get_chunks(current_paper.id)
            if current_paper.text_status == "metadata_only":
                if active_settings.demo_mode:
                    if (current_paper.abstract or "").strip():
                        ingest = library.use_abstract_only(current_paper.id)
                        current_paper = ingest.paper
                        outcome.text_stage = "processed"
                        outcome.warnings.append(
                            "DEMO_MODE=1: skipped online PDF download; stored abstract only."
                        )
                    else:
                        outcome.text_stage = "skipped"
                        outcome.warnings.append("DEMO_MODE=1: no local PDF or abstract available.")
                else:
                    ingest = library.download_and_extract_paper(
                        current_paper.id,
                        pdfs_dir=active_settings.pdfs_dir,
                        http_get=http_get,
                        fallback_to_abstract=True,
                    )
                    current_paper = ingest.paper
                    outcome.text_stage = "processed"
                    if ingest.warning:
                        outcome.warnings.append(ingest.warning)
            elif current_paper.text_status == "full_text" and not existing_chunks:
                if current_paper.pdf_path and Path(current_paper.pdf_path).exists():
                    ingest = library.extract_local_paper_pdf(current_paper.id)
                    current_paper = ingest.paper
                    outcome.text_stage = "processed"
                else:
                    outcome.text_stage = "skipped"
            elif current_paper.text_status == "abstract_only" and not existing_chunks:
                if (current_paper.abstract or "").strip():
                    ingest = library.use_abstract_only(current_paper.id)
                    current_paper = ingest.paper
                    outcome.text_stage = "processed"
            else:
                outcome.text_stage = "skipped"
        except Exception as exc:
            outcome.text_stage = "failed"
            result.failed[current_paper.id] = redact_secrets(str(exc), secrets)
            result.outcomes.append(outcome)
            result.timings.append(
                {
                    "paper_id": current_paper.id,
                    "stage": "download_text_chunks",
                    "duration_s": round(time.perf_counter() - t0, 4),
                    "status": "failed",
                }
            )
            continue

        result.timings.append(
            {
                "paper_id": current_paper.id,
                "stage": "download_text_chunks",
                "duration_s": round(time.perf_counter() - t0, 4),
                "status": outcome.text_stage,
            }
        )

        # --- Stage 2: Chunk embeddings ---
        t1 = time.perf_counter()
        chunks = db.get_chunks(current_paper.id)
        if chunks:
            emb_file = _embedding_cache_file(embeddings_dir, current_paper.id)
            need_compute = True
            if emb_file.exists():
                try:
                    cached_arr = np.load(emb_file)
                    if getattr(cached_arr, "shape", (0,))[0] == len(chunks):
                        need_compute = False
                except Exception:
                    need_compute = True

            if need_compute:
                try:
                    if active_embedder is None:
                        active_embedder = SentenceTransformerEmbedder(active_settings.embedding_model)
                    vecs = normalize_vectors(active_embedder.encode([c.text for c in chunks]))
                    embeddings_dir.mkdir(parents=True, exist_ok=True)
                    np.save(emb_file, vecs)
                    outcome.embeddings_stage = "computed"
                except Exception as exc:
                    outcome.embeddings_stage = "failed"
                    result.failed[current_paper.id] = redact_secrets(str(exc), secrets)
                    result.outcomes.append(outcome)
                    result.timings.append(
                        {
                            "paper_id": current_paper.id,
                            "stage": "embeddings",
                            "duration_s": round(time.perf_counter() - t1, 4),
                            "status": "failed",
                        }
                    )
                    continue
            else:
                outcome.embeddings_stage = "skipped"
        else:
            outcome.embeddings_stage = "skipped"

        result.timings.append(
            {
                "paper_id": current_paper.id,
                "stage": "embeddings",
                "duration_s": round(time.perf_counter() - t1, 4),
                "status": outcome.embeddings_stage,
            }
        )

        # --- Stage 3: Extraction & evidence verification ---
        t2 = time.perf_counter()
        existing_extraction = None if force_reextract else db.get_extraction(current_paper.id)
        if existing_extraction is not None:
            outcome.extraction_stage = "skipped"
            result.timings.append(
                {
                    "paper_id": current_paper.id,
                    "stage": "extraction_verify",
                    "duration_s": round(time.perf_counter() - t2, 4),
                    "status": "skipped",
                }
            )
            if outcome.text_stage == "skipped" and outcome.embeddings_stage == "skipped":
                result.skipped[current_paper.id] = "Already analysed (all stages up to date)."
            else:
                result.succeeded.append(current_paper.id)
            result.outcomes.append(outcome)
            continue

        pages = db.get_pages(current_paper.id)
        if not pages and not (current_paper.abstract or "").strip():
            outcome.extraction_stage = "skipped"
            result.skipped[current_paper.id] = (
                f"No extracted text or abstract (text_status='{current_paper.text_status}')."
            )
            result.outcomes.append(outcome)
            continue

        try:
            if active_llm is None:
                active_llm = GeminiClient(settings=active_settings, db=db)
            extract_paper(current_paper, db, active_llm)
            outcome.extraction_stage = "extracted"
            result.succeeded.append(current_paper.id)
            result.timings.append(
                {
                    "paper_id": current_paper.id,
                    "stage": "extraction_verify",
                    "duration_s": round(time.perf_counter() - t2, 4),
                    "status": "extracted",
                }
            )
        except Exception as exc:
            outcome.extraction_stage = "failed"
            result.failed[current_paper.id] = redact_secrets(str(exc), secrets)
            result.timings.append(
                {
                    "paper_id": current_paper.id,
                    "stage": "extraction_verify",
                    "duration_s": round(time.perf_counter() - t2, 4),
                    "status": "failed",
                }
            )

        result.outcomes.append(outcome)

    log_stage_timings(result.timings, Path(active_settings.data_dir) / "timings.csv")
    return result
