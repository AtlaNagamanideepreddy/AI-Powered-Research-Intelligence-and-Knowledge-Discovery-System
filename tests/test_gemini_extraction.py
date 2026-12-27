# Offline tests for GeminiClient, FakeClient, structured paper extraction, page-group merging, and Library Extract UI.

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel
from streamlit.testing.v1 import AppTest

from src.api.gemini import (
    FakeClient,
    GeminiClient,
    GeminiError,
    GeminiQuotaError,
    compute_llm_cache_key,
)
from src.core.config import Settings
from src.core.db import Database
from src.core.models import Page, Paper
from src.services.extraction import (
    EXTRACTION_INSTRUCTION,
    ExtractedFieldSchema,
    ExtractedQuote,
    PaperExtractionSchema,
    build_extraction_prompt,
    extract_paper,
    extract_selected_papers,
    split_pages_into_groups,
)
from src.services.library import LibraryService, SECTION_ONLINE

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


class _SampleSchema(BaseModel):
    topic: str
    count: int


class _AlternateSchema(BaseModel):
    topic: str
    count: int
    extra: str = "x"


class _MockSDKModels:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _MockSDKClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.models = _MockSDKModels(outcomes)


def test_gemini_client_caches_by_prompt_model_and_schema(tmp_path: Path) -> None:
    db = Database(tmp_path / "llm.db")
    settings = Settings(gemini_api_key="secret-gemini-key", gemini_model="gemini-3.8-flash")
    sdk = _MockSDKClient(
        [
            SimpleNamespace(parsed=_SampleSchema(topic="RAG", count=3), text=None),
            SimpleNamespace(parsed=_SampleSchema(topic="NLP", count=5), text=None),
            SimpleNamespace(parsed=_AlternateSchema(topic="RAG", count=3, extra="y"), text=None),
        ]
    )
    client = GeminiClient(
        settings=settings,
        db=db,
        sleep_fn=lambda _s: None,
        sdk_client=sdk,
    )

    first = client.generate("Summarize RAG", _SampleSchema)
    assert first == _SampleSchema(topic="RAG", count=3)
    assert len(sdk.models.calls) == 1
    assert sdk.models.calls[0]["model"] == "gemini-3.8-flash"

    # Identical prompt + model + schema hits SQLite cache without calling SDK.
    cached = client.generate("Summarize RAG", _SampleSchema)
    assert cached == first
    assert len(sdk.models.calls) == 1

    # Different prompt misses cache.
    second = client.generate("Summarize NLP", _SampleSchema)
    assert second.topic == "NLP"
    assert len(sdk.models.calls) == 2

    # Different schema misses cache.
    third = client.generate("Summarize RAG", _AlternateSchema)
    assert third.extra == "y"
    assert len(sdk.models.calls) == 3

    # Different model misses cache.
    k1 = compute_llm_cache_key("Summarize RAG", "gemini-3.8-flash", _SampleSchema)
    k2 = compute_llm_cache_key("Summarize RAG", "gemini-other", _SampleSchema)
    assert k1 != k2


def test_gemini_client_retries_invalid_json_and_429_with_friendly_quota_error(tmp_path: Path) -> None:
    db = Database(tmp_path / "retry.db")
    sleeps: list[float] = []
    sdk = _MockSDKClient(
        [
            SimpleNamespace(parsed=None, text="{not valid json"),
            RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded for secret-key-123"),
            SimpleNamespace(parsed=None, text='{"topic": "Recovered", "count": 2}'),
        ]
    )
    client = GeminiClient(
        api_key="secret-key-123",
        model="gemini-3.8-flash",
        db=db,
        max_retries=3,
        sleep_fn=sleeps.append,
        sdk_client=sdk,
    )

    res = client.generate("Test retries", _SampleSchema)
    assert res == _SampleSchema(topic="Recovered", count=2)
    assert len(sdk.models.calls) == 3
    assert sleeps == [1.0, 2.0]

    # Exhausting 429 retries raises friendly GeminiQuotaError without leaking secret key.
    exhausted_sdk = _MockSDKClient(
        [RuntimeError("429 RESOURCE_EXHAUSTED secret-key-123") for _ in range(3)]
    )
    quota_client = GeminiClient(
        api_key="secret-key-123",
        model="gemini-3.8-flash",
        max_retries=2,
        sleep_fn=lambda _s: None,
        sdk_client=exhausted_sdk,
    )
    with pytest.raises(GeminiQuotaError) as exc_info:
        quota_client.generate("Trigger quota", _SampleSchema)
    assert "quota" in str(exc_info.value).lower()
    assert "secret-key-123" not in str(exc_info.value)


def test_fake_client_retries_and_caches(tmp_path: Path) -> None:
    db = Database(tmp_path / "fake.db")
    fake = FakeClient(
        responses=[
            "not-json",
            RuntimeError("429 rate limit"),
            PaperExtractionSchema(
                objective=ExtractedFieldSchema(
                    value="Evaluate RAG",
                    quotes=[ExtractedQuote(quote="We evaluate RAG on QA.", page=1)],
                ),
                method_names=["RAG"],
            ),
        ],
        db=db,
        max_retries=3,
    )
    out = fake.generate("prompt-1", PaperExtractionSchema)
    assert out.objective.value == "Evaluate RAG"
    assert fake.calls == 3

    # Cached on repeat.
    cached = fake.generate("prompt-1", PaperExtractionSchema)
    assert cached == out
    assert fake.calls == 3


def test_extraction_prompt_markers_splitting_merging_and_immediate_save(tmp_path: Path) -> None:
    db = Database(tmp_path / "extract.db")
    paper1 = Paper(
        id="p1",
        title="Multi-Page RAG Study",
        origin="online",
        text_status="full_text",
    )
    paper2 = Paper(
        id="p2",
        title="Failing Paper",
        origin="online",
        text_status="abstract_only",
        abstract="Short abstract.",
    )
    paper3 = Paper(
        id="p3",
        title="Metadata Only Paper",
        origin="online",
        text_status="metadata_only",
    )
    for p in (paper1, paper2, paper3):
        db.save_paper(p)

    pages = [
        Page(paper_id="p1", page=1, text="Page one introduces the RAG objective and DPR method."),
        Page(paper_id="p1", page=2, text="Page two evaluates on Natural Questions with Exact Match."),
        Page(paper_id="p1", page=3, text="Page three reports 44.5 EM and discusses stale index limitations."),
    ]
    db.save_pages(pages)

    prompt = build_extraction_prompt(paper1, pages[:2])
    assert EXTRACTION_INSTRUCTION in prompt
    assert "<paper>" in prompt and "</paper>" in prompt
    assert "[PAGE 1]" in prompt and "[PAGE 2]" in prompt

    groups = split_pages_into_groups(pages, max_pages_per_group=2)
    assert len(groups) == 2
    assert [p.page for p in groups[0]] == [1, 2]
    assert [p.page for p in groups[1]] == [3]

    # FakeClient returns group 1 then group 2 for paper1, then raises an error for paper2.
    fake = FakeClient(
        responses=[
            PaperExtractionSchema(
                objective=ExtractedFieldSchema(
                    value="Improve open-domain QA",
                    quotes=[ExtractedQuote(quote="Page one introduces the RAG objective", page=1)],
                ),
                method=ExtractedFieldSchema(
                    value="Retrieval-Augmented Generation",
                    quotes=[ExtractedQuote(quote="DPR method.", page=1)],
                ),
                dataset=ExtractedFieldSchema(
                    value="Natural Questions",
                    quotes=[ExtractedQuote(quote="evaluates on Natural Questions", page=2)],
                ),
                metrics=ExtractedFieldSchema(value="Exact Match"),
                method_names=["RAG", "DPR"],
                dataset_names=["Natural Questions"],
            ),
            PaperExtractionSchema(
                results=ExtractedFieldSchema(
                    value="Achieves 44.5 Exact Match",
                    quotes=[ExtractedQuote(quote="reports 44.5 EM", page=3)],
                ),
                limitations=ExtractedFieldSchema(
                    value="Index can become stale",
                    quotes=[ExtractedQuote(quote="stale index limitations.", page=3)],
                ),
                future_work=ExtractedFieldSchema(value="Not reported", quotes=[]),
                method_names=["RAG"],
                dataset_names=["TriviaQA"],
            ),
            GeminiError("Simulated failure on paper 2"),
        ],
        db=db,
        max_retries=0,
    )

    progress_events: list[tuple[int, int, str]] = []
    batch = extract_selected_papers(
        [paper1, paper2, paper3],
        db,
        fake,
        progress_callback=lambda idx, total, p: progress_events.append((idx, total, p.id)),
        max_pages_per_group=2,
    )

    assert progress_events == [(1, 3, "p1"), (2, 3, "p2"), (3, 3, "p3")]
    assert batch.succeeded == ["p1"]
    assert "p2" in batch.failed
    assert "p3" in batch.skipped

    # Paper 1 was saved immediately even though paper 2 failed.
    saved_ext = db.get_extraction("p1")
    assert saved_ext is not None
    assert saved_ext.objective.value == "Improve open-domain QA"
    assert saved_ext.objective.evidence[0].page == 1
    assert saved_ext.dataset.evidence[0].page == 2
    assert saved_ext.results.evidence[0].page == 3
    assert saved_ext.future_work.value == "Not reported"
    assert saved_ext.future_work.evidence == []
    assert saved_ext.method_names == ["RAG", "DPR"]
    assert saved_ext.dataset_names == ["Natural Questions", "TriviaQA"]


def test_library_ui_extract_button_requires_key_and_runs_with_fake_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "ui_extract.db"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "")

    service = LibraryService(Database(db_path))
    paper = Paper(
        id="p-ui-1",
        title="UI Extraction Paper",
        abstract="We propose MethodX evaluated on DatasetY.",
        origin="online",
        text_status="abstract_only",
    )
    service.add_paper(paper)
    service.select_paper("p-ui-1", section=SECTION_ONLINE)

    # 1. Missing GEMINI_API_KEY shows a clear error in Library UI (isolated from real .env).
    empty_env = tmp_path / ".env.empty"
    empty_env.write_text(f"DB_PATH={db_path}\nDATA_DIR={tmp_path}\n", encoding="utf-8")
    from src.core import config as config_mod

    real_load_settings = config_mod.load_settings
    monkeypatch.setattr(
        config_mod,
        "load_settings",
        lambda *a, **kw: real_load_settings(env_path=empty_env),
    )

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.sidebar.radio[0].set_value("Library").run()
    analyse_btn = [b for b in at.button if b.label == "Analyse selected"][0]
    analyse_btn.click().run()
    assert not at.exception
    assert any("GEMINI_API_KEY" in err.value for err in at.error)

    # 2. With key set in a temp .env and FakeClient patched into pipeline, Analyse saves to SQLite.
    temp_env = tmp_path / ".env"
    temp_env.write_text(
        f"GEMINI_API_KEY=fake-test-key\nDB_PATH={db_path}\nDATA_DIR={tmp_path}\n",
        encoding="utf-8",
    )
    import numpy as np
    from src.services import pipeline as pipeline_mod

    monkeypatch.setattr(
        config_mod,
        "load_settings",
        lambda *a, **kw: real_load_settings(env_path=temp_env),
    )

    fake_schema = PaperExtractionSchema(
        objective=ExtractedFieldSchema(value="Test objective"),
        method=ExtractedFieldSchema(value="MethodX"),
        dataset=ExtractedFieldSchema(value="DatasetY"),
        method_names=["MethodX"],
        dataset_names=["DatasetY"],
    )
    monkeypatch.setattr(
        pipeline_mod,
        "SentenceTransformerEmbedder",
        lambda *a, **kw: SimpleNamespace(
            encode=lambda texts: np.ones((len(texts), 4), dtype=np.float32)
        ),
    )
    monkeypatch.setattr(
        pipeline_mod,
        "GeminiClient",
        lambda **kwargs: FakeClient(responses=[fake_schema], db=kwargs.get("db")),
    )

    at2 = AppTest.from_file(APP_PATH, default_timeout=15)
    at2.run()
    at2.sidebar.radio[0].set_value("Library").run()
    analyse_btn2 = [b for b in at2.button if b.label == "Analyse selected"][0]
    analyse_btn2.click().run()
    assert not at2.exception
    assert any("Analysed and saved 1 paper(s)" in s.value for s in at2.success)

    saved = service.db.get_extraction("p-ui-1")
    assert saved is not None
    assert saved.method.value == "MethodX"
