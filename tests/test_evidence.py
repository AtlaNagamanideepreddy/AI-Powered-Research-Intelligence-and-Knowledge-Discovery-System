# Unit and integration tests for evidence quote verification (exact, line-broken, wrong page, invented, changed number/negation, abstract).

from __future__ import annotations

from pathlib import Path

from src.api.gemini import FakeClient
from src.core.db import Database
from src.core.models import Evidence, Extraction, Field, Page, Paper
from src.services.evidence import normalize_for_evidence, verify_extraction, verify_quote
from src.services.extraction import (
    ExtractedFieldSchema,
    ExtractedQuote,
    PaperExtractionSchema,
    extract_paper,
)


def _sample_pages() -> list[Page]:
    return [
        Page(
            paper_id="p1",
            page=1,
            text=(
                "We propose a novel retrieval-augmented ﬁlter for open-domain question answering. "
                "Our algo-\nrithm achieves 44.5% exact match on Natural Questions."
            ),
        ),
        Page(
            paper_id="p1",
            page=2,
            text=(
                "The baseline model does not use external memory during inference, "
                "and latency remains below 120 ms across all benchmarks."
            ),
        ),
    ]


def test_normalize_ligatures_unicode_hyphens_and_spaces() -> None:
    raw = "A  “ﬁlter”\u00ad  for   algo-\nrithms — 2025"
    norm = normalize_for_evidence(raw)
    assert "filter" in norm
    assert "algorithms" in norm
    assert "  " not in norm


def test_verify_quote_exact_and_line_broken_ligature() -> None:
    pages = _sample_pages()

    exact_ev = Evidence(
        id="e1",
        paper_id="p1",
        page=1,
        quote="Our algorithm achieves 44.5% exact match on Natural Questions.",
    )
    res_exact = verify_quote(exact_ev, pages=pages)
    assert res_exact.verified is True
    assert res_exact.page == 1
    assert res_exact.source_label == "page 1"

    # Line-broken hyphen + ligature + slightly altered spacing/punctuation (fuzzy >= 0.92, >= 6 words).
    fuzzy_ev = Evidence(
        id="e2",
        paper_id="p1",
        page=1,
        quote="We propose a novel retrieval augmented filter for open domain question answering",
    )
    res_fuzzy = verify_quote(fuzzy_ev, pages=pages)
    assert res_fuzzy.verified is True
    assert res_fuzzy.page == 1


def test_verify_quote_wrong_page_is_corrected() -> None:
    pages = _sample_pages()
    wrong_page_ev = Evidence(
        id="e-wrong",
        paper_id="p1",
        page=1,
        quote="The baseline model does not use external memory during inference",
    )
    res = verify_quote(wrong_page_ev, pages=pages)
    assert res.verified is True
    assert res.page == 2
    assert res.source_label == "page 2"


def test_verify_quote_invented_quote_fails() -> None:
    pages = _sample_pages()
    invented = Evidence(
        id="e-inv",
        paper_id="p1",
        page=1,
        quote="We trained a 70B parameter transformer on 10 trillion tokens.",
    )
    res = verify_quote(invented, pages=pages)
    assert res.verified is False
    assert res.page is None
    assert res.source_label is None


def test_verify_quote_changed_number_and_changed_negation_fail() -> None:
    pages = _sample_pages()

    # Changed number: 44.5% -> 48.5% (must fail even if fuzzy string ratio > 0.92).
    changed_num = Evidence(
        id="e-num",
        paper_id="p1",
        page=1,
        quote="Our algorithm achieves 48.5% exact match on Natural Questions.",
    )
    res_num = verify_quote(changed_num, pages=pages)
    assert res_num.verified is False
    assert res_num.page is None

    # Changed negation: dropped "not" ("does use" instead of "does not use").
    changed_neg = Evidence(
        id="e-neg",
        paper_id="p1",
        page=2,
        quote="The baseline model does use external memory during inference and latency remains below 120 ms.",
    )
    res_neg = verify_quote(changed_neg, pages=pages)
    assert res_neg.verified is False
    assert res_neg.page is None


def test_verify_quote_abstract_and_field_unverified_flag() -> None:
    paper = Paper(
        id="p-abs",
        title="Abstract Only Study",
        abstract="We evaluate Dense Passage Retrieval on TriviaQA and achieve 52.1% accuracy.",
        text_status="abstract_only",
    )
    extraction = Extraction(
        paper_id="p-abs",
        objective=Field(
            value="Evaluate DPR on TriviaQA",
            evidence=[
                Evidence(
                    id="e-abs",
                    paper_id="p-abs",
                    page=1,
                    quote="We evaluate Dense Passage Retrieval on TriviaQA",
                )
            ],
        ),
        results=Field(
            value="Achieves 99.9% accuracy",
            evidence=[
                Evidence(
                    id="e-bad",
                    paper_id="p-abs",
                    page=1,
                    quote="achieve 99.9% accuracy",
                )
            ],
        ),
        limitations=Field(value="Not reported", evidence=[]),
    )

    verified = verify_extraction(extraction, pages=[], paper=paper)
    assert verified.objective.evidence[0].verified is True
    assert verified.objective.evidence[0].page is None
    assert verified.objective.evidence[0].source_label == "abstract"
    assert verified.objective.unverified is False

    assert verified.results.evidence[0].verified is False
    assert verified.results.evidence[0].page is None
    assert verified.results.unverified is True

    # "Not reported" is not marked unverified.
    assert verified.limitations.unverified is False


def test_extract_paper_runs_evidence_verification_and_persists(tmp_path: Path) -> None:
    db = Database(tmp_path / "ev_extract.db")
    paper = Paper(
        id="p-auto",
        title="Auto Verify Paper",
        origin="online",
        text_status="full_text",
    )
    db.save_paper(paper)
    db.save_pages(
        [
            Page(paper_id="p-auto", page=1, text="Introduction to our sparse retriever."),
            Page(paper_id="p-auto", page=2, text="Experiments show 61.2% F1 score on HotpotQA."),
        ]
    )

    fake = FakeClient(
        responses=[
            PaperExtractionSchema(
                objective=ExtractedFieldSchema(
                    value="Introduce sparse retriever",
                    quotes=[ExtractedQuote(quote="Introduction to our sparse retriever.", page=2)],
                ),
                results=ExtractedFieldSchema(
                    value="61.2% F1 on HotpotQA",
                    quotes=[ExtractedQuote(quote="Experiments show 61.2% F1 score on HotpotQA.", page=2)],
                ),
                limitations=ExtractedFieldSchema(
                    value="Fails on multi-hop queries",
                    quotes=[ExtractedQuote(quote="Completely invented limitation quote.", page=1)],
                ),
            )
        ],
        db=db,
    )

    saved = extract_paper(paper, db, fake)
    reloaded = db.get_extraction("p-auto")
    assert reloaded is not None
    assert reloaded == saved

    # Wrong page (2 -> 1) was corrected automatically.
    assert reloaded.objective.evidence[0].verified is True
    assert reloaded.objective.evidence[0].page == 1
    assert reloaded.objective.unverified is False

    # Exact match on page 2.
    assert reloaded.results.evidence[0].verified is True
    assert reloaded.results.evidence[0].page == 2
    assert reloaded.results.unverified is False

    # Invented quote failed verification -> field marked unverified.
    assert reloaded.limitations.evidence[0].verified is False
    assert reloaded.limitations.evidence[0].page is None
    assert reloaded.limitations.unverified is True
