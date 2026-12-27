# Tests for evaluation review-sheet generation, 50-edge sampling, and human-marked report scoring.

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from eval.run_eval import (
    SHEET_FILENAMES,
    generate_report,
    main as eval_cli_main,
    prepare_review_sheets,
)
from src.core.db import Database
from src.core.models import (
    Answer,
    AnswerSentence,
    Evidence,
    Extraction,
    Field,
    Paper,
)


def _seed_eval_db(db: Database) -> None:
    p1 = Paper(
        id="p1",
        title="RAG Paper 1",
        authors=[f"Author {i}" for i in range(30)],
        topics=[f"Topic {i}" for i in range(30)],
        origin="online",
        text_status="full_text",
    )
    db.save_paper(p1)
    db.save_extraction(
        Extraction(
            paper_id="p1",
            objective=Field(
                value="Improve open-domain QA",
                evidence=[
                    Evidence(
                        id="ev1",
                        paper_id="p1",
                        page=1,
                        quote="We improve open-domain QA.",
                        verified=True,
                    )
                ],
                unverified=False,
            ),
            method=Field(value="RAG", evidence=[], unverified=True),
            method_names=["RAG"],
            dataset_names=["NQ"],
        )
    )
    db.save_answer(
        Answer(
            question="What method is used?",
            found=True,
            sentences=[AnswerSentence(text="It uses RAG.", chunk_ids=["p1:p1:c000"])],
        )
    )
    db.save_answer(
        Answer(
            question="What is the secret cake recipe?",
            found=False,
            sentences=[],
        )
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_prepare_sheets_leaves_marks_blank_and_caps_graph_at_50(tmp_path: Path) -> None:
    db = Database(tmp_path / "eval.db")
    _seed_eval_db(db)

    gold_path = tmp_path / "gold.csv"
    gold_path.write_text(
        "paper_id,field,correct_value,page\n"
        "p1,objective,Improve open-domain QA,1\n"
        "p1,method,Retrieval-Augmented Generation,2\n",
        encoding="utf-8",
    )
    questions_path = tmp_path / "questions.csv"
    questions_path.write_text(
        "question,answerable,expected_paper\n"
        "What method is used?,yes,p1\n"
        "What is the secret cake recipe?,no,\n",
        encoding="utf-8",
    )

    sheets_dir = tmp_path / "sheets"
    outputs = prepare_review_sheets(
        db,
        gold_path=gold_path,
        questions_path=questions_path,
        sheets_dir=sheets_dir,
        seed=123,
    )
    assert set(outputs.keys()) == set(SHEET_FILENAMES.keys())

    # Every generated sheet has blank 'mark' values (never auto-filled).
    for key, path in outputs.items():
        rows = _read_csv(path)
        assert all(r["mark"] == "" for r in rows), f"Sheet {key} had pre-filled marks!"

    # Field & page sheets have 2 rows.
    assert len(_read_csv(outputs["field_accuracy"])) == 2
    assert len(_read_csv(outputs["page_accuracy"])) == 2
    # Citation support has 1 answerable row; refusals has 1 unanswerable row.
    assert len(_read_csv(outputs["citation_support"])) == 1
    assert len(_read_csv(outputs["refusals"])) == 1
    # Graph has 62 edges (30 authors + 30 topics + 1 method + 1 dataset) -> capped at 50.
    assert len(_read_csv(outputs["graph_edges"])) == 50

    # Unmarked sheets must report "Not yet marked" without inventing numbers.
    report_path = tmp_path / "report.md"
    report = generate_report(
        sheets_dir=sheets_dir,
        timings_path=tmp_path / "missing_timings.csv",
        report_path=report_path,
    )
    assert "Not yet marked" in report
    assert "No timings recorded yet" in report


def test_marked_sheets_produce_exact_report_with_timings(tmp_path: Path) -> None:
    db = Database(tmp_path / "eval_marked.db")
    _seed_eval_db(db)

    gold_path = tmp_path / "gold.csv"
    gold_path.write_text(
        "paper_id,field,correct_value,page\n"
        "p1,objective,Improve open-domain QA,1\n"
        "p1,method,RAG,2\n"
        "p1,dataset,NQ,3\n"
        "p1,results,Not reported,\n",
        encoding="utf-8",
    )
    questions_path = tmp_path / "questions.csv"
    questions_path.write_text(
        "question,answerable,expected_paper\n"
        "What method is used?,true,p1\n"
        "What is the secret cake recipe?,false,\n",
        encoding="utf-8",
    )

    sheets_dir = tmp_path / "sheets"
    outputs = prepare_review_sheets(
        db,
        gold_path=gold_path,
        questions_path=questions_path,
        sheets_dir=sheets_dir,
        seed=7,
    )

    # Mark sample sheets:
    # field_accuracy: 3 marked (1, 1, 0) + 1 blank -> 2/3 = 66.7%
    f_rows = _read_csv(outputs["field_accuracy"])
    f_rows[0]["mark"] = "1"
    f_rows[1]["mark"] = "yes"
    f_rows[2]["mark"] = "0"
    f_rows[3]["mark"] = ""  # unmarked row must be excluded
    _write_csv(outputs["field_accuracy"], list(f_rows[0].keys()), f_rows)

    # page_accuracy: 2 marked (1, 0) -> 1/2 = 50.0%
    p_rows = _read_csv(outputs["page_accuracy"])
    p_rows[0]["mark"] = "1"
    p_rows[1]["mark"] = "no"
    _write_csv(outputs["page_accuracy"], list(p_rows[0].keys()), p_rows)

    # citation_support: 1/1 = 100.0%
    c_rows = _read_csv(outputs["citation_support"])
    c_rows[0]["mark"] = "pass"
    _write_csv(outputs["citation_support"], list(c_rows[0].keys()), c_rows)

    # refusals: 1/1 = 100.0%
    r_rows = _read_csv(outputs["refusals"])
    r_rows[0]["mark"] = "1"
    _write_csv(outputs["refusals"], list(r_rows[0].keys()), r_rows)

    # graph_edges: mark first 4 rows (3 pass, 1 fail) -> 3/4 = 75.0%
    g_rows = _read_csv(outputs["graph_edges"])
    g_rows[0]["mark"] = "1"
    g_rows[1]["mark"] = "1"
    g_rows[2]["mark"] = "1"
    g_rows[3]["mark"] = "0"
    _write_csv(outputs["graph_edges"], list(g_rows[0].keys()), g_rows)

    timings_path = tmp_path / "timings.csv"
    timings_path.write_text(
        "timestamp_utc,paper_id,stage,duration_s,status\n"
        "2026-12-27T10:00:00+00:00,p1,download_text_chunks,0.5000,processed\n"
        "2026-12-27T10:00:01+00:00,p1,embeddings,0.2000,computed\n"
        "2026-12-27T10:00:02+00:00,p1,extraction_verify,1.3000,extracted\n",
        encoding="utf-8",
    )

    report_path = tmp_path / "report.md"
    exit_code = eval_cli_main(
        [
            "--score",
            "--sheets-dir",
            str(sheets_dir),
            "--timings",
            str(timings_path),
            "--report",
            str(report_path),
        ]
    )
    assert exit_code == 0

    report = report_path.read_text(encoding="utf-8")
    assert "| Field accuracy | 3 / 4 | 2 | 66.7% |" in report
    assert "| Page accuracy | 2 / 4 | 1 | 50.0% |" in report
    assert "| Citation support | 1 / 1 | 1 | 100.0% |" in report
    assert "| Refusals | 1 / 1 | 1 | 100.0% |" in report
    assert "| Graph edges (random sample <= 50) | 4 / 50 | 3 | 75.0% |" in report
    assert "| download_text_chunks | 1 | 0.5000 | 0.5000 | 0.5000 | 0.5000 |" in report
    assert "| embeddings | 1 | 0.2000 | 0.2000 | 0.2000 | 0.2000 |" in report
    assert "| extraction_verify | 1 | 1.3000 | 1.3000 | 1.3000 | 1.3000 |" in report


def test_invalid_mark_raises_clear_error(tmp_path: Path) -> None:
    sheets_dir = tmp_path / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    bad_sheet = sheets_dir / SHEET_FILENAMES["field_accuracy"]
    bad_sheet.write_text(
        "paper_id,field,gold_value,extracted_value,verified,mark\n"
        "p1,objective,A,A,True,maybe\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid mark value"):
        generate_report(
            sheets_dir=sheets_dir,
            timings_path=tmp_path / "timings.csv",
            report_path=tmp_path / "report.md",
        )
