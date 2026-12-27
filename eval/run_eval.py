# Evaluation harness: prepares unmarked human review sheets and scores marked sheets into eval/report.md.

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from pydantic import BaseModel

from src.core.config import load_settings
from src.core.db import Database
from src.services.graph import build_knowledge_graph

DEFAULT_EVAL_DIR = Path("eval")
DEFAULT_SHEETS_DIR = DEFAULT_EVAL_DIR / "sheets"
DEFAULT_GOLD_PATH = DEFAULT_EVAL_DIR / "gold.csv"
DEFAULT_QUESTIONS_PATH = DEFAULT_EVAL_DIR / "questions.csv"
DEFAULT_REPORT_PATH = DEFAULT_EVAL_DIR / "report.md"
DEFAULT_TIMINGS_PATH = Path("data/timings.csv")

MAX_GRAPH_SAMPLE_EDGES = 50

SHEET_FILENAMES: dict[str, str] = {
    "field_accuracy": "field_accuracy_sheet.csv",
    "page_accuracy": "page_accuracy_sheet.csv",
    "citation_support": "citation_support_sheet.csv",
    "refusals": "refusals_sheet.csv",
    "graph_edges": "graph_edges_sheet.csv",
}

SHEET_LABELS: dict[str, str] = {
    "field_accuracy": "Field accuracy",
    "page_accuracy": "Page accuracy",
    "citation_support": "Citation support",
    "refusals": "Refusals",
    "graph_edges": "Graph edges (random sample <= 50)",
}

_PASS_TOKENS = {"1", "true", "yes", "y", "pass", "correct", "ok"}
_FAIL_TOKENS = {"0", "false", "no", "n", "fail", "incorrect", "wrong"}


class SheetScore(BaseModel):
    """Computed score summary for one human-marked review sheet."""

    metric: str
    total_rows: int = 0
    marked_rows: int = 0
    passed_rows: int = 0
    accuracy: Optional[float] = None


class TimingSummary(BaseModel):
    """Aggregated timing statistics for one pipeline stage."""

    stage: str
    count: int
    total_s: float
    mean_s: float
    min_s: float
    max_s: float


def ensure_eval_templates(
    gold_path: Path = DEFAULT_GOLD_PATH,
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
) -> None:
    """Create header-only gold.csv and questions.csv templates if they do not exist."""
    if not gold_path.exists():
        gold_path.parent.mkdir(parents=True, exist_ok=True)
        gold_path.write_text("paper_id,field,correct_value,page\n", encoding="utf-8")
    if not questions_path.exists():
        questions_path.parent.mkdir(parents=True, exist_ok=True)
        questions_path.write_text("question,answerable,expected_paper\n", encoding="utf-8")


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return [dict(row) for row in reader]


def _write_csv_rows(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _is_truthy_str(val: str) -> bool:
    return (val or "").strip().lower() in {"1", "true", "yes", "y"}


def prepare_review_sheets(
    db: Database,
    *,
    gold_path: Path = DEFAULT_GOLD_PATH,
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
    sheets_dir: Path = DEFAULT_SHEETS_DIR,
    seed: int = 42,
    max_graph_edges: int = MAX_GRAPH_SAMPLE_EDGES,
) -> dict[str, Path]:
    """Generate the 5 unmarked CSV review sheets from SQLite + gold/questions CSVs."""
    ensure_eval_templates(gold_path, questions_path)
    gold_rows = _read_csv_rows(gold_path)
    question_rows = _read_csv_rows(questions_path)

    field_rows: list[dict[str, Any]] = []
    page_rows: list[dict[str, Any]] = []

    for grow in gold_rows:
        pid = (grow.get("paper_id") or "").strip()
        field_name = (grow.get("field") or "").strip()
        correct_value = grow.get("correct_value", "")
        gold_page = grow.get("page", "")

        ext = db.get_extraction(pid) if pid else None
        field_obj = getattr(ext, field_name, None) if (ext and field_name) else None

        extracted_val = field_obj.value if field_obj is not None else "Not extracted"
        field_unverified = bool(field_obj.unverified) if field_obj is not None else True
        ev_list = list(field_obj.evidence) if field_obj is not None else []
        first_ev = ev_list[0] if ev_list else None
        predicted_page: Any = ""
        quote = ""
        if first_ev is not None:
            predicted_page = (
                first_ev.page
                if first_ev.page is not None
                else (first_ev.source_label or "")
            )
            quote = first_ev.quote

        field_rows.append(
            {
                "paper_id": pid,
                "field": field_name,
                "gold_value": correct_value,
                "extracted_value": extracted_val,
                "verified": not field_unverified,
                "mark": "",
            }
        )
        page_rows.append(
            {
                "paper_id": pid,
                "field": field_name,
                "gold_page": gold_page,
                "predicted_page": predicted_page,
                "quote": quote,
                "mark": "",
            }
        )

    saved_answers = {ans.question.strip().lower(): ans for ans in db.list_answers()}
    citation_rows: list[dict[str, Any]] = []
    refusal_rows: list[dict[str, Any]] = []

    for qrow in question_rows:
        question = (qrow.get("question") or "").strip()
        answerable_raw = (qrow.get("answerable") or "").strip()
        expected_paper = qrow.get("expected_paper", "")
        ans = saved_answers.get(question.lower())
        ans_found = ans.found if ans is not None else ""
        ans_text = " ".join(s.text for s in ans.sentences) if ans is not None else ""
        cites = (
            "; ".join(cid for s in ans.sentences for cid in s.chunk_ids)
            if ans is not None
            else ""
        )

        if _is_truthy_str(answerable_raw):
            citation_rows.append(
                {
                    "question": question,
                    "answerable": answerable_raw,
                    "expected_paper": expected_paper,
                    "answer_found": ans_found,
                    "answer_text": ans_text,
                    "citations": cites,
                    "mark": "",
                }
            )
        else:
            refusal_rows.append(
                {
                    "question": question,
                    "answerable": answerable_raw,
                    "expected_paper": expected_paper,
                    "answer_found": ans_found,
                    "response_text": ans_text or ("Not found in the selected papers" if ans_found is False else ""),
                    "mark": "",
                }
            )

    # Sample up to 50 random graph edges from saved papers.
    papers = db.list_papers()
    graph = build_knowledge_graph(papers, db)
    all_edges: list[dict[str, Any]] = []
    for u, v, data in graph.edges(data=True):
        u_data = graph.nodes[u]
        v_data = graph.nodes[v]
        all_edges.append(
            {
                "source_type": u_data.get("node_type", ""),
                "source_label": u_data.get("label", u),
                "relation": data.get("relation", ""),
                "target_type": v_data.get("node_type", ""),
                "target_label": v_data.get("label", v),
                "evidence_ids": ";".join(data.get("evidence_ids") or []),
                "unverified": bool(data.get("unverified", False)),
                "mark": "",
            }
        )

    rng = random.Random(seed)
    if len(all_edges) > max_graph_edges:
        sampled_edges = rng.sample(all_edges, max_graph_edges)
    else:
        sampled_edges = all_edges

    sheets_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "field_accuracy": sheets_dir / SHEET_FILENAMES["field_accuracy"],
        "page_accuracy": sheets_dir / SHEET_FILENAMES["page_accuracy"],
        "citation_support": sheets_dir / SHEET_FILENAMES["citation_support"],
        "refusals": sheets_dir / SHEET_FILENAMES["refusals"],
        "graph_edges": sheets_dir / SHEET_FILENAMES["graph_edges"],
    }

    _write_csv_rows(
        outputs["field_accuracy"],
        ["paper_id", "field", "gold_value", "extracted_value", "verified", "mark"],
        field_rows,
    )
    _write_csv_rows(
        outputs["page_accuracy"],
        ["paper_id", "field", "gold_page", "predicted_page", "quote", "mark"],
        page_rows,
    )
    _write_csv_rows(
        outputs["citation_support"],
        ["question", "answerable", "expected_paper", "answer_found", "answer_text", "citations", "mark"],
        citation_rows,
    )
    _write_csv_rows(
        outputs["refusals"],
        ["question", "answerable", "expected_paper", "answer_found", "response_text", "mark"],
        refusal_rows,
    )
    _write_csv_rows(
        outputs["graph_edges"],
        [
            "source_type",
            "source_label",
            "relation",
            "target_type",
            "target_label",
            "evidence_ids",
            "unverified",
            "mark",
        ],
        sampled_edges,
    )
    return outputs


def _parse_mark(raw_mark: Optional[str]) -> Optional[int]:
    cleaned = (raw_mark or "").strip().lower()
    if not cleaned:
        return None
    if cleaned in _PASS_TOKENS:
        return 1
    if cleaned in _FAIL_TOKENS:
        return 0
    raise ValueError(
        f"Invalid mark value '{raw_mark}'. Use 1/0, yes/no, pass/fail, or leave blank."
    )


def score_review_sheet(metric: str, sheet_path: Path) -> SheetScore:
    """Compute score strictly from rows marked by a human reviewer; never invent marks."""
    rows = _read_csv_rows(sheet_path)
    total = len(rows)
    marked = 0
    passed = 0

    for row in rows:
        parsed = _parse_mark(row.get("mark"))
        if parsed is None:
            continue
        marked += 1
        passed += parsed

    accuracy = (passed / marked) if marked > 0 else None
    return SheetScore(
        metric=metric,
        total_rows=total,
        marked_rows=marked,
        passed_rows=passed,
        accuracy=accuracy,
    )


def summarize_timings(timings_path: Path = DEFAULT_TIMINGS_PATH) -> list[TimingSummary]:
    """Summarize per-stage durations from data/timings.csv."""
    rows = _read_csv_rows(timings_path)
    if not rows:
        return []

    by_stage: dict[str, list[float]] = {}
    for row in rows:
        stage = (row.get("stage") or "").strip()
        if not stage:
            continue
        try:
            dur = float(row.get("duration_s", ""))
        except ValueError:
            continue
        by_stage.setdefault(stage, []).append(dur)

    summaries: list[TimingSummary] = []
    for stage, durations in sorted(by_stage.items()):
        total_s = sum(durations)
        summaries.append(
            TimingSummary(
                stage=stage,
                count=len(durations),
                total_s=round(total_s, 4),
                mean_s=round(total_s / len(durations), 4),
                min_s=round(min(durations), 4),
                max_s=round(max(durations), 4),
            )
        )
    return summaries


def generate_report(
    *,
    sheets_dir: Path = DEFAULT_SHEETS_DIR,
    timings_path: Path = DEFAULT_TIMINGS_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> str:
    """Score all review sheets and write eval/report.md with stage timings."""
    scores = [
        score_review_sheet(key, sheets_dir / filename)
        for key, filename in SHEET_FILENAMES.items()
    ]
    timings = summarize_timings(timings_path)

    lines: list[str] = [
        "# Evaluation Report",
        "",
        "Scores below are computed strictly from human-marked review sheets.",
        "Unmarked rows or sheets report `Not yet marked` (no numbers are invented).",
        "",
        "## Accuracy Summary",
        "",
        "| Metric | Marked / Total | Passed | Accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for sc in scores:
        label = SHEET_LABELS[sc.metric]
        acc_str = f"{sc.accuracy * 100:.1f}%" if sc.accuracy is not None else "Not yet marked"
        passed_str = str(sc.passed_rows) if sc.marked_rows > 0 else "—"
        lines.append(
            f"| {label} | {sc.marked_rows} / {sc.total_rows} | {passed_str} | {acc_str} |"
        )

    lines.extend(["", "## Stage Timings", ""])
    if not timings:
        lines.append("No timings recorded yet (`data/timings.csv` not found or empty).")
    else:
        lines.extend(
            [
                "| Stage | Runs | Mean (s) | Min (s) | Max (s) | Total (s) |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for t in timings:
            lines.append(
                f"| {t.stage} | {t.count} | {t.mean_s:.4f} | {t.min_s:.4f} | {t.max_s:.4f} | {t.total_s:.4f} |"
            )

    lines.append("")
    report_text = "\n".join(lines)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    return report_text


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point to prepare review sheets and/or generate eval/report.md."""
    parser = argparse.ArgumentParser(
        description="Prepare human review sheets and compute evaluation report from marked sheets."
    )
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Generate unmarked review sheets in eval/sheets/.",
    )
    parser.add_argument(
        "--score",
        action="store_true",
        help="Score marked review sheets and write eval/report.md.",
    )
    parser.add_argument("--db", type=Path, default=None, help="Path to SQLite database.")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD_PATH, help="Path to gold.csv.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH, help="Path to questions.csv.")
    parser.add_argument("--sheets-dir", type=Path, default=DEFAULT_SHEETS_DIR, help="Directory for review sheets.")
    parser.add_argument("--timings", type=Path, default=DEFAULT_TIMINGS_PATH, help="Path to data/timings.csv.")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH, help="Output path for report.md.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for 50-edge graph sampling.")
    args = parser.parse_args(argv)

    run_prepare = args.prepare or (not args.prepare and not args.score)
    run_score = args.score or (not args.prepare and not args.score)

    if run_prepare:
        settings = load_settings()
        db_path = args.db or settings.db_path
        db = Database(db_path)
        sheets = prepare_review_sheets(
            db,
            gold_path=args.gold,
            questions_path=args.questions,
            sheets_dir=args.sheets_dir,
            seed=args.seed,
        )
        print(f"Prepared {len(sheets)} review sheet(s) in {args.sheets_dir}")

    if run_score:
        generate_report(
            sheets_dir=args.sheets_dir,
            timings_path=args.timings,
            report_path=args.report,
        )
        print(f"Wrote evaluation report to {args.report}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
