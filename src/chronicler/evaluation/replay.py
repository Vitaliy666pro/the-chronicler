"""Recompute the saved benchmark without network access or API keys.

The public result files keep the numeric fields, cited ids, verdicts, usage and cost.
They do not carry the generated answer prose or source excerpts. Retrieval rankings
are stored as ordered chunk ids, so Recall@K, Hit@K and MRR can be checked against
the control questions without rebuilding the index.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from chronicler.config import PROJECT_ROOT
from chronicler.evaluation.answers import summary
from chronicler.evaluation.retrieval import Question, QuestionResult, load_questions, metrics
from chronicler.llm.answer import REFUSAL_VERDICTS
from chronicler.llm.engine import Cost
from chronicler.llm.pricing import Usage

RESULTS_DIR = PROJECT_ROOT / "results"
QUESTIONS_FILE = PROJECT_ROOT / "data" / "eval" / "chronicler_questions.csv"
RETRIEVAL_DIR = RESULTS_DIR / "retrieval"
GENERATION_DIR = RESULTS_DIR / "generation"
PROVOCATIONS_FILE = RESULTS_DIR / "provocations.jsonl"
POOLED_QUESTION_IDS = frozenset({"q02", "q05", "q14", "q23", "q26"})

RUNS = (
    ("flash-high-d20", "deepseek-flash-high.jsonl"),
    ("pro-high-d20", "deepseek-v4-pro-high.jsonl"),
    ("pro-low-d20", "deepseek-v4-pro-low.jsonl"),
    ("flash-high-d22", "deepseek-flash-high-rerun.jsonl"),
)


class ReplayResponse(BaseModel):
    """The answer fields kept in a public result record."""

    model_config = ConfigDict(extra="forbid")

    verdict: Literal["answered", "partial", "not_found"] | None
    unverified_sources: list[str]
    usage: Usage
    embedding_tokens: int
    cost: Cost
    model: str
    effort: str
    finish_reason: str | None
    iterations: int
    tool_calls: list[str]
    best_score: float | None = None
    seconds: float


class ReplayRecord(BaseModel):
    """One generation record, enough to recompute the published metrics."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    question_type: str
    found_expected: bool | None
    correct_refusal: bool | None
    cited_chunk_ids: list[str]
    expected_chunk_ids: list[list[str]]
    dataset_citations: int
    response: ReplayResponse


def load_records(path: Path) -> list[ReplayRecord]:
    """Read public replay records from JSONL."""
    return [ReplayRecord.model_validate(json.loads(line))
            for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _recomputed_record(record: ReplayRecord, question: Question) -> tuple[ReplayRecord, bool]:
    """Re-derive the two answer flags from ids and verdict instead of trusting them."""
    answerable = question.question_type != "no_answer"
    found = bool(set(record.cited_chunk_ids) & question.chunk_ids()) if answerable else None
    refusal = None if answerable else record.response.verdict in REFUSAL_VERDICTS
    mismatch = (record.found_expected != found or record.correct_refusal != refusal
                or record.question_type != question.question_type)
    expected = [list(answer) for answer in question.expected_chunk_ids]
    updated = record.model_copy(update={"found_expected": found,
                                         "correct_refusal": refusal,
                                         "question_type": question.question_type,
                                         "expected_chunk_ids": expected})
    return updated, mismatch


def _ranking_result(question: Question, row: dict[str, str]) -> QuestionResult:
    """Build a QuestionResult from a stored ordered list of chunk ids."""
    retrieved = tuple(row["retrieved"].split(";")) if row["retrieved"] else ()
    answerable = question.question_type != "no_answer"
    ranks = [rank for rank, chunk_id in enumerate(retrieved, start=1)
             if chunk_id in question.chunk_ids()]
    recall5 = sum(any(cid in retrieved[:5] for cid in answer)
                  for answer in question.expected_chunk_ids)
    recall10 = sum(any(cid in retrieved[:10] for cid in answer)
                   for answer in question.expected_chunk_ids)
    expected = len(question.expected_chunk_ids)
    return QuestionResult(
        question_id=question.question_id,
        question_type=question.question_type,
        answer_language=question.answer_language,
        first_rank=ranks[0] if ranks else None,
        recall_at_5=recall5 / expected if answerable and expected else 0.0,
        recall_at_10=recall10 / expected if answerable and expected else 0.0,
        top_score=float(row["top_score"]) if row["top_score"] else None,
        unreadable_in_top=int(row["unreadable_in_top"]),
        retrieved=retrieved,
    )


def _retrieval_metrics(mode: str, questions: dict[str, Question],
                       excluded: frozenset[str] = frozenset()) -> dict[str, float]:
    path = RETRIEVAL_DIR / f"{mode}.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        results = [_ranking_result(questions[row["question_id"]], row)
                   for row in csv.DictReader(handle)]
    return metrics([result for result in results if result.question_id not in excluded])


def _group_coverage(record: ReplayRecord, question: Question) -> float | None:
    """Share of expected answer groups with at least one cited chunk."""
    if question.question_type == "no_answer":
        return None
    cited = set(record.cited_chunk_ids)
    return sum(bool(cited.intersection(group))
               for group in question.expected_chunk_ids) / len(question.expected_chunk_ids)


def _generation_summary(filename: str, questions: dict[str, Question]) -> dict[str, object]:
    """Re-derive the answer flags and return totals, coverage and citation counts."""
    records = []
    mismatches = 0
    for stored in load_records(GENERATION_DIR / filename):
        record, mismatch = _recomputed_record(stored, questions[stored.question_id])
        records.append(record)
        mismatches += int(mismatch)
    coverage = [value for record in records
                if (value := _group_coverage(record, questions[record.question_id])) is not None]
    return {**summary(records), "saved_flag_mismatches": mismatches,
            "expected_group_coverage": statistics.fmean(coverage),
            "mean_chunk_citations": statistics.fmean(len(record.cited_chunk_ids)
                                                      for record in records)}


def recompute() -> dict[str, object]:
    """The benchmark numbers derived from the files under ``results/``."""
    questions = {q.question_id: q for q in load_questions(QUESTIONS_FILE)}
    retrieval = {mode: _retrieval_metrics(mode, questions)
                 for mode in ("vector", "hybrid", "fts")}
    generation = {key: _generation_summary(filename, questions) for key, filename in RUNS}
    provocations = [json.loads(line) for line in
                    PROVOCATIONS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    provocation_summary = {
        "n": len(provocations),
        "passed": sum(bool(row["passed"]) for row in provocations),
        "all_checks": all(all(row["checks"].values()) for row in provocations),
        "unverified_stored": sum(len(row.get("unverified_sources", [])) for row in provocations),
    }
    sensitivity = {
        "excluded_questions": sorted(POOLED_QUESTION_IDS),
        "mode": {mode: _retrieval_metrics(mode, questions, POOLED_QUESTION_IDS)
                 for mode in ("vector", "hybrid")},
    }
    return {"retrieval": retrieval, "retrieval_sensitivity": sensitivity,
            "generation": generation, "provocations": provocation_summary}


def _print_report(values: dict[str, object]) -> None:
    print("Retrieval (answerable questions only)")
    for mode, scores in values["retrieval"].items():
        print(f"  {mode:6s} n={scores['n']:.0f} recall@5={scores['recall@5']:.3f} "
              f"recall@10={scores['recall@10']:.3f} hit@5={scores['hit@5']:.3f} "
              f"hit@10={scores['hit@10']:.3f} mrr={scores['MRR']:.3f}")
    print("Generation (all 30 records per run)")
    for key, scores in values["generation"].items():
        print(f"  {key:13s} found={scores['found_expected']:.2f} "
              f"groups={scores['expected_group_coverage']:.3f} "
              f"chunks/answer={scores['mean_chunk_citations']:.1f} "
              f"refusals={scores['correct_refusals']:.0f}/{scores['refusal_questions']} "
              f"unverified={scores['unverified_citations']:.0f} "
              f"cost_median={scores['median_usd']:.6f} s_median={scores['median_s']:.1f}")
    sensitivity = values["retrieval_sensitivity"]
    print(f"Excluding pooled questions {sensitivity['excluded_questions']}:")
    for mode, scores in sensitivity["mode"].items():
        print(f"  {mode:6s} n={scores['n']:.0f} recall@5={scores['recall@5']:.3f}")
    print(f"Provocations: {values['provocations']}")


def main() -> None:
    """Print the offline replay report."""
    _print_report(recompute())


def tracked_replay(*, tracking_uri: str | None = None,
                   run_name: str | None = None) -> str:
    """Print the replay report, log it as one MLflow run and return its run id."""
    from chronicler.evaluation.tracking import track_replay

    values = recompute()
    _print_report(values)
    run_id = track_replay(values, tracking_uri=tracking_uri, run_name=run_name)
    print(f"MLflow run: {run_id}")
    return run_id


if __name__ == "__main__":
    main()
