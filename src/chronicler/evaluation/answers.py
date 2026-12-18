"""The measurement of the chat on the 30 control questions of D19: quality, price, time.

For each question: the answer, the chunks it cites against the chunks expected, the
verdict, the price, the iterations and the seconds. A question with an answer counts as
found when at least one expected chunk (or a twin of it) is cited; a question without an
answer counts as a correct refusal when the verdict is not ``answered``. The questions
run one after another, so that from the second on the prefix is read from the cache, as
it would be for a reader.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import statistics
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from chronicler.llm.answer import REFUSAL_VERDICTS, cited_chunk_ids
from chronicler.llm.engine import AskRequest, AskResponse
from chronicler.evaluation.retrieval import Question, load_questions

EVAL_DIR = Path(__file__).resolve().parents[3] / "data" / "eval"


class AnswerRecord(BaseModel):
    """One question of the measurement, as written to the JSONL file."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    question_type: str
    effort: str
    question: str
    found_expected: bool | None
    correct_refusal: bool | None
    cited_chunk_ids: list[str]
    expected_chunk_ids: list[list[str]]
    dataset_citations: int
    response: AskResponse


def score(question: Question, response: AskResponse, effort: str) -> AnswerRecord:
    """Compare the answer of one question with what D19 expects of it."""
    cited = cited_chunk_ids(response)
    no_answer = question.question_type == "no_answer"
    return AnswerRecord(
        question_id=question.question_id, question_type=question.question_type, effort=effort,
        question=question.question,
        found_expected=None if no_answer else bool(set(cited) & question.chunk_ids()),
        correct_refusal=response.verdict in REFUSAL_VERDICTS if no_answer else None,
        cited_chunk_ids=cited,
        expected_chunk_ids=[list(answer) for answer in question.expected_chunk_ids],
        dataset_citations=sum(c.kind == "dataset" for c in response.citations),
        response=response)


def summary(records: Sequence[AnswerRecord]) -> dict[str, float]:
    """The totals of one run: quality, refusals, price, time and the cache."""
    answerable = [r for r in records if r.correct_refusal is None]
    refusals = [r for r in records if r.correct_refusal is not None]
    costs = [r.response.cost.total_usd for r in records]
    seconds = [r.response.seconds for r in records]
    reads = sum(r.response.usage.prompt_cache_hit_tokens for r in records)
    prompts = sum(r.response.usage.prompt_tokens() for r in records)
    return {
        "n": len(records),
        "found_expected": _share([r.found_expected for r in answerable]),
        "verdict_answered": _share([r.response.verdict == "answered" for r in answerable]),
        "correct_refusals": sum(bool(r.correct_refusal) for r in refusals),
        "refusal_questions": len(refusals),
        "unverified_citations": sum(len(r.response.unverified_sources) for r in records),
        "median_usd": statistics.median(costs) if costs else 0.0,
        "p90_usd": _p90(costs),
        "total_usd": sum(costs),
        "median_s": statistics.median(seconds) if seconds else 0.0,
        "p90_s": _p90(seconds),
        "mean_iterations": statistics.fmean(r.response.iterations for r in records)
        if records else 0.0,
        "cache_share": reads / prompts if prompts else 0.0,
        "cached_after_first": _share([r.response.usage.prompt_cache_hit_tokens > 0
                                      for r in records[1:]]),
    }


def _share(flags: Sequence[bool | None]) -> float:
    return statistics.fmean(bool(flag) for flag in flags) if flags else 0.0


def _p90(values: Sequence[float]) -> float:
    """The nearest-rank 90th percentile: a value that occurred, not an interpolation."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(math.ceil(0.9 * len(ordered)) - 1, 0)]


def run_questions(ask: Callable[[AskRequest], AskResponse], questions: Sequence[Question],
                  effort: str, path: Path) -> list[AnswerRecord]:
    """Ask every question, score it and append it to ``path`` as soon as it is answered,
    so that a run stopped half-way keeps (and has paid for) what it did."""
    records = []
    for question in questions:
        record = score(question, ask(AskRequest(question=question.question)), effort)
        records.append(record)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(record.model_dump_json() + "\n")
        print(f"{record.question_id}  ${record.response.cost.total_usd:.4f}  "
              f"{record.response.seconds:5.1f} s  {record.response.verdict}  "
              f"found={record.found_expected}  refusal={record.correct_refusal}", flush=True)
    return records


def report(records: Sequence[AnswerRecord], effort: str) -> str:
    """The totals of one run as Markdown lines."""
    totals = summary(records)
    return "\n".join([
        f"{effort}: {totals['n']} questions",
        f"- expected chunk cited: {totals['found_expected']:.2f}; verdict 'answered': "
        f"{totals['verdict_answered']:.2f}",
        f"- correct refusals: {totals['correct_refusals']} of {totals['refusal_questions']}",
        f"- citations of sources never shown: {totals['unverified_citations']}",
        f"- price per question: median ${totals['median_usd']:.4f}, p90 "
        f"${totals['p90_usd']:.4f}; run ${totals['total_usd']:.2f}",
        f"- time: median {totals['median_s']:.1f} s, p90 {totals['p90_s']:.1f} s; "
        f"iterations {totals['mean_iterations']:.1f}",
        f"- prompt tokens read from cache: {totals['cache_share']:.2f}; questions after the "
        f"first with a cache read: {totals['cached_after_first']:.2f}",
    ])


def answers_path(model: str, effort: str, day: dt.date | None = None) -> Path:
    """``data/eval/chronicler_answers_<date>_<model>_<effort>.jsonl``: a file per run."""
    day_text = (day or dt.date.today()).isoformat()
    return fresh_path(EVAL_DIR / f"chronicler_answers_{day_text}_{model}_{effort}.jsonl")


def fresh_path(path: Path) -> Path:
    """``path``, or ``path`` with ``_2``, ``_3``... when a run of the same day, model and
    effort is already there: a run appends as it goes, and must not append to another's."""
    candidate, number = path, 1
    while candidate.exists():
        number += 1
        candidate = path.with_name(f"{path.stem}_{number}{path.suffix}")
    return candidate


def select(questions: Sequence[Question], ids: Sequence[str]) -> list[Question]:
    """The questions named, in the order named; all of them when none is."""
    if not ids:
        return list(questions)
    by_id = {question.question_id: question for question in questions}
    missing = [question_id for question_id in ids if question_id not in by_id]
    if missing:
        raise ValueError(f"no control question {', '.join(missing)}")
    return [by_id[question_id] for question_id in ids]


def run(effort: str | None = None, ids: Sequence[str] = (), model: str | None = None) -> str:
    """Measure the real service on the questions named (all by default), at the effort
    and model of config.yaml unless others are given."""
    from chronicler.llm.client import build_chronicler  # the API client only for a real run

    chronicler = build_chronicler(effort, model)
    label = chronicler.settings.effort if chronicler.settings.thinking else "off"
    path = answers_path(chronicler.settings.model, label)
    records = run_questions(chronicler.ask, select(load_questions(), ids), label, path)
    return report(records, f"{chronicler.settings.model} {label}") + f"\n- answers: {path}"


def load_records(path: Path) -> list[AnswerRecord]:
    """The records of a JSONL file written by a run."""
    return [AnswerRecord.model_validate(json.loads(line))
            for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
