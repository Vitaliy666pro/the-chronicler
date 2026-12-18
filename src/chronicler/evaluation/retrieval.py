"""Measure the search on the control questions of D19, before a model reads its hits.

Each answerable question names 1-3 answers found by hand: chunks that answer it. An
answer may list alternative chunks (``a|b``) when the same passage is in the corpus
twice, as the two scans of Garcilaso's second volume are; finding either counts. The
metrics:

- ``recall@k``: the share of a question's answers found in its first ``k`` hits,
  averaged over the questions;
- ``hit@k``: the share of questions with at least one answer in the first ``k``
  (one good chunk is enough for the chat to cite);
- ``MRR``: the mean of 1 / rank of the first answer, 0 when none is in the top 10.

Questions without an answer in the corpus are scored apart: what matters there is
the score of the best hit, the candidate threshold for "not in the sources" (D20).
"""

from __future__ import annotations

import csv
import statistics
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from chronicler.retrieval.build import load_chunks, text_language
from chronicler.retrieval.embed import PROJECT_ROOT
from chronicler.retrieval.search import Index, SearchFilters, SearchHit, SearchMode, search
from chronicler.retrieval.store import INDEX_DIR

QUESTIONS_FILE = PROJECT_ROOT / "data" / "eval" / "chronicler_questions.csv"
DEPTH = 10
QuestionType = Literal["fact", "date", "place", "person", "andean", "no_answer"]


class Question(BaseModel):
    """One control question and the chunks that answer it."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    question: str
    question_type: QuestionType
    topic: str
    answer_language: Literal["en", "es", "mixed", "none"]
    expected_chunk_ids: tuple[tuple[str, ...], ...] = Field(max_length=3)
    note: str = ""

    @field_validator("expected_chunk_ids", mode="before")
    @classmethod
    def split_ids(cls, value: object) -> object:
        """The CSV keeps the answers in one cell: ``;`` between answers, ``|`` between twins."""
        if isinstance(value, str):
            return tuple(tuple(alternative.strip() for alternative in answer.split("|"))
                         for answer in value.split(";") if answer.strip())
        return value

    def chunk_ids(self) -> set[str]:
        """Every chunk that counts as an answer, twins included."""
        return {chunk_id for answer in self.expected_chunk_ids for chunk_id in answer}

    @model_validator(mode="after")
    def answer_matches_type(self) -> Question:
        """A question without an answer names no chunk, and every other names one."""
        if (self.question_type == "no_answer") != (not self.expected_chunk_ids):
            raise ValueError(f"{self.question_id}: only no_answer questions have no chunks")
        if (self.question_type == "no_answer") != (self.answer_language == "none"):
            raise ValueError(f"{self.question_id}: answer_language 'none' means no_answer")
        return self


class QuestionResult(BaseModel):
    """How the search did on one question."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    question_type: str
    answer_language: str
    first_rank: int | None
    recall_at_5: float
    recall_at_10: float
    top_score: float | None
    unreadable_in_top: int
    retrieved: tuple[str, ...]


def load_questions(path: Path = QUESTIONS_FILE) -> list[Question]:
    """The control questions, validated."""
    with path.open(encoding="utf-8", newline="") as handle:
        return [Question.model_validate(row) for row in csv.DictReader(handle)]


def score_question(question: Question, hits: Sequence[SearchHit]) -> QuestionResult:
    """Compare the hits of one question with the chunks expected for it."""
    retrieved = tuple(hit.chunk_id for hit in hits)
    expected = question.chunk_ids()
    ranks = [rank for rank, chunk_id in enumerate(retrieved, start=1) if chunk_id in expected]
    answers = question.expected_chunk_ids
    return QuestionResult(
        question_id=question.question_id, question_type=question.question_type,
        answer_language=question.answer_language, first_rank=ranks[0] if ranks else None,
        recall_at_5=_recall(answers, retrieved[:5]), recall_at_10=_recall(answers, retrieved[:10]),
        top_score=hits[0].score if hits else None,
        unreadable_in_top=sum(hit.text_language == "unreadable" for hit in hits),
        retrieved=retrieved,
    )


def evaluate(questions: Sequence[Question],
             find: Callable[[str], Sequence[SearchHit]]) -> list[QuestionResult]:
    """Run every question through ``find`` and score it."""
    return [score_question(question, find(question.question)) for question in questions]


def metrics(results: Sequence[QuestionResult]) -> dict[str, float]:
    """recall@5, recall@10, hit@5, hit@10 and MRR over the answerable questions given."""
    answerable = [result for result in results if result.question_type != "no_answer"]
    if not answerable:
        return {}
    ranks = [result.first_rank for result in answerable]
    return {
        "n": len(answerable),
        "recall@5": statistics.fmean(result.recall_at_5 for result in answerable),
        "recall@10": statistics.fmean(result.recall_at_10 for result in answerable),
        "hit@5": statistics.fmean(rank is not None and rank <= 5 for rank in ranks),
        "hit@10": statistics.fmean(rank is not None for rank in ranks),
        "MRR": statistics.fmean(1 / rank if rank else 0.0 for rank in ranks),
    }


def report(results: Sequence[QuestionResult], label: str) -> str:
    """The measurement as Markdown: all questions, the slices, and the no-answer scores."""
    slices = {"all": list(results)}
    for key in ("answer_language", "question_type"):
        for value in sorted({getattr(result, key) for result in results} - {"none", "no_answer"}):
            slices[f"{key}={value}"] = [r for r in results if getattr(r, key) == value]
    lines = [f"### {label}", "", "| slice | n | recall@5 | recall@10 | hit@5 | hit@10 | MRR |",
             "|---|---|---|---|---|---|---|"]
    for name, group in slices.items():
        values = metrics(group)
        if values:
            lines.append(f"| {name} | {values['n']} | " + " | ".join(
                f"{values[metric]:.2f}" for metric in ("recall@5", "recall@10", "hit@5",
                                                       "hit@10", "MRR")) + " |")
    return "\n".join(lines + ["", *_score_lines(results)])


def run(mode: SearchMode = "vector", include_unreadable: bool = False,
        index_dir: Path = INDEX_DIR) -> str:
    """``chronicler eval retrieval``: the questions through the built index, a report, and a CSV of hits."""
    questions = load_questions()
    index = Index.open(index_dir)
    filters = SearchFilters(include_unreadable=include_unreadable)
    results = evaluate(questions, lambda text: search(text, DEPTH, filters, index=index,
                                                      mode=mode))
    label = f"mode={mode}, unreadable chunks {'in' if include_unreadable else 'out'}"
    _write_results(results, index_dir / f"eval_{mode}{'_all' if include_unreadable else ''}.csv")
    languages = {chunk.chunk_id: text_language(chunk.text) for chunk in load_chunks()}
    return "\n".join([report(results, label), *language_lines(questions, results, languages)])


def _recall(answers: Sequence[Sequence[str]], retrieved: Sequence[str]) -> float:
    """The share of the answers with at least one of their chunks among ``retrieved``."""
    found = sum(any(chunk_id in retrieved for chunk_id in answer) for answer in answers)
    return found / len(answers) if answers else 0.0


def language_lines(questions: Sequence[Question], results: Sequence[QuestionResult],
                   languages: Mapping[str, str]) -> list[str]:
    """How many expected chunks of each text language made the top 10 of their question.

    This is the cross-language check of D19: the questions are English, and a Spanish
    chunk found for one of them was found across the language barrier.
    """
    counts: dict[str, list[int]] = {}
    for question, result in zip(questions, results, strict=True):
        for chunk_id in question.chunk_ids():
            tally = counts.setdefault(languages.get(chunk_id, "?"), [0, 0])
            tally[0] += chunk_id in result.retrieved
            tally[1] += 1
    return [f"- expected chunks in {language} found in the top-{DEPTH}: {found} of {total}"
            for language, (found, total) in sorted(counts.items())]


def _score_lines(results: Sequence[QuestionResult]) -> list[str]:
    """Best-hit scores of the questions with and without an answer, side by side."""
    def scores(no_answer: bool) -> list[float]:
        return sorted(result.top_score for result in results if result.top_score is not None
                      and (result.question_type == "no_answer") == no_answer)

    lines = []
    for name, values in (("answerable", scores(False)), ("no answer", scores(True))):
        if values:
            lines.append(f"- best-hit score, {name}: min {values[0]:.3f}, median "
                         f"{statistics.median(values):.3f}, max {values[-1]:.3f}")
    unreadable = sum(result.unreadable_in_top for result in results)
    lines.append(f"- unreadable chunks among the top-{DEPTH} hits: {unreadable}")
    return lines


def _write_results(results: Sequence[QuestionResult], path: Path) -> None:
    """Every question with its rank and its hits, to look at the misses by hand."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(QuestionResult.model_fields))
        writer.writeheader()
        for result in results:
            writer.writerow({**result.model_dump(), "retrieved": ";".join(result.retrieved)})
