"""From the last response of the loop to what the reader gets: text, citations, verdict.

The model cites by writing ids in square brackets after a sentence: ``[chunk_id]`` for
a passage, ``[dataset:1:3]`` for a row. Here every bracket of ids is checked against
the ledger of the question: an id that was shown becomes a numbered citation ``[1]``,
an id that never was is taken out of the text and reported, so a reader never sees a
reference to something the model was not given. The verdict line the prompt asks for
is taken off the end of the text.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

from chronicler.tools.sources import ShownSource

Verdict = Literal["answered", "partial", "not_found"]
REFUSAL_VERDICTS = ("partial", "not_found")
# The verdict word, and whatever explanation the model adds after it on the same line.
VERDICT_LINE = re.compile(r"\n*\s*\**VERDICT:\s*\**(answered|partial|not_found)\b[^\n]*\s*$",
                          re.IGNORECASE)
BRACKET = re.compile(r"\[([^\[\]\n]{1,400})\]")
ID = re.compile(r"(?:[a-z0-9_]+_\d{5}|dataset:\d+:\d+)"
                r"(?![0-9\-\u2010-\u2015\u2212])")
# A malformed id or a range must not survive as prose.
ID_HINT = re.compile(
    r"(?:[a-z0-9_]+_\d+|dataset:\d+(?::\d+)?"
    r"(?:\s*[\u2010-\u2015\u2212-]\s*\d+)?)", re.IGNORECASE)
SEPARATOR = re.compile(r"[;,\s]+")
EXCERPT_CHARS = 300


class Citation(BaseModel):
    """One cited passage or dataset row, numbered in order of first use."""

    model_config = ConfigDict(extra="forbid")

    number: int
    source: str
    kind: Literal["chunk", "dataset"]
    title: str
    excerpt: str
    corpus_id: str | None = None
    section: str | None = None
    voice: str | None = None
    sql: str | None = None


class Answer(BaseModel):
    """The text of an answer with its citations, before the price is added to it."""

    model_config = ConfigDict(extra="forbid")

    text: str
    citations: list[Citation]
    verdict: Verdict | None
    unverified_sources: list[str]


def _replace_tokens(tokens: list[str], shown: dict[str, ShownSource],
                    citations: dict[str, Citation], unverified: list[str]) -> str:
    """Number the shown ids in a citation bracket and collect the rest."""
    numbers = []
    for token in tokens:
        if token in shown:
            numbers.append(_number(shown[token], citations))
        else:
            unverified.append(token)
    return "".join(f"[{number}]" for number in dict.fromkeys(numbers))


def assemble(text: str, shown: dict[str, ShownSource]) -> Answer:
    """The answer of the text of the last response, checked against what was shown."""
    body, verdict = _take_verdict(text or "")
    citations: dict[str, Citation] = {}
    unverified: list[str] = []

    def replace(match: re.Match) -> str:
        inner = match.group(1).strip()
        valid_ids = ID.findall(inner)
        if valid_ids:
            rest = ID.sub(" ", inner)
            unverified.extend(ID_HINT.findall(rest))
            return _replace_tokens(valid_ids, shown, citations, unverified)
        tokens = [token for token in SEPARATOR.split(inner) if token]
        small_numbers = (bool(tokens) and all(token.isdigit() and len(token) <= 3
                                              for token in tokens))
        citation_like = small_numbers or bool(ID_HINT.search(inner))
        if not citation_like:
            return match.group(0)  # a bracket of the prose, "[sic]" or a year
        unverified.append(inner)
        return ""

    cited = BRACKET.sub(replace, body)
    cited = re.sub(r"[ \t]+([.,;:])", r"\1", cited)  # a dropped id leaves no gap before a dot
    return Answer(text=cited.strip(), citations=list(citations.values()), verdict=verdict,
                  unverified_sources=sorted(set(unverified)))


def _number(record: ShownSource, citations: dict[str, Citation]) -> int:
    """The number of a citation; the same source cited twice keeps its first number."""
    if record.source not in citations:
        excerpt = record.text if len(record.text) <= EXCERPT_CHARS else (
            record.text[:EXCERPT_CHARS].rsplit(" ", 1)[0] + "...")
        citations[record.source] = Citation(
            number=len(citations) + 1, source=record.source, kind=record.kind,
            title=record.title, excerpt=excerpt, corpus_id=record.corpus_id,
            section=record.section, voice=record.voice, sql=record.sql)
    return citations[record.source].number


def _take_verdict(text: str) -> tuple[str, Verdict | None]:
    """The text without its verdict line, and the verdict; None when it was left out."""
    match = VERDICT_LINE.search(text)
    if match is None:
        return text, None
    return text[:match.start()], match.group(1).lower()  # type: ignore[return-value]


def cited_chunk_ids(answer: Answer) -> list[str]:
    """Every chunk the answer cites, in order of first use."""
    return [citation.source for citation in answer.citations if citation.kind == "chunk"]
