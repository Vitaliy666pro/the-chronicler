"""The three tools of The Chronicler and the ledger of what they handed the model.

Every passage and every dataset row goes to the model with an id - the ``chunk_id`` of
D19, or ``dataset:<query>:<row>`` - and the model cites by writing the id in brackets.
DeepSeek has no citations of its own (its Anthropic-compatible endpoint drops
``search_result`` blocks), so the check is ours: the ledger keeps every id the model was
shown during one question, and the answer accepts a citation only of an id in it.
"""

from __future__ import annotations

import json
import threading
from html import escape
from collections.abc import Callable
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from chronicler.tools.dataset import QueryResult, describe, run_query
from chronicler.llm.prompt import voice
from chronicler.config import Chat
from chronicler.corpus.manifest import SOURCES
from chronicler.retrieval.search import SearchFilters, SearchHit

CORPUS_IDS = tuple(source.corpus_id for source in SOURCES if source.include_in_chunks)
MAX_K = 12
DATASET_SOURCE = "dataset"


class SearchInput(BaseModel):
    """Arguments of ``search_sources``; ``strict`` keeps them in the schema, this checks k."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    k: int | None = Field(default=None, ge=1, le=MAX_K)
    corpus_id: Literal[CORPUS_IDS] | None = None  # type: ignore[valid-type]
    language: Literal["en", "es"] | None = None


class DatasetInput(BaseModel):
    """Arguments of ``query_dataset``."""

    model_config = ConfigDict(extra="forbid")

    sql: str = Field(min_length=1)


class View(BaseModel):
    """What the reader has on screen; the board fills it from D21 on."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["scene", "quarter", "region", "event"]
    id: str = Field(min_length=1, max_length=120)
    label: str | None = Field(default=None, max_length=200)


class ShownSource(BaseModel):
    """One citable thing the model was shown: a chunk of a source or a row of a query."""

    model_config = ConfigDict(extra="forbid")

    source: str
    kind: Literal["chunk", "dataset"]
    title: str
    corpus_id: str | None = None
    section: str | None = None
    voice: str | None = None
    score: float | None = None
    far: bool = False
    sql: str | None = None
    text: str


class Retriever(Protocol):
    """The search of D19 as the chat uses it: hits and the Voyage tokens they cost."""

    embedding_model: str

    def search(self, query: str, k: int, filters: SearchFilters) -> tuple[list[SearchHit], int]:
        """Hits for one query, best first, and the tokens of its embedding."""
        ...


def tool_definitions(marts_path: Path, settings: Chat) -> list[dict]:
    """The tool list, the first part of the cached prefix: built the same on every call.

    ``strict`` makes the server hold the arguments to the schema; it wants every
    property required and no others, so the optional ones take ``null``.
    """
    nullable = [{"type": "null"}]
    search = _function("search_sources", (
        "Search the primary sources of the board (public-domain editions) for passages "
        "that answer a question. Returns up to k passages, best first, each with its id, "
        "source, chapter and similarity score; a passage marked far=\"true\" is below "
        f"{settings.far_threshold} and close to nothing. Query in English or Spanish; name "
        "people and places as the sources spell them. corpus_id limits the search to one "
        "source, language to passages in that language; null searches everything."), {
        "query": {"type": "string", "description": "What the passage should say."},
        "k": {"anyOf": [{"type": "integer"}, *nullable],
              "description": f"How many passages, 1-{MAX_K}; null for {settings.search_k}."},
        "corpus_id": {"anyOf": [{"type": "string", "enum": list(CORPUS_IDS)}, *nullable]},
        "language": {"anyOf": [{"type": "string", "enum": ["en", "es"]}, *nullable]},
    })
    dataset = _function("query_dataset", (
        "Run one read-only DuckDB SELECT (or WITH ... SELECT) on the dataset of the board "
        f"and get at most {settings.sql_max_rows} rows, each with an id to cite; a query is "
        f"stopped after {settings.sql_timeout_s:g} s. Every number of an answer comes from "
        "here. Most tables carry low/central/high columns (a range, central is the "
        "estimate) and source/page columns naming where the figure comes from. "
        "population_timeline and v_population_empire_quarter are the population model of "
        "the board (p05, p50, p95 of 10,000 draws per quarter, e.g. '1532Q4'). Tables and "
        "columns:\n" + describe(marts_path)),
        {"sql": {"type": "string", "description": "One SELECT statement."}})
    view = _function("current_view", (
        "What the reader has on the screen of the board now: a scene of the episode, a "
        "quarter of the atlas, a region or an event. Says so when the board did not tell."),
        {})
    return [search, dataset, view]


def _function(name: str, description: str, properties: dict) -> dict:
    """One tool in the OpenAI format DeepSeek reads, strict."""
    return {"type": "function", "function": {
        "name": name, "description": description, "strict": True,
        "parameters": {"type": "object", "properties": properties,
                       "required": list(properties), "additionalProperties": False}}}


class Toolbox:
    """The tools of one question and the ledger of the sources they showed.

    One toolbox per question: the ledger and the token counts are the question's own,
    and the parallel calls of one turn share it under a lock.
    """

    def __init__(self, retriever: Retriever, marts_path: Path, settings: Chat,
                 view: View | None = None) -> None:
        self.retriever = retriever
        self.marts_path = marts_path
        self.settings = settings
        self.view = view
        self.shown: dict[str, ShownSource] = {}
        self.embedding_tokens = 0
        self.queries = 0
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def run(self, name: str, arguments: dict) -> str:
        """What one call answers the model; raises on a failed call."""
        handlers: dict[str, Callable[[dict], str]] = {
            "search_sources": self._search, "query_dataset": self._query,
            "current_view": self._current_view}
        if name not in handlers:
            raise ValueError(f"no tool named {name}")
        with self._lock:
            self.calls.append(name)
        return handlers[name](arguments)

    def _search(self, arguments: dict) -> str:
        """Hits as passages with their ids; an empty search says so."""
        request = _parse(SearchInput, arguments)
        filters = SearchFilters(corpus_ids=(request.corpus_id,) if request.corpus_id else (),
                                language=request.language)
        hits, tokens = self.retriever.search(request.query, request.k or self.settings.search_k,
                                             filters)
        records = [self._chunk_record(hit) for hit in hits]
        with self._lock:
            self.embedding_tokens += tokens
            self.shown.update((record.source, record) for record in records)
        if not records:
            return "No passage found."
        return "\n\n".join(_passage(record) for record in records)

    def _chunk_record(self, hit: SearchHit) -> ShownSource:
        title = f"{hit.author}, {hit.source_title} ({hit.year} edition)"
        return ShownSource(source=hit.chunk_id, kind="chunk", title=title,
                           corpus_id=hit.corpus_id, section=hit.section,
                           voice=voice(hit.corpus_id), score=round(hit.score, 4),
                           far=hit.score < self.settings.far_threshold, text=hit.text)

    def _query(self, arguments: dict) -> str:
        """Rows with their ids, ``dataset:<query>:<row>``, so that a citation names a row."""
        request = _parse(DatasetInput, arguments)
        result = run_query(request.sql, self.marts_path, self.settings.sql_max_rows,
                           self.settings.sql_timeout_s)
        if not result.rows:
            return f"The query returned no rows.\nSQL: {result.sql}"
        with self._lock:
            self.queries += 1
            prefix = f"{DATASET_SOURCE}:{self.queries}"
            rows = {f"{prefix}:{number}": text
                    for number, text in enumerate(result.row_texts(), start=1)}
            self.shown.update((row_id, ShownSource(
                source=row_id, kind="dataset", title=_dataset_title(result), sql=result.sql,
                text=text)) for row_id, text in rows.items())
        more = (f"\nOnly the first {len(rows)} rows are shown; narrow the query."
                if result.truncated else "")
        return "\n".join(f"[{row_id}] {text}" for row_id, text in rows.items()) + more

    def _current_view(self, arguments: dict) -> str:
        """The view the request carried, or that there is none."""
        if self.view is None:
            return "The board did not say what is on the screen."
        return json.dumps(self.view.model_dump(exclude_none=True), sort_keys=True,
                          ensure_ascii=False)


def _parse(model: type[BaseModel], arguments: dict) -> BaseModel:
    """Validated arguments; a mistake goes back to the model as the error of its call."""
    try:
        return model.model_validate(arguments)
    except ValidationError as error:
        raise ValueError(f"invalid arguments: {error.errors(include_url=False)}") from error


def _dataset_title(result: QueryResult) -> str:
    more = f", first {len(result.rows)} rows" if result.truncated else ""
    return f"Dataset of the board (DuckDB marts){more} - SQL: {result.sql}"


def _passage(record: ShownSource) -> str:
    """One passage as the model reads it: its id and where it comes from, then the text."""
    far = ' far="true"' if record.far else ""
    return (f'<passage id="{record.source}" source="{escape(record.title)}" '
            f'section="{escape(record.section or "")}" score="{record.score:.2f}"{far}>\n'
            f"{record.text}\n</passage>")
