"""Search of the chat index: the chunks closest to a question, with what a citation needs.

Three modes, so that the measurement of D19 can decide between them: ``vector``
(cosine similarity of Voyage embeddings), ``fts`` (LanceDB full-text search, BM25) and
``hybrid`` (the two rankings fused by reciprocal rank). A score means something
different in each mode: cosine similarity, BM25, or the fused reciprocal rank.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from chronicler.retrieval.build import UNREADABLE, WORD
from chronicler.retrieval.embed import Embedder, VoyageEmbedder
from chronicler.retrieval.store import INDEX_DIR, IndexInfo, open_table, read_info
from chronicler.types import Slug

SearchMode = Literal["vector", "fts", "hybrid"]
SEARCH_MODES: tuple[str, ...] = ("vector", "fts", "hybrid")
DEFAULT_K = 8
# Reciprocal rank fusion: 60 is the constant of Cormack et al. (2009); each ranking
# contributes its first 50 hits, deep enough that a chunk one list misses can still win.
RRF_K = 60
FUSION_DEPTH = 50
HIT_FIELDS = ("chunk_id", "corpus_id", "source_title", "author", "year", "language",
              "text_language", "section", "chunk_index", "text")


class SearchFilters(BaseModel):
    """Which chunks a search may return.

    ``language`` is the language of the chunk text, not of its source: a Spanish
    quotation inside Prescott is Spanish. Unreadable chunks (the OCR of the Guaman Poma
    manuscript) are left out unless asked for: a citation of them would be noise.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    corpus_ids: tuple[Slug, ...] = ()
    language: Literal["en", "es"] | None = None
    include_unreadable: bool = False

    def where(self) -> str | None:
        """The SQL filter LanceDB applies before ranking; the ids are slugs, safe to quote."""
        clauses = []
        if self.corpus_ids:
            clauses.append("corpus_id IN (" + ", ".join(f"'{c}'" for c in self.corpus_ids) + ")")
        if self.language:
            clauses.append(f"text_language = '{self.language}'")
        elif not self.include_unreadable:
            clauses.append(f"text_language != '{UNREADABLE}'")
        return " AND ".join(clauses) or None


class SearchHit(BaseModel):
    """One chunk found for a question, ranked from 1."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    corpus_id: str
    source_title: str
    author: str
    year: int
    language: str
    text_language: str
    section: str
    chunk_index: int
    text: str
    score: float
    rank: int


class Index:
    """An open index and the embedder of its questions.

    They are kept together so that a question is always embedded by the model and
    dimension the chunks were. The embedder is created on the first vector search, so
    a full-text search needs no key.
    """

    def __init__(self, table, info: IndexInfo, embedder: Embedder | None = None) -> None:
        if embedder is not None and (embedder.model, embedder.dimension) != (info.model,
                                                                              info.dimension):
            raise ValueError(f"the index was built with {info.model}/{info.dimension}, "
                             f"the questions would be embedded by "
                             f"{embedder.model}/{embedder.dimension}")
        self.table = table
        self.info = info
        self._embedder = embedder

    @classmethod
    def open(cls, index_dir: Path = INDEX_DIR, embedder: Embedder | None = None) -> Index:
        """The index under ``index_dir`` with its passport."""
        return cls(open_table(index_dir), read_info(index_dir), embedder)

    @property
    def embedder(self) -> Embedder:
        """The embedder of the questions, created on first use."""
        if self._embedder is None:
            self._embedder = VoyageEmbedder(self.info.model, self.info.dimension)
        return self._embedder


@lru_cache(maxsize=1)
def default_index() -> Index:
    """The index under ``data/index``, opened once per process."""
    return Index.open()


def search(query: str, k: int = DEFAULT_K, filters: SearchFilters | None = None, *,
           index: Index | None = None, mode: SearchMode = "vector") -> list[SearchHit]:
    """The ``k`` chunks that best answer ``query``, best first, with score and metadata."""
    index = index or default_index()
    where = (filters or SearchFilters()).where()
    ranked = RANKERS[mode](index, query, k, where)
    return [_hit(row, score, rank) for rank, (row, score) in enumerate(ranked[:k], start=1)]


def _vector(index: Index, query: str, limit: int, where: str | None) -> list[tuple[dict, float]]:
    """Nearest chunks by cosine; the score is the similarity, 1 is identical."""
    builder = (index.table.search(index.embedder.embed_query(query), vector_column_name="vector")
               .distance_type("cosine").limit(limit))
    if where:
        builder = builder.where(where, prefilter=True)
    return [(row, 1.0 - row["_distance"]) for row in builder.to_list()]


def _fts(index: Index, query: str, limit: int, where: str | None) -> list[tuple[dict, float]]:
    """Best chunks by BM25. The question is reduced to its words: the full-text query
    parser reads punctuation and quotes as operators."""
    words = " ".join(WORD.findall(query.lower()))
    if not words:
        return []
    builder = index.table.search(words, query_type="fts").limit(limit)
    if where:
        builder = builder.where(where, prefilter=True)
    return [(row, row["_score"]) for row in builder.to_list()]


def _hybrid(index: Index, query: str, limit: int, where: str | None) -> list[tuple[dict, float]]:
    """Both rankings fused by reciprocal rank: a chunk high in either list rises."""
    depth = max(limit, FUSION_DEPTH)
    fused: dict[str, float] = {}
    rows: dict[str, dict] = {}
    for ranking in (_vector(index, query, depth, where), _fts(index, query, depth, where)):
        for rank, (row, _) in enumerate(ranking, start=1):
            fused[row["chunk_id"]] = fused.get(row["chunk_id"], 0.0) + 1.0 / (RRF_K + rank)
            rows.setdefault(row["chunk_id"], row)
    best = sorted(fused, key=fused.__getitem__, reverse=True)[:limit]
    return [(rows[chunk_id], fused[chunk_id]) for chunk_id in best]


def _hit(row: dict, score: float, rank: int) -> SearchHit:
    """A LanceDB row as a hit, without the vector and the internal columns."""
    return SearchHit(**{name: row[name] for name in HIT_FIELDS}, score=float(score), rank=rank)


RANKERS = {"vector": _vector, "fts": _fts, "hybrid": _hybrid}
