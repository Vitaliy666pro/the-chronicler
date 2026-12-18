"""Where the index lives: the embedding cache, the LanceDB table and its passport.

Everything is under ``data/index/``, which git ignores: the index is rebuilt from
``data/corpus/chunks.jsonl``, and the cache makes that rebuild free when the corpus
has not changed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from chronicler.retrieval.embed import PROJECT_ROOT

INDEX_DIR = PROJECT_ROOT / "data" / "index"
TABLE_NAME = "chunks"
INFO_FILE = "index.json"


def text_hash(text: str) -> str:
    """The cache key of a chunk: its text, so an edited chunk is embedded again."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class IndexInfo(BaseModel):
    """The passport of a built index: a query must be embedded by the same model and size."""

    model_config = ConfigDict(extra="forbid")

    model: str
    dimension: int = Field(gt=0)
    chunks: int = Field(ge=0)
    corpus_sha256: str


def write_info(info: IndexInfo, index_dir: Path = INDEX_DIR) -> None:
    """Save the passport next to the table."""
    (index_dir / INFO_FILE).write_text(info.model_dump_json(indent=2) + "\n", encoding="utf-8")


def read_info(index_dir: Path = INDEX_DIR) -> IndexInfo:
    """The passport of the index, or a hint to build it first."""
    path = index_dir / INFO_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: build the index with `chronicler index` first")
    return IndexInfo.model_validate_json(path.read_text(encoding="utf-8"))


class EmbeddingCache:
    """Vectors already paid for, keyed by the hash of the chunk text.

    One file per model and dimension: a vector of one model is not a vector of
    another, and mixing them in one table would corrupt the search without an error.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._vectors: dict[str, list[float]] = {}
        if path.is_file():
            table = pq.read_table(path)
            self._vectors = dict(zip(table["text_hash"].to_pylist(),
                                     table["vector"].to_pylist(), strict=True))

    @classmethod
    def for_model(cls, model: str, dimension: int, index_dir: Path = INDEX_DIR) -> EmbeddingCache:
        """The cache file of one model and one dimension."""
        return cls(index_dir / "embeddings" / f"{model}_{dimension}.parquet")

    def __contains__(self, key: str) -> bool:
        return key in self._vectors

    def __len__(self) -> int:
        return len(self._vectors)

    def get(self, key: str) -> list[float]:
        """The cached vector of one chunk text."""
        return self._vectors[key]

    def put(self, keys: Sequence[str], vectors: Sequence[Sequence[float]]) -> None:
        """Remember a batch of fresh vectors."""
        self._vectors.update(zip(keys, (list(vector) for vector in vectors), strict=True))

    def save(self) -> None:
        """Write the cache through a temporary file, so a crash never leaves half a file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.table({
            "text_hash": pa.array(list(self._vectors), pa.string()),
            "vector": pa.array(list(self._vectors.values()), pa.list_(pa.float32())),
        })
        temporary = self.path.with_suffix(".tmp")
        pq.write_table(table, temporary)
        temporary.replace(self.path)


def table_schema(dimension: int) -> pa.Schema:
    """The columns of the index: the chunk metadata a citation needs, the text, the vector."""
    return pa.schema([
        pa.field("chunk_id", pa.string()),
        pa.field("corpus_id", pa.string()),
        pa.field("source_title", pa.string()),
        pa.field("author", pa.string()),
        pa.field("year", pa.int32()),
        pa.field("language", pa.string()),
        pa.field("text_language", pa.string()),
        pa.field("section", pa.string()),
        pa.field("chunk_index", pa.int32()),
        pa.field("text", pa.string()),
        pa.field("text_hash", pa.string()),
        pa.field("vector", pa.list_(pa.float32(), dimension)),
    ])


def write_table(rows: Iterable[dict], dimension: int, index_dir: Path = INDEX_DIR):
    """Replace the LanceDB table with ``rows`` and index its text for full-text search."""
    import lancedb  # imported here: it adds a second to every other `chronicler` command

    index_dir.mkdir(parents=True, exist_ok=True)
    data = pa.Table.from_pylist(list(rows), schema=table_schema(dimension))
    table = lancedb.connect(index_dir).create_table(TABLE_NAME, data=data, mode="overwrite")
    # The full-text index is cheap and local; whether search uses it is decided by the
    # measurement of D19, not here.
    table.create_fts_index("text", replace=True)
    return table


def open_table(index_dir: Path = INDEX_DIR):
    """The LanceDB table of a built index."""
    import lancedb

    read_info(index_dir)  # a table without its passport cannot be queried honestly
    return lancedb.connect(index_dir).open_table(TABLE_NAME)
