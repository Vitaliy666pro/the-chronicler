"""Offline smoke: a tiny public-domain corpus, both tools, and a cited answer."""

from __future__ import annotations

import math
import zlib
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pytest
from pydantic import BaseModel

from chronicler.config import load_settings
from chronicler.llm.engine import AskRequest, Chronicler
from chronicler.retrieval.build import WORD, build, load_chunks
from chronicler.retrieval.search import Index, SearchFilters, search
from chronicler.retrieval.store import EmbeddingCache

EXAMPLES = Path(__file__).resolve().parents[1] / "data" / "examples"
CORPUS = EXAMPLES / "corpus.jsonl"
MINI_MARTS = EXAMPLES / "mini_marts.sql"
DIMENSION = 64


class BagEmbedder:
    """Deterministic bag-of-words vectors: offline, not a quality benchmark."""

    model = "smoke-bag"
    dimension = DIMENSION

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * DIMENSION
        for word in WORD.findall(text.lower()):
            vector[zlib.crc32(word.encode()) % DIMENSION] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)


class FakeFunction(BaseModel):
    name: str
    arguments: str


class FakeToolCall(BaseModel):
    id: str
    type: str = "function"
    function: FakeFunction


def _completion(reason: str, content: str = "", tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls,
                              reasoning_content="I think.")
    usage = SimpleNamespace(
        prompt_cache_hit_tokens=10,
        prompt_cache_miss_tokens=100,
        completion_tokens=20,
        prompt_tokens=110,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=5),
    )
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason=reason, message=message)],
                           usage=usage, model="deepseek-flash")


class FakeClient:
    """Plays back model responses in order and records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


class IndexRetriever:
    embedding_model = "voyage-4-large"

    def __init__(self, index: Index):
        self.index = index

    def search(self, query: str, k: int, filters: SearchFilters):
        return search(query, k, filters, index=self.index), 2


class EmptyRetriever:
    embedding_model = "voyage-4-large"

    def search(self, query: str, k: int, filters: SearchFilters):
        return [], 0


@pytest.fixture
def sample_index(tmp_path):
    chunks = load_chunks(CORPUS)
    embedder = BagEmbedder()
    cache = EmbeddingCache.for_model(embedder.model, embedder.dimension, tmp_path)
    build(chunks, embedder, cache, tmp_path)
    return Index.open(tmp_path, embedder)


@pytest.fixture
def marts(tmp_path):
    path = tmp_path / "marts.duckdb"
    connection = duckdb.connect(str(path))
    connection.execute(MINI_MARTS.read_text(encoding="utf-8"))
    connection.close()
    return path


def test_a_question_uses_source_search_and_read_only_sql(sample_index, marts):
    settings = load_settings().chat.model_copy(update={"max_iterations": 4, "sql_max_rows": 5})
    hits = search("gold room ransom", 3, index=sample_index)
    assert hits[0].chunk_id == "xerez_1872_markham_00188"
    calls = [
        FakeToolCall(id="s1", function=FakeFunction(name="search_sources", arguments=(
            '{"query":"gold room ransom","k":3,"corpus_id":null,"language":null}'))),
        FakeToolCall(id="q1", function=FakeFunction(name="query_dataset", arguments=(
            '{"sql":"SELECT event_id, place FROM events"}'))),
    ]
    client = FakeClient([
        _completion("tool_calls", tool_calls=calls),
        _completion("stop", f"The room is measured in the chronicle [{hits[0].chunk_id}]; "
                            "its capture is in the dataset [dataset:1:1].\nVERDICT: answered"),
    ])
    chronicler = Chronicler(client, IndexRetriever(sample_index), marts, settings)
    answer = chronicler.ask(AskRequest(question="How large was the room of the ransom?"))

    assert answer.verdict == "answered"
    assert {citation.kind for citation in answer.citations} == {"chunk", "dataset"}
    assert answer.citations[0].source == hits[0].chunk_id
    assert answer.unverified_sources == []
    assert answer.cost.total_usd > 0 and answer.seconds >= 0
    assert answer.tool_calls == ["search_sources", "query_dataset"]


def test_a_missing_answer_can_be_returned_as_not_found(marts):
    settings = load_settings().chat.model_copy(update={"max_iterations": 3})
    client = FakeClient([_completion("stop",
                                    "The sources do not answer this.\nVERDICT: not_found")])
    chronicler = Chronicler(client, EmptyRetriever(), marts, settings)
    answer = chronicler.ask(AskRequest(question="What was the weather in Cusco?"))
    assert answer.verdict == "not_found" and answer.citations == []
    assert answer.unverified_sources == []
