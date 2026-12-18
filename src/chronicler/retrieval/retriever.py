"""The D19 search behind the chat, with the Voyage tokens of every question counted.

The index code is used as it is; only the embedder of the questions is the chat's own,
so that the tokens Voyage reports for each query reach the price of the answer.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

from chronicler.retrieval.embed import api_key
from chronicler.retrieval.search import Index, SearchFilters, SearchHit, search
from chronicler.retrieval.store import INDEX_DIR, open_table, read_info


class MeteredEmbedder:
    """Embeds the questions of one search and keeps the token count Voyage returns.

    One per search call, so that parallel searches of one turn or of two readers never
    add to each other's count; the Voyage client underneath is shared.
    """

    def __init__(self, client, model: str, dimension: int) -> None:
        self.model = model
        self.dimension = dimension
        self.tokens = 0
        self._client = client

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Never needed by a search; the index embeds its chunks itself."""
        raise NotImplementedError("the chat embeds questions only")

    def embed_query(self, text: str) -> list[float]:
        """The vector of one question, embedded as a query, as the index was searched in D19."""
        result = self._client.embed([text], model=self.model, input_type="query",
                                    output_dimension=self.dimension, truncation=False)
        self.tokens += int(result.total_tokens)
        return list(result.embeddings[0])


class VoyageRetriever:
    """The vector search of D19 on the index under ``data/index``."""

    def __init__(self, index_dir=INDEX_DIR) -> None:
        import voyageai  # imported here: the tests run the chat on a fake retriever

        self.table = open_table(index_dir)
        self.info = read_info(index_dir)
        self.embedding_model = self.info.model
        # Six tries ride out a minute of rate limits, as for the build of the index.
        self.client = voyageai.Client(api_key=api_key(), max_retries=6)

    def search(self, query: str, k: int, filters: SearchFilters) -> tuple[list[SearchHit], int]:
        """Hits of one query, best first, and the tokens its embedding cost."""
        embedder = MeteredEmbedder(self.client, self.info.model, self.info.dimension)
        hits = search(query, k, filters, index=Index(self.table, self.info, embedder))
        return hits, embedder.tokens


@lru_cache(maxsize=1)
def default_retriever() -> VoyageRetriever:
    """One retriever per process: the table and the client are opened once."""
    return VoyageRetriever()
