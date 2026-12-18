"""Embeddings of the chat index: the Voyage client, its key and the price of a rebuild.

The index and the search only need an object that turns texts into vectors
(:class:`Embedder`), so the tests run on a fake one without the network, and the
provider is named in this module alone. There is no fallback provider: without a
Voyage key the index is not built, because vectors of another model would not be
comparable with the ones a later rebuild writes.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENV_FILE = PROJECT_ROOT / ".env"
API_KEY_NAME = "VOYAGE_API_KEY"

# Checked against docs.voyageai.com on 10.10.2026. voyage-4-large is the model Voyage
# names for multilingual retrieval, and the corpus has a Spanish source that an English
# question has to reach. The corpus is ~1.9M tokens, so even the dearest model of the
# family costs cents per rebuild, and the first 200M tokens of each voyage-4 model are free.
DEFAULT_MODEL = "voyage-4-large"
DEFAULT_DIMENSION = 1024
DIMENSIONS = (256, 512, 1024, 2048)
PRICE_PER_MILLION_TOKENS = {"voyage-4-large": 0.12, "voyage-4": 0.06, "voyage-4-lite": 0.02}
FREE_TOKENS_PER_MODEL = 200_000_000

# voyage-4-large takes at most 1 000 texts and 120K tokens per request. The longest
# chunk is ~1 000 tokens, so 64 chunks stay under the ceiling of every model of the family.
BATCH_SIZE = 64
# When the tokenizer cannot be loaded (offline), English prose runs ~4 characters per
# token on the voyage-4 tokenizer; noisy OCR runs lower, so the estimate is a floor.
CHARS_PER_TOKEN = 4


class Embedder(Protocol):
    """What the index needs from a provider: two kinds of vectors of one model and size."""

    model: str
    dimension: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Vectors of the texts as stored passages."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """The vector of one question, in the space of the stored passages."""
        ...


class MissingApiKeyError(RuntimeError):
    """The Voyage key is in neither the environment nor the root ``.env``."""


def api_key(env_file: Path = ENV_FILE) -> str:
    """The Voyage key from the environment or the root ``.env``; never from the code."""
    key = os.environ.get(API_KEY_NAME) or _env_file_values(env_file).get(API_KEY_NAME)
    if key:
        return key
    raise MissingApiKeyError(
        f"{API_KEY_NAME} is not set: put it in the environment or in {env_file} "
        "(the file is in .gitignore). The index is not built with any other provider."
    )


def _env_file_values(path: Path) -> dict[str, str]:
    """``NAME=value`` lines of a dotenv file; the project has no dependency for it."""
    if not path.is_file():
        return {}
    pairs = (line.partition("=") for line in path.read_text(encoding="utf-8").splitlines())
    return {name.strip(): value.strip().strip("\"'") for name, _, value in pairs if value.strip()}


def count_tokens(texts: Sequence[str], model: str) -> tuple[int, str]:
    """Tokens of the texts by the model's own tokenizer, and how they were counted.

    The tokenizer is a public file on Hugging Face, not a call to Voyage: counting
    costs nothing and needs no key. Offline, the count falls back to the estimate.
    """
    try:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_pretrained(f"voyageai/{model}")
    except Exception:  # offline, or the tokenizer moved: an estimate beats no answer
        estimate = sum(len(text) for text in texts) // CHARS_PER_TOKEN
        return estimate, f"estimate, {CHARS_PER_TOKEN} characters per token"
    tokenizer.no_truncation()
    tokens = sum(len(encoding.ids) for encoding in tokenizer.encode_batch(list(texts)))
    return tokens, f"tokenizer voyageai/{model}"


def price_usd(tokens: int, model: str) -> float:
    """List price of embedding ``tokens`` with ``model``, before the free allowance."""
    return tokens / 1_000_000 * PRICE_PER_MILLION_TOKENS[model]


class VoyageEmbedder:
    """The Voyage client behind the :class:`Embedder` interface."""

    def __init__(self, model: str = DEFAULT_MODEL, dimension: int = DEFAULT_DIMENSION) -> None:
        import voyageai  # imported here: the dry run and the tests never need the client

        self.model = model
        self.dimension = dimension
        # The client retries rate-limit errors with a back-off; six tries ride out a minute.
        self._client = voyageai.Client(api_key=api_key(), max_retries=6)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Vectors of the chunks, embedded as documents."""
        return self._embed(texts, "document")

    def embed_query(self, text: str) -> list[float]:
        """The vector of a question, embedded as a query."""
        return self._embed([text], "query")[0]

    def _embed(self, texts: Sequence[str], input_type: str) -> list[list[float]]:
        """One request. A text over the context is an error, not a silent truncation."""
        result = self._client.embed(list(texts), model=self.model, input_type=input_type,
                                    output_dimension=self.dimension, truncation=False)
        return [list(vector) for vector in result.embeddings]
