"""Build the chat index out of ``data/corpus/chunks.jsonl``: plan, embed, write.

A rebuild pays only for chunks whose text it has not embedded before (the cache
is keyed by the hash of the text), and ``chronicler index --dry-run`` says what a rebuild
would cost without a single request to the provider.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from chronicler.corpus.chunk import CorpusChunk
from chronicler.corpus.manifest import CHUNKS_FILE
from chronicler.retrieval.embed import (
    BATCH_SIZE,
    DEFAULT_DIMENSION,
    DEFAULT_MODEL,
    FREE_TOKENS_PER_MODEL,
    Embedder,
    VoyageEmbedder,
    count_tokens,
    price_usd,
)
from chronicler.retrieval.store import INDEX_DIR, EmbeddingCache, IndexInfo, text_hash, write_info, write_table

# The language of a chunk is read off its text, not off its source: Prescott's appendix
# quotes the Spanish originals verbatim, and the OCR of the Guaman Poma manuscript is
# not text in any language; nor are the back-of-book indexes and subscriber lists. A share of the commonest words is enough to tell the three
# apart; the threshold sits well below what the clean sources show (0.41-0.45, D19).
STOPWORDS = {
    "en": frozenset("the of and to in a that he was his it with as for is by on which they "
                    "were from this at be had not but their all have an or him who are".split()),
    "es": frozenset("de la que el en y los se del las un por con no una su para es al lo "
                    "como mas pero sus le ha si sin sobre este ya entre cuando fue muy".split()),
}
READABLE_SHARE = 0.15
UNREADABLE = "unreadable"
WORD = re.compile(r"[a-záéíóúüñ]+")
SAVE_EVERY_BATCHES = 10


class IndexPlan(BaseModel):
    """What a rebuild would do and cost; the answer of ``chronicler index --dry-run``."""

    model_config = ConfigDict(extra="forbid")

    model: str
    dimension: int
    chunks: int
    cached: int
    texts_to_embed: int
    tokens_total: int
    tokens_to_embed: int
    token_count_method: str

    def summary(self) -> str:
        """The plan in the words the command prints."""
        return "\n".join([
            f"model: {self.model}, {self.dimension} dimensions",
            f"chunks: {self.chunks}, {self.cached} of them cached; "
            f"distinct texts to embed: {self.texts_to_embed}",
            f"tokens: {self.tokens_total:,} in the corpus, {self.tokens_to_embed:,} to embed "
            f"({self.token_count_method})",
            f"price of this run: ${price_usd(self.tokens_to_embed, self.model):.4f}; "
            f"of a full rebuild: ${price_usd(self.tokens_total, self.model):.4f} "
            f"(list price; the first {FREE_TOKENS_PER_MODEL // 1_000_000}M tokens "
            "of the model are free)",
        ])


def load_chunks(path: Path = CHUNKS_FILE) -> list[CorpusChunk]:
    """The chunks of D18, validated: the index trusts nothing it did not check."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: build the corpus with `chronicler corpus` first")
    with path.open(encoding="utf-8") as handle:
        return [CorpusChunk.model_validate_json(line) for line in handle if line.strip()]


def text_language(text: str) -> str:
    """``en``, ``es`` or ``unreadable``, by the share of the commonest words of each."""
    words = WORD.findall(text.lower())
    if not words:
        return UNREADABLE
    shares = {language: sum(word in common for word in words) / len(words)
              for language, common in STOPWORDS.items()}
    language = max(shares, key=shares.__getitem__)
    return language if shares[language] >= READABLE_SHARE else UNREADABLE


def plan(chunks: Sequence[CorpusChunk], cache: EmbeddingCache, model: str,
         dimension: int) -> IndexPlan:
    """Count what a rebuild would embed, without calling the provider."""
    missing = _missing_texts(chunks, cache)
    tokens_total, method = count_tokens([chunk.text for chunk in chunks], model)
    tokens_to_embed = count_tokens(missing, model)[0] if missing else 0
    return IndexPlan(model=model, dimension=dimension, chunks=len(chunks),
                     cached=sum(text_hash(chunk.text) in cache for chunk in chunks),
                     texts_to_embed=len(missing), tokens_total=tokens_total,
                     tokens_to_embed=tokens_to_embed, token_count_method=method)


def embed_missing(chunks: Sequence[CorpusChunk], embedder: Embedder,
                  cache: EmbeddingCache) -> int:
    """Embed every chunk text the cache lacks, in batches; return how many were embedded.

    The cache is saved every few batches and on the way out of an error, so a run
    stopped by a rate limit resumes where it stopped instead of paying again.
    """
    missing = _missing_texts(chunks, cache)
    try:
        for number, batch in enumerate(_batches(missing, BATCH_SIZE), start=1):
            cache.put([text_hash(text) for text in batch], embedder.embed_documents(batch))
            _checkpoint(cache, number)
    finally:
        if missing:
            cache.save()
    return len(missing)


def index_rows(chunks: Sequence[CorpusChunk], cache: EmbeddingCache) -> Iterator[dict]:
    """One row of the LanceDB table per chunk, with its vector from the cache."""
    for chunk in chunks:
        key = text_hash(chunk.text)
        yield {
            **chunk.model_dump(include={"chunk_id", "corpus_id", "source_title", "author",
                                        "year", "language", "section", "chunk_index", "text"}),
            "text_language": text_language(chunk.text),
            "text_hash": key,
            "vector": cache.get(key),
        }


def build(chunks: Sequence[CorpusChunk], embedder: Embedder, cache: EmbeddingCache,
          index_dir: Path = INDEX_DIR) -> str:
    """Embed what is missing, write the table and its passport; return a summary."""
    embedded = embed_missing(chunks, embedder, cache)
    write_table(index_rows(chunks, cache), embedder.dimension, index_dir)
    write_info(IndexInfo(model=embedder.model, dimension=embedder.dimension,
                         chunks=len(chunks), corpus_sha256=_corpus_hash(chunks)), index_dir)
    return "\n".join([
        f"index: {len(chunks)} chunks in {index_dir}",
        f"embedded now: {embedded}, taken from the cache: {len(chunks) - embedded}",
        f"model: {embedder.model}, {embedder.dimension} dimensions",
    ])


def run(dry_run: bool = False, model: str = DEFAULT_MODEL,
        dimension: int = DEFAULT_DIMENSION) -> str:
    """``chronicler index``: the plan on a dry run, otherwise the plan and the build."""
    chunks = load_chunks()
    cache = EmbeddingCache.for_model(model, dimension)
    summary = plan(chunks, cache, model, dimension).summary()
    if dry_run:
        return summary
    return summary + "\n" + build(chunks, VoyageEmbedder(model, dimension), cache)


def _missing_texts(chunks: Sequence[CorpusChunk], cache: EmbeddingCache) -> list[str]:
    """Distinct chunk texts the cache has no vector for, in corpus order."""
    missing = {text_hash(chunk.text): chunk.text for chunk in chunks
               if text_hash(chunk.text) not in cache}
    return list(missing.values())


def _checkpoint(cache: EmbeddingCache, batch_number: int) -> None:
    """Save the cache every few batches: a long run loses at most those few on a crash."""
    if batch_number % SAVE_EVERY_BATCHES == 0:
        cache.save()


def _batches(texts: Sequence[str], size: int) -> Iterator[list[str]]:
    """Consecutive slices of at most ``size`` texts."""
    for start in range(0, len(texts), size):
        yield list(texts[start:start + size])


def _corpus_hash(chunks: Sequence[CorpusChunk]) -> str:
    """A fingerprint of the corpus the index was built from, to tell a stale index."""
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(json.dumps([chunk.chunk_id, text_hash(chunk.text)]).encode("utf-8"))
    return digest.hexdigest()
