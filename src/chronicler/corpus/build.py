"""Write the local corpus artifacts: manifest and JSONL chunks."""

from __future__ import annotations

import json
from collections.abc import Iterable

from chronicler.corpus.chunk import CorpusChunk, chunk_text
from chronicler.corpus.manifest import CHUNKS_FILE, MANIFEST_FILE, SOURCES, CorpusSource


def build_chunks(sources: Iterable[CorpusSource] = SOURCES) -> list[CorpusChunk]:
    """Chunk every source that is licensed as public domain and has its raw file."""
    chunks: list[CorpusChunk] = []
    for source in sources:
        if not source.include_in_chunks:
            continue
        if not source.raw_path().is_file():
            raise FileNotFoundError(
                f"{source.corpus_id}: raw file {source.raw_path()} is missing"
            )
        text = source.raw_path().read_text(encoding="utf-8", errors="replace")
        chunks.extend(chunk_text(text, source))
    return chunks


def run() -> str:
    """Write ``manifest.json`` and ``chunks.jsonl`` and return a short summary."""
    chunks = build_chunks()
    CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_FILE.write_text(
        json.dumps([source.model_dump() for source in SOURCES], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with CHUNKS_FILE.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(chunk.model_dump_json() + "\n")

    included = sum(1 for source in SOURCES if source.include_in_chunks)
    reference = sum(1 for source in SOURCES if not source.include_in_chunks)
    return "\n".join([
        f"manifest.json: {len(SOURCES)} sources "
        f"({included} chunked, {reference} reference-only)",
        f"chunks.jsonl: {len(chunks)} chunks",
    ])
