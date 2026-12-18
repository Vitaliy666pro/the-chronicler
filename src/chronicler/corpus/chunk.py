"""Turn one raw corpus text into retrieval-sized chunks with source metadata."""

from __future__ import annotations

import re
import textwrap
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from chronicler.corpus.manifest import CorpusSource

MAX_CHARS = 1400
GUTENBERG_START = re.compile(r"^\s*\*{3}\s*START OF (?:THE|THIS) PROJECT GUTENBERG", re.I)
GUTENBERG_END = re.compile(r"^\s*\*{3}\s*END OF (?:THE|THIS) PROJECT GUTENBERG", re.I)
CHAPTER_HEADING = re.compile(
    r"^\s*(?:CHAPTER|CAP[IÍ]TULO|CAPITULO)\s+(?:[IVXLCDM]+|\d+)[.\s]*(.*)$",
    re.I,
)
JUNK_LINE = re.compile(
    r"^(?:Digitized by|Generated on|https?://|Page\s+\d+\s*$|EX LIBRIS)",
    re.I,
)
PARAGRAPH_BREAK = "\x00"


class CorpusChunk(BaseModel):
    """One chunk of the corpus, with enough metadata for a citation and an index."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    corpus_id: str
    source_title: str
    author: str
    year: int
    language: str
    section: str
    chunk_index: int = Field(ge=0)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    text: str


def strip_gutenberg(text: str) -> str:
    """Keep only the body between Project Gutenberg's START and END markers."""
    lines = text.splitlines()
    start = next((index for index, line in enumerate(lines) if GUTENBERG_START.match(line)),
                 None)
    end = next((index for index, line in enumerate(lines) if GUTENBERG_END.match(line)),
               None)
    if start is None:
        return text
    if end is None:
        return "\n".join(lines[start + 1:])
    return "\n".join(lines[start + 1:end])


def chunk_text(text: str, source: CorpusSource, max_chars: int = MAX_CHARS) -> list[CorpusChunk]:
    """Split one source into chunks, using chapter headings when they can be read."""
    body = strip_gutenberg(text)
    sections = _sections(body)
    chunks: list[CorpusChunk] = []
    for index, section in enumerate(sections):
        chunks.extend(_chunks_for_section(source, index, *section, offset=len(chunks)))
    return chunks


def _sections(body: str) -> list[tuple[str, str]]:
    """Split the raw body on chapter headings; return ``(heading, text)`` pairs."""
    lines = body.splitlines()
    breaks = [(index, _heading(line)) for index, line in enumerate(lines)
              if _heading(line)]
    if not breaks:
        return [("", "\n".join(lines))]

    sections: list[tuple[str, str]] = []
    for position, (start, heading) in enumerate(breaks):
        end = breaks[position + 1][0] if position + 1 < len(breaks) else len(lines)
        sections.append((heading, "\n".join(lines[start + 1:end])))
    if breaks and breaks[0][0] > 0:
        sections.insert(0, ("", "\n".join(lines[:breaks[0][0]])))
    return sections


def _heading(line: str) -> str | None:
    """A cleaned chapter heading, or ``None`` when the line is not one."""
    match = CHAPTER_HEADING.match(line)
    if not match:
        return None
    return " ".join(line.split()).strip()


def _chunks_for_section(source: CorpusSource, section_index: int, heading: str,
                        text: str, offset: int) -> list[CorpusChunk]:
    """Split one section into chunks that stay under ``max_chars``."""
    paragraphs = _paragraphs(text)
    return _group_paragraphs(source, section_index, heading, paragraphs, offset)


def _paragraphs(text: str) -> list[str]:
    """Normalise line wraps and front matter, then return non-empty paragraphs."""
    lines = [line.strip() for line in text.splitlines()
             if line.strip() and not JUNK_LINE.match(line)]
    if not lines:
        return []
    joined = "\n".join(lines)
    joined = re.sub(r"\n{2,}", PARAGRAPH_BREAK, joined)
    joined = re.sub(r"\n", " ", joined)
    joined = joined.replace(PARAGRAPH_BREAK, "\n\n")
    joined = re.sub(r"[ \t]{2,}", " ", joined)
    return [paragraph.strip() for paragraph in joined.split("\n\n") if paragraph.strip()]


def _group_paragraphs(source: CorpusSource, section_index: int, heading: str,
                      paragraphs: Sequence[str], offset: int) -> list[CorpusChunk]:
    """Pack paragraphs into chunks, splitting only paragraphs longer than the limit."""
    chunks: list[CorpusChunk] = []
    buffer: list[str] = []
    buffer_chars = 0

    for paragraph in paragraphs:
        if len(paragraph) > MAX_CHARS:
            chunks.extend(_finish(buffer, source, section_index, heading, offset + len(chunks)))
            buffer = []
            buffer_chars = 0
            chunks.extend(_split_long_paragraph(source, section_index, heading,
                                                paragraph, offset + len(chunks)))
            continue
        if buffer and buffer_chars + len(paragraph) + 2 > MAX_CHARS:
            chunks.extend(_finish(buffer, source, section_index, heading, offset + len(chunks)))
            buffer = []
            buffer_chars = 0
        buffer.append(paragraph)
        buffer_chars += len(paragraph) + 2

    if buffer:
        chunks.extend(_finish(buffer, source, section_index, heading, offset + len(chunks)))
    return chunks


def _finish(paragraphs: Sequence[str], source: CorpusSource, section_index: int,
            heading: str, chunk_index: int) -> list[CorpusChunk]:
    """One chunk from the paragraphs in the buffer."""
    text = "\n\n".join(paragraphs)
    if not text.strip():
        return []
    return [_make_chunk(source, section_index, heading, chunk_index, text)]


def _split_long_paragraph(source: CorpusSource, section_index: int, heading: str,
                          paragraph: str, offset: int) -> list[CorpusChunk]:
    """Split one over-long paragraph on word boundaries."""
    pieces = textwrap.wrap(paragraph, width=MAX_CHARS, break_long_words=False,
                           break_on_hyphens=False)
    return [_make_chunk(source, section_index, heading, offset + index, piece)
            for index, piece in enumerate(pieces)]


def _make_chunk(source: CorpusSource, section_index: int, heading: str,
                chunk_index: int, text: str) -> CorpusChunk:
    """One chunk model, with a stable id and a section name that never silently loses."""
    section = heading or f"section-{section_index + 1}"
    return CorpusChunk(
        chunk_id=f"{source.corpus_id}_{chunk_index:05d}",
        corpus_id=source.corpus_id,
        source_title=source.title,
        author=source.author,
        year=source.year,
        language=source.language,
        section=section,
        chunk_index=chunk_index,
        char_start=0,
        char_end=len(text),
        text=text.strip(),
    )
