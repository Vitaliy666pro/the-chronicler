"""The corpus of D18: the source list is honest and the chunker stays in bounds."""

from chronicler.corpus.chunk import MAX_CHARS, chunk_text, strip_gutenberg
from chronicler.corpus.manifest import SOURCES, CorpusSource


def _source(**overrides):
    """A synthetic public-domain source for the chunker tests."""
    values = {
        "corpus_id": "test_source",
        "title": "Test Source",
        "author": "Test Author",
        "year": 1872,
        "language": "en",
        "source_kind": "local",
        "source_url": "https://example.test/test_source",
        "raw_file": "test_source.txt",
        "licence_kind": "public_domain",
        "licence_name": "Public domain",
    }
    values.update(overrides)
    return CorpusSource.model_validate(values)


def test_every_source_id_is_unique():
    """Two sources cannot share a corpus_id: chunk ids are built from it."""
    ids = [source.corpus_id for source in SOURCES]
    assert len(ids) == len(set(ids))


def test_only_the_seven_included_sources_are_indexed():
    """Excluded references and unreadable OCR are not part of the searchable manifest."""
    assert len(SOURCES) == 7
    assert all(source.include_in_chunks for source in SOURCES)
    assert "titu_cusi_1570_instruccion" not in {source.corpus_id for source in SOURCES}
    assert "guaman_poma_1615_nueva_coronica" not in {source.corpus_id for source in SOURCES}


def test_strip_gutenberg_keeps_only_the_body():
    """The Gutenberg licence header and footer must not become searchable text."""
    text = (
        "The Project Gutenberg eBook of Test\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
        "Chapter I\n"
        "The body.\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
        "Footer"
    )
    assert strip_gutenberg(text) == "Chapter I\nThe body."


def test_chunks_detect_chapters_and_respect_the_limit():
    """A synthetic chapter gets its own section and no chunk exceeds the limit."""
    body = (
        "Chapter I\n"
        + ("word " * 600)
        + "\n\n"
        + "Chapter II\n"
        + ("word " * 700)
    )
    chunks = chunk_text(body, _source())
    assert all(chunk.text for chunk in chunks)
    assert all(len(chunk.text) <= MAX_CHARS for chunk in chunks)
    assert {"Chapter I", "Chapter II"} <= {chunk.section for chunk in chunks}
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_chunk_ids_are_unique_and_prefixed():
    """The id of a chunk says which source it came from and where it sits in it."""
    chunks = chunk_text("Chapter I\nFirst sentence. " * 80, _source())
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert all(chunk.chunk_id.startswith("test_source_") for chunk in chunks)


def test_a_missing_public_domain_raw_file_is_an_error(tmp_path, monkeypatch):
    """A source that promises chunks must have a raw file, not fail quietly."""
    from chronicler.corpus import build
    from chronicler.corpus import manifest

    source = _source().model_copy(update={"raw_file": "missing.txt"})
    monkeypatch.setattr(manifest, "RAW_DIR", tmp_path)
    try:
        build.build_chunks([source])
    except FileNotFoundError as error:
        assert "missing.txt" in str(error)
    else:
        raise AssertionError("a missing raw file must stop the corpus build")
