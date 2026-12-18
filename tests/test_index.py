"""The chat index of D19: cache, filters, the three search modes and the metrics.

Everything runs on a small fake index: the embedder is a bag of hashed words, so
cosine similarity is word overlap, and nothing here touches the network.
"""

import math
import zlib

import pytest

from chronicler.corpus.chunk import CorpusChunk
from chronicler.corpus.manifest import SOURCES
from chronicler.retrieval import build, embed
from chronicler.retrieval.build import UNREADABLE, embed_missing, load_chunks, plan, text_language
from chronicler.evaluation.retrieval import (
    QUESTIONS_FILE,
    Question,
    QuestionResult,
    language_lines,
    load_questions,
    metrics,
    score_question,
)
from chronicler.retrieval.search import Index, SearchFilters, SearchHit, search
from chronicler.retrieval.store import EmbeddingCache, read_info

DIMENSION = 64


class WordEmbedder:
    """A bag of hashed words: deterministic, offline, and close texts share words."""

    model = "fake-words"
    dimension = DIMENSION

    def __init__(self):
        self.calls = 0

    def embed_documents(self, texts):
        self.calls += 1
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)

    def _vector(self, text):
        vector = [0.0] * DIMENSION
        for word in build.WORD.findall(text.lower()):
            vector[zlib.crc32(word.encode()) % DIMENSION] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


TEXTS = {
    ("xerez", "en"): "The ransom was a room filled with gold and twice with silver, and "
                     "the gold was melted down at Cajamarca by the Spaniards.",
    ("xerez", "en2"): "The Governor marched with his men over the mountains toward the "
                      "town, and the road was steep and the passes were cold.",
    ("prescott", "en"): "Huayna Capac died of a pestilence at Quito, and the empire was "
                        "divided between Huascar and Atahualpa his sons.",
    ("prescott", "es"): "el rescate de oro y plata que dio Atabalipa por su libertad fue "
                        "muy grande y se fundio en Caxamalca",
    ("guaman", "ocr"): "i'' f''\" ^P\". J<»«/ e^Au^.>A/aVtAíUm^r/x^ti covUflJ ojojACíifmu Va "
                       "e^Lt ja ryt^^ CAtUA (t^SOJOSy UuL^ cdj^^tlo Í^La.^ A &(i!i Ay m*^tr "
                       "y¡yet^\\a HS íi hujj y\\ít5 V CA^i ^Xlv tAttíoJ ptí)X' mo5 amor",
}


def _chunk(corpus_id, index, text):
    """A chunk of a fake source, with the metadata the real ones carry."""
    language = "es" if corpus_id == "guaman" else "en"
    return CorpusChunk(chunk_id=f"{corpus_id}_{index:05d}", corpus_id=corpus_id,
                       source_title=corpus_id.title(), author="Author", year=1600,
                       language=language, section="Chapter I", chunk_index=index,
                       char_start=0, char_end=len(text), text=text)


@pytest.fixture
def chunks():
    """Five chunks: three English, one Spanish quotation inside an English source, one OCR."""
    return [_chunk(corpus_id, index, text)
            for index, ((corpus_id, _), text) in enumerate(TEXTS.items())]


@pytest.fixture
def built(tmp_path, chunks, monkeypatch):
    """A fake index on disk, built through the same code as the real one."""
    monkeypatch.setattr(build, "count_tokens", lambda texts, model: (len(texts), "test"))
    embedder = WordEmbedder()
    cache = EmbeddingCache.for_model(embedder.model, embedder.dimension, tmp_path)
    build.build(chunks, embedder, cache, tmp_path)
    return Index.open(tmp_path, embedder)


def test_text_language_reads_the_text_not_the_source():
    """A Spanish quotation is Spanish, English prose is English, and OCR noise is neither."""
    assert text_language(TEXTS[("prescott", "en")]) == "en"
    assert text_language(TEXTS[("prescott", "es")]) == "es"
    assert text_language(TEXTS[("guaman", "ocr")]) == UNREADABLE
    assert text_language("") == UNREADABLE


def test_the_key_comes_from_the_environment_first(tmp_path, monkeypatch):
    """The environment wins over the file, and the file is read when the environment is empty."""
    env_file = tmp_path / ".env"
    env_file.write_text('OTHER=1\nVOYAGE_API_KEY="from-file"\n', encoding="utf-8")
    monkeypatch.delenv(embed.API_KEY_NAME, raising=False)
    assert embed.api_key(env_file) == "from-file"
    monkeypatch.setenv(embed.API_KEY_NAME, "from-env")
    assert embed.api_key(env_file) == "from-env"


def test_the_dotenv_parser_accepts_an_export_prefix(tmp_path, monkeypatch):
    """The same dotenv syntax works for the Voyage and DeepSeek keys."""
    env_file = tmp_path / ".env"
    env_file.write_text('export VOYAGE_API_KEY="from-export"\n', encoding="utf-8")
    monkeypatch.delenv(embed.API_KEY_NAME, raising=False)
    assert embed.api_key(env_file) == "from-export"


def test_a_missing_key_stops_the_build(tmp_path, monkeypatch):
    """No key means no index: there is no silent fall back to another provider."""
    monkeypatch.delenv(embed.API_KEY_NAME, raising=False)
    with pytest.raises(embed.MissingApiKeyError):
        embed.api_key(tmp_path / ".env")


def test_a_second_run_pays_for_nothing(tmp_path, chunks):
    """The cache is keyed by the text: an unchanged corpus is embedded once."""
    embedder = WordEmbedder()
    cache = EmbeddingCache.for_model(embedder.model, embedder.dimension, tmp_path)
    assert embed_missing(chunks, embedder, cache) == len(chunks)
    reloaded = EmbeddingCache.for_model(embedder.model, embedder.dimension, tmp_path)
    assert len(reloaded) == len(chunks)
    assert embed_missing(chunks, embedder, reloaded) == 0
    assert embedder.calls == 1


def test_an_edited_chunk_is_embedded_again(tmp_path, chunks):
    """Changing the text of one chunk costs one chunk, not the corpus."""
    embedder = WordEmbedder()
    cache = EmbeddingCache.for_model(embedder.model, embedder.dimension, tmp_path)
    embed_missing(chunks, embedder, cache)
    edited = [*chunks[:-1], chunks[-1].model_copy(update={"text": "a corrected transcription"})]
    assert embed_missing(edited, embedder, cache) == 1


def test_the_dry_run_counts_without_embedding(tmp_path, chunks, monkeypatch):
    """The plan says how many distinct texts a run would send and touches no provider."""
    monkeypatch.setattr(build, "count_tokens", lambda texts, model: (10 * len(texts), "test"))
    doubled = [*chunks, chunks[0].model_copy(update={"chunk_id": "xerez_00099"})]
    cache = EmbeddingCache.for_model("voyage-4-large", 1024, tmp_path)
    result = plan(doubled, cache, "voyage-4-large", 1024)
    assert (result.chunks, result.cached, result.texts_to_embed) == (6, 0, 5)
    assert (result.tokens_total, result.tokens_to_embed) == (60, 50)
    assert "$" in result.summary()


def test_the_index_keeps_its_passport(built, chunks, tmp_path):
    """The model and size of the vectors are written next to the table."""
    info = read_info(tmp_path)
    assert (info.model, info.dimension, info.chunks) == ("fake-words", DIMENSION, len(chunks))
    assert built.table.count_rows() == len(chunks)


def test_vector_search_ranks_the_closest_chunk_first(built):
    """The ransom question finds the ransom chunk, with a cosine score in (0, 1]."""
    hits = search("the gold of the ransom at Cajamarca", 3, index=built)
    assert hits[0].chunk_id == "xerez_00000"
    assert [hit.rank for hit in hits] == [1, 2, 3]
    assert 0 < hits[0].score <= 1.0 + 1e-6
    assert isinstance(hits[0], SearchHit) and hits[0].section == "Chapter I"


def test_filters_by_source_and_by_language_of_the_text(built):
    """A source filter and a language filter narrow the candidates before ranking."""
    only_prescott = search("gold", 5, SearchFilters(corpus_ids=("prescott",)), index=built)
    assert {hit.corpus_id for hit in only_prescott} == {"prescott"}
    spanish = search("gold", 5, SearchFilters(language="es"), index=built)
    assert [hit.chunk_id for hit in spanish] == ["prescott_00003"]


def test_unreadable_chunks_compete_only_when_asked(built):
    """OCR noise is left out by default, so the chat cannot cite it."""
    default = search("amor", 5, index=built)
    everything = search("amor", 5, SearchFilters(include_unreadable=True), index=built)
    assert "guaman_00004" not in {hit.chunk_id for hit in default}
    assert "guaman_00004" in {hit.chunk_id for hit in everything}


def test_full_text_and_hybrid_modes_answer_too(built):
    """BM25 finds a rare word; the fused ranking keeps it on top."""
    for mode in ("fts", "hybrid"):
        hits = search("Huascar?", 2, index=built, mode=mode)
        assert hits[0].chunk_id == "prescott_00002", mode


def test_full_text_search_survives_a_question_of_punctuation(built):
    """A question with no words is an empty answer, not a parser error."""
    assert search("?!", 3, index=built, mode="fts") == []


def test_a_query_embedder_of_another_model_is_refused(built):
    """A question embedded by another model would land in another space."""
    other = WordEmbedder()
    other.model = "another-model"
    with pytest.raises(ValueError, match="built with"):
        Index(built.table, built.info, other)


def test_a_source_filter_takes_only_slugs():
    """The ids go into a SQL filter, so anything but a slug is refused."""
    with pytest.raises(ValueError):
        SearchFilters(corpus_ids=("xerez' OR 1=1 --",))


def _hit(chunk_id, rank, score=0.5, language="en"):
    """A search hit with only the fields the metrics read."""
    return SearchHit(chunk_id=chunk_id, corpus_id="xerez", source_title="Xerez", author="A",
                     year=1872, language="en", text_language=language, section="s",
                     chunk_index=0, text="t", score=score, rank=rank)


def _question(question_type="fact", expected="a_00001;a_00002", language="en"):
    """A control question with the given expected chunks."""
    return Question(question_id="q01", question="?", question_type=question_type, topic="t",
                    answer_language=language, expected_chunk_ids=expected)


def test_score_question_finds_the_first_rank_and_the_recall():
    """One of two expected chunks at rank 3: recall@5 is a half, the first rank is 3."""
    hits = [_hit("x", 1, 0.9), _hit("y", 2), _hit("a_00002", 3), _hit("z", 4, language=UNREADABLE)]
    result = score_question(_question(), hits)
    assert (result.first_rank, result.recall_at_5, result.top_score) == (3, 0.5, 0.9)
    assert result.unreadable_in_top == 1


def test_twins_count_as_one_answer():
    """Either scan of the same Garcilaso passage answers; the recall counts answers."""
    question = _question(expected="a_00001|b_00001;a_00002")
    assert question.expected_chunk_ids == (("a_00001", "b_00001"), ("a_00002",))
    result = score_question(question, [_hit("b_00001", 1), _hit("z", 2)])
    assert (result.first_rank, result.recall_at_5) == (1, 0.5)


def test_language_lines_count_the_expected_chunks_found():
    """The cross-language check: Spanish chunks expected and found for English questions."""
    question = _question(expected="a_00001;s_00001", language="mixed")
    result = score_question(question, [_hit("s_00001", 1)])
    lines = language_lines([question], [result], {"a_00001": "en", "s_00001": "es"})
    assert lines == ["- expected chunks in en found in the top-10: 0 of 1",
                     "- expected chunks in es found in the top-10: 1 of 1"]


def test_metrics_leave_the_questions_without_an_answer_aside():
    """MRR and hit@k are over answerable questions; a miss counts as zero."""
    def result(question_type, rank):
        return QuestionResult(question_id="q", question_type=question_type, answer_language="en",
                              first_rank=rank, recall_at_5=1.0 if rank else 0.0,
                              recall_at_10=1.0 if rank else 0.0, top_score=0.5,
                              unreadable_in_top=0, retrieved=())
    values = metrics([result("fact", 1), result("fact", 2), result("date", None),
                      result("no_answer", None)])
    assert values["n"] == 3
    assert values["MRR"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert values["hit@10"] == pytest.approx(2 / 3)


def test_a_question_without_an_answer_names_no_chunk():
    """The no-answer type and an empty list of chunks go together, both ways."""
    assert _question("no_answer", "", "none").expected_chunk_ids == ()
    with pytest.raises(ValueError):
        _question("no_answer", "a_00001", "none")
    with pytest.raises(ValueError):
        _question("fact", "", "en")


def test_the_control_questions_are_thirty_and_well_formed():
    """30 questions, 3-4 of them without an answer, every chunk id of a known source."""
    questions = load_questions(QUESTIONS_FILE)
    corpus_ids = {source.corpus_id for source in SOURCES if source.include_in_chunks}
    assert len(questions) == 30
    assert len({question.question_id for question in questions}) == 30
    assert 3 <= sum(question.question_type == "no_answer" for question in questions) <= 4
    for question in questions:
        for chunk_id in question.chunk_ids():
            assert chunk_id.rsplit("_", 1)[0] in corpus_ids, chunk_id


@pytest.mark.skipif(not build.CHUNKS_FILE.is_file(), reason="the corpus is not built here")
def test_every_expected_chunk_exists_in_the_corpus():
    """A control question that points at a missing chunk would be a silent zero."""
    known = {chunk.chunk_id for chunk in load_chunks()}
    missing = [chunk_id for question in load_questions(QUESTIONS_FILE)
               for chunk_id in question.chunk_ids() if chunk_id not in known]
    assert missing == []
