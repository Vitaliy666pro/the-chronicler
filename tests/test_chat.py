"""The chat of D20: prices, the dataset walls, the tools, the citations, the loop, the service.

Nothing here touches the network: the DeepSeek client is a fake that plays back
scripted responses in the OpenAI format and records every request, the search is a fake
retriever, and the dataset is a small DuckDB file written for the test.
"""

import datetime as dt
import json

import duckdb
import pytest
from fastapi.testclient import TestClient

from chronicler.api import create_app
from chronicler.evaluation import answers as evaluate
from chronicler.llm.answer import assemble, cited_chunk_ids
from chronicler.tools.dataset import DatasetError, check_sql, describe, run_query
from chronicler.llm.engine import AskRequest, Chronicler
from chronicler.llm.pricing import Usage, is_peak, model_cost_usd, request_cost_usd, voyage_cost_usd
from chronicler.llm.prompt import system_prompt
from chronicler.llm.client import MissingCredentialsError, provider_key
from chronicler.tools.sources import ShownSource, Toolbox, View, tool_definitions
from chronicler.config import Chat, TokenRates, load_settings
from chronicler.evaluation.retrieval import Question
from chronicler.retrieval.search import SearchHit

RATES = TokenRates(cache_hit=0.044, cache_miss=1.32, output=3.96)
SATURDAY = dt.datetime(2026, 10, 10, 12, tzinfo=dt.timezone.utc)
MONDAY_PEAK = dt.datetime(2026, 10, 12, 7, tzinfo=dt.timezone.utc)


class Obj:
    """An object of a fake response: attributes, and ``model_dump`` as the SDK has."""

    def __init__(self, **fields):
        self.__dict__.update(fields)

    def model_dump(self, exclude_none=False):
        return {name: value.model_dump() if isinstance(value, Obj) else value
                for name, value in self.__dict__.items()}


def _usage(hit=0, miss=100, out=50, reasoning=10):
    return Obj(prompt_cache_hit_tokens=hit, prompt_cache_miss_tokens=miss, completion_tokens=out,
               prompt_tokens=hit + miss, completion_tokens_details=Obj(reasoning_tokens=reasoning))


def _response(finish_reason, content="", tool_calls=None, usage=None, model="deepseek-v4-pro"):
    message = Obj(content=content, tool_calls=tool_calls, reasoning_content="I think.")
    return Obj(choices=[Obj(finish_reason=finish_reason, message=message)],
               usage=usage or _usage(), model=model)


def _call(call_id, name, arguments):
    return Obj(id=call_id, type="function",
               function=Obj(name=name, arguments=json.dumps(arguments)))


class FakeClient:
    """Plays back responses in order and keeps the keyword arguments of every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs, default=str)))
        return self.responses.pop(0)


class FakeRetriever:
    embedding_model = "voyage-4-large"

    def __init__(self, hits):
        self.hits = hits
        self.queries = []

    def search(self, query, k, filters):
        self.queries.append((query, k, filters))
        return self.hits[:k], 7


def _hit(chunk_id="xerez_1872_markham_00113", score=0.62, rank=1,
         text="He promised to fill a room with gold."):
    return SearchHit(chunk_id=chunk_id, corpus_id=chunk_id.rsplit("_", 1)[0],
                     source_title="Reports on the Discovery of Peru", author="Francisco de Xerez",
                     year=1872, language="en", text_language="en", section="section-3",
                     chunk_index=113, text=text, score=score, rank=rank)


@pytest.fixture
def marts(tmp_path):
    path = tmp_path / "chronicler.duckdb"
    connection = duckdb.connect(str(path))
    connection.execute("CREATE TABLE events (event_id VARCHAR, spanish_killed_central DOUBLE, "
                       "source VARCHAR)")
    connection.execute("INSERT INTO events SELECT 'e' || range, range, 'Hemming 1970' "
                       "FROM range(30)")
    connection.execute("CREATE TABLE narrative (event_id VARCHAR, body VARCHAR)")
    connection.close()
    return path


@pytest.fixture
def chat_settings():
    return load_settings().chat.model_copy(update={"max_iterations": 3, "sql_max_rows": 5})


# --- pricing -------------------------------------------------------------------------


def test_the_price_counts_every_kind_of_token_at_its_rate():
    usage = Usage(prompt_cache_hit_tokens=1_000_000, prompt_cache_miss_tokens=1_000_000,
                  completion_tokens=1_000_000)
    assert model_cost_usd(usage, RATES) == pytest.approx(0.044 + 1.32 + 3.96)


def test_off_peak_hours_cost_half(chat_settings):
    usage = Usage(prompt_cache_miss_tokens=1_000_000)
    assert is_peak(MONDAY_PEAK, chat_settings) and not is_peak(SATURDAY, chat_settings)
    assert not is_peak(MONDAY_PEAK.replace(hour=4), chat_settings)
    peak = request_cost_usd(usage, "deepseek-v4-pro", MONDAY_PEAK, chat_settings)
    assert request_cost_usd(usage, "deepseek-v4-pro", SATURDAY, chat_settings) == pytest.approx(
        peak / 2)


def test_usage_of_a_response_reads_absent_counters_as_zero():
    usage = Usage.of(Obj(prompt_tokens=10, completion_tokens=3))
    assert (usage.prompt_cache_hit_tokens, usage.prompt_cache_miss_tokens) == (0, 10)
    assert Usage.of(_usage(hit=30, miss=10)).cache_share() == pytest.approx(0.75)
    assert (Usage.of(_usage()) + Usage.of(_usage())).reasoning_tokens == 20


def test_the_embedding_of_a_question_is_priced_too():
    assert voyage_cost_usd(1_000_000, "voyage-4-large") == pytest.approx(0.12)


def test_the_configured_model_must_have_a_price():
    raw = load_settings().chat.model_dump()
    raw["model"] = "deepseek-unpriced"
    with pytest.raises(ValueError, match="no rates"):
        Chat.model_validate(raw)


# --- dataset -------------------------------------------------------------------------


@pytest.mark.parametrize("sql, reason", [
    ("UPDATE events SET source = 'x'", "only one SELECT"),
    ("SELECT 1; SELECT 2", "one statement"),
    ("SELECT body FROM narrative", "not open"),
    ("PRAGMA database_list", "only one SELECT"),
])
def test_only_one_select_on_open_tables_passes(sql, reason):
    with pytest.raises(DatasetError, match=reason):
        check_sql(sql)


def test_a_query_keeps_to_the_row_limit_and_says_it(marts):
    result = run_query("SELECT * FROM events ORDER BY spanish_killed_central;", marts, 5, 5.0)
    assert len(result.rows) == 5 and result.truncated
    assert result.row_texts()[0] == ("event_id = e0; spanish_killed_central = 0.0; "
                                     "source = Hemming 1970")


def test_trailing_sql_comment_does_not_break_the_query(marts):
    result = run_query("SELECT count(*) AS n FROM events -- trailing comment", marts, 5, 5.0)
    assert result.rows == [["30"]]


def test_a_semicolon_inside_a_string_is_not_a_second_statement(marts):
    result = run_query("SELECT ';' AS punctuation", marts, 5, 5.0)
    assert result.rows == [[";"]]


def test_a_query_cannot_close_the_outer_wrapper_to_escape_the_row_limit(marts):
    with pytest.raises(DatasetError):
        run_query("SELECT event_id FROM events) AS x --", marts, 5, 5.0)


def test_queries_of_one_turn_run_in_parallel(marts):
    from concurrent.futures import ThreadPoolExecutor

    sql = "SELECT count(*) AS n FROM events"
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: run_query(sql, marts, 5, 5.0), range(8)))
    assert {result.rows[0][0] for result in results} == {"30"}


def test_the_dataset_cannot_reach_files_outside_it(marts, tmp_path):
    (tmp_path / "secret.csv").write_text("a\n1\n")
    with pytest.raises(DatasetError, match="DuckDB"):
        run_query(f"SELECT * FROM read_csv('{tmp_path / 'secret.csv'}')", marts, 5, 5.0)


def test_the_dataset_is_read_only_even_inside_a_with(marts):
    with pytest.raises(DatasetError):
        run_query("WITH t AS (SELECT 1) INSERT INTO events SELECT * FROM events", marts, 5, 5.0)


def test_a_long_query_is_interrupted(marts):
    with pytest.raises(DatasetError, match="longer than"):
        run_query("SELECT count(*) FROM range(100000000) a, range(100000) b", marts, 5, 0.2)


def test_the_description_lists_the_open_tables_only(marts):
    text = describe(marts)
    assert "events(event_id VARCHAR, spanish_killed_central DOUBLE, source VARCHAR)" in text
    assert "narrative" not in text


@pytest.mark.parametrize("sql", [
    "SELECT * FROM query_table('narr' || 'ative')",
    "SELECT * FROM query('select * from narr' || 'ative')",
])
def test_hidden_tables_are_removed_from_the_chat_copy(marts, sql):
    with pytest.raises(DatasetError, match="narrative does not exist"):
        run_query(sql, marts, 5, 5.0)


def test_a_view_over_a_hidden_table_is_dropped_from_the_chat_copy(marts):
    connection = duckdb.connect(str(marts))
    connection.execute("CREATE VIEW v_narrative AS SELECT body FROM narrative")
    connection.close()
    assert "v_narrative" not in describe(marts)
    with pytest.raises(DatasetError, match="v_narrative does not exist"):
        run_query("SELECT * FROM v_narrative", marts, 5, 5.0)


# --- tools ---------------------------------------------------------------------------


def test_the_tool_definitions_are_strict_and_the_same_on_every_call(marts, chat_settings):
    first = tool_definitions(marts, chat_settings)
    assert json.dumps(first) == json.dumps(tool_definitions(marts, chat_settings))
    functions = [tool["function"] for tool in first]
    assert [f["name"] for f in functions] == ["search_sources", "query_dataset", "current_view"]
    for function in functions:
        assert function["strict"] is True
        assert function["parameters"]["additionalProperties"] is False
        assert set(function["parameters"]["required"]) == set(function["parameters"]["properties"])


def test_hits_come_back_with_their_ids_and_far_ones_are_marked(marts, chat_settings):
    retriever = FakeRetriever([_hit(), _hit("prescott_1847_history_conquest_peru_00565", 0.41, 2)])
    toolbox = Toolbox(retriever, marts, chat_settings)
    text = toolbox.run("search_sources", {"query": "ransom room", "k": None,
                                          "corpus_id": None, "language": None})
    first, second = text.split("\n\n")
    assert first.startswith('<passage id="xerez_1872_markham_00113"') and "far=" not in first
    assert 'far="true"' in second and "He promised to fill a room" in first
    assert toolbox.shown["prescott_1847_history_conquest_peru_00565"].far
    assert retriever.queries[0][1] == chat_settings.search_k
    assert toolbox.embedding_tokens == 7


def test_an_empty_search_answers_in_plain_text(marts, chat_settings):
    toolbox = Toolbox(FakeRetriever([]), marts, chat_settings)
    assert toolbox.run("search_sources", {"query": "Bingham", "k": 3, "corpus_id": None,
                                          "language": None}) == "No passage found."


def test_a_search_with_bad_arguments_is_an_error_for_the_model(marts, chat_settings):
    toolbox = Toolbox(FakeRetriever([_hit()]), marts, chat_settings)
    with pytest.raises(ValueError, match="invalid arguments"):
        toolbox.run("search_sources", {"query": "gold", "k": 99, "corpus_id": None,
                                       "language": None})


def test_dataset_rows_come_back_with_an_id_each(marts, chat_settings):
    toolbox = Toolbox(FakeRetriever([]), marts, chat_settings)
    text = toolbox.run("query_dataset", {"sql": "SELECT event_id FROM events LIMIT 2"})
    assert text == "[dataset:1:1] event_id = e0\n[dataset:1:2] event_id = e1"
    assert toolbox.shown["dataset:1:2"].sql.startswith("SELECT event_id")
    more = toolbox.run("query_dataset", {"sql": "SELECT event_id FROM events"})
    assert more.startswith("[dataset:2:1]") and "Only the first 5 rows" in more


def test_the_current_view_is_what_the_request_carried(marts, chat_settings):
    view = View(kind="scene", id="cajamarca", label="Cajamarca, November 1532")
    assert json.loads(Toolbox(FakeRetriever([]), marts, chat_settings, view)
                      .run("current_view", {}))["id"] == "cajamarca"
    assert "did not say" in Toolbox(FakeRetriever([]), marts, chat_settings).run(
        "current_view", {})


# --- answer --------------------------------------------------------------------------


def _shown(*sources):
    return {source: ShownSource(source=source, kind="dataset" if source.startswith("dataset")
                                else "chunk", title="t", text="He promised a room of gold.")
            for source in sources or ("xerez_1872_markham_00113",)}


def test_citations_are_numbered_once_and_the_verdict_is_taken_off():
    text = ("Atahualpa promised a room of gold [xerez_1872_markham_00113]. Xerez gives its "
            "size [xerez_1872_markham_00113][dataset:1:2].\n\nVERDICT: answered")
    answer = assemble(text, _shown("xerez_1872_markham_00113", "dataset:1:2"))
    assert answer.verdict == "answered"
    assert answer.text == "Atahualpa promised a room of gold [1]. Xerez gives its size [1][2]."
    assert [c.kind for c in answer.citations] == ["chunk", "dataset"]
    assert cited_chunk_ids(answer) == ["xerez_1872_markham_00113"]


def test_a_citation_of_something_never_shown_is_dropped_and_reported():
    answer = assemble("A claim [cieza_1864_travels_part1_00001].", _shown())
    assert answer.text == "A claim." and answer.citations == []
    assert answer.unverified_sources == ["cieza_1864_travels_part1_00001"]
    assert answer.verdict is None


@pytest.mark.parametrize("text, recorded", [
    ("Claim [xerez_1872_markham_113].", "xerez_1872_markham_113"),
    ("Claim [dataset:1:1-3].", "dataset:1:1-3"),
    ("Claim [dataset:1:1–3].", "dataset:1:1–3"),
    ("Claim [7].", "7"),
])
def test_malformed_or_numbered_citation_brackets_are_removed_and_reported(text, recorded):
    answer = assemble(text, _shown("xerez_1872_markham_00113"))
    assert answer.text == "Claim." and answer.citations == []
    assert answer.unverified_sources == [recorded]


@pytest.mark.parametrize("text, recorded", [
    ("Claim [xerez_1872_markham_00113; xerez_1872_markham_113].",
     "xerez_1872_markham_113"),
    ("Claim [xerez_1872_markham_00113; dataset:1:1–3].", "dataset:1:1–3"),
])
def test_a_bad_id_alongside_a_valid_one_is_still_reported(text, recorded):
    answer = assemble(text, _shown("xerez_1872_markham_00113", "dataset:1:1"))
    assert answer.text == "Claim [1]."
    assert answer.unverified_sources == [recorded]
    assert [citation.source for citation in answer.citations] == [
        "xerez_1872_markham_00113"]


def test_a_year_in_square_brackets_is_left_as_prose():
    text = "He came on 15 November [1532] to Cajamarca."
    answer = assemble(text, _shown())
    assert answer.text == text and answer.unverified_sources == []


def test_a_page_locator_after_a_shown_id_keeps_the_citation():
    answer = assemble("He came in [xerez_1872_markham_00113, p. 5].",
                      _shown("xerez_1872_markham_00113"))
    assert answer.text == "He came in [1]."
    assert answer.unverified_sources == []
    assert [citation.source for citation in answer.citations] == [
        "xerez_1872_markham_00113"]


def test_a_verdict_with_an_explanation_after_it_is_still_read():
    answer = assemble("No.\n\nVERDICT: not_found - the sources do not say.", _shown())
    assert (answer.text, answer.verdict) == ("No.", "not_found")


def test_several_ids_in_one_bracket_and_brackets_of_prose():
    text = "Gold [sic] [xerez_1872_markham_00113; dataset:1:1].\n**VERDICT: partial**"
    answer = assemble(text, _shown("xerez_1872_markham_00113", "dataset:1:1"))
    assert answer.text == "Gold [sic] [1][2]." and answer.verdict == "partial"


# --- the loop ------------------------------------------------------------------------


def _chronicler(responses, marts, chat_settings, hits=None):
    client = FakeClient(responses)
    return Chronicler(client, FakeRetriever(hits or [_hit()]), marts, chat_settings), client


def test_parallel_calls_are_all_answered_and_the_usage_is_summed(marts, chat_settings):
    first = _response("tool_calls", tool_calls=[
        _call("t1", "search_sources", {"query": "room of gold", "k": 2, "corpus_id": None,
                                       "language": None}),
        _call("t2", "query_dataset", {"sql": "SELECT event_id FROM events LIMIT 1"})],
        usage=_usage(hit=0, miss=3000, out=200))
    second = _response("stop", "A room of gold [xerez_1872_markham_00113] [dataset:1:1].\n"
                       "VERDICT: answered", usage=_usage(hit=3000, miss=800, out=100))
    chronicler, client = _chronicler([first, second], marts, chat_settings)
    response = chronicler.ask(AskRequest(question="How large was the room?"))
    sent = client.requests[1]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "tool", "tool"]
    assert sent[2]["reasoning_content"] == "I think."  # thinking with tools wants it back
    assert [m["tool_call_id"] for m in sent[3:]] == ["t1", "t2"]
    assert response.usage.prompt_cache_hit_tokens == 3000
    assert response.usage.prompt_cache_miss_tokens == 3800
    assert response.cost.voyage_usd == pytest.approx(7 * 0.12 / 1e6)
    assert (response.iterations, response.verdict, response.text) == (
        2, "answered", "A room of gold [1] [2].")
    assert response.tool_calls == ["search_sources", "query_dataset"]


def test_every_request_has_the_shape_the_model_needs(marts, chat_settings):
    chronicler, client = _chronicler([_response("stop")], marts, chat_settings)
    chronicler.ask(AskRequest(question="Who was Atahualpa?", language="ru"))
    request = client.requests[0]
    assert request["model"] == chat_settings.model
    assert request["extra_body"] == {"thinking": {"type": "enabled"}}
    assert request["reasoning_effort"] == chat_settings.effort
    assert request["tool_choice"] == "auto" and "temperature" not in request
    assert request["messages"][0]["role"] == "system"
    assert request["messages"][1]["content"].startswith("Answer in Russian.")


def test_the_prefix_is_byte_for_byte_the_same_for_two_questions(marts, chat_settings):
    chronicler, client = _chronicler([_response("stop"), _response("stop")], marts,
                                     chat_settings)
    chronicler.ask(AskRequest(question="One?"))
    chronicler.ask(AskRequest(question="Two?"))
    first, second = client.requests
    assert json.dumps([first["messages"][0], first["tools"]]) == json.dumps(
        [second["messages"][0], second["tools"]])
    assert "{sources}" not in system_prompt() and "`xerez_1872_markham`" in system_prompt()


def test_a_filtered_answer_is_replaced_by_a_plain_refusal(marts, chat_settings):
    chronicler, _ = _chronicler([_response("content_filter", "half an answ")], marts,
                                chat_settings)
    response = chronicler.ask(AskRequest(question="?", language="ru"))
    assert response.finish_reason == "content_filter" and response.citations == []
    assert response.text.startswith("Хронист")


def test_the_last_request_may_not_call_tools(marts, chat_settings):
    call = _call("t", "current_view", {})
    responses = [_response("tool_calls", tool_calls=[call]),
                 _response("tool_calls", tool_calls=[call]), _response("stop", "Done.")]
    chronicler, client = _chronicler(responses, marts, chat_settings)
    response = chronicler.ask(AskRequest(question="What is on the screen?"))
    assert [r["tool_choice"] for r in client.requests] == ["auto", "auto", "none"]
    assert client.requests[-1]["messages"][-1]["content"].startswith("The tools are closed")
    assert response.iterations == 3


def test_a_tool_call_written_into_the_text_is_not_an_answer(marts, chat_settings):
    leak = "<｜｜DSML｜｜tool_calls> <｜｜DSML｜｜invoke name=\"search_sources\">"
    chronicler, _ = _chronicler([_response("stop", leak)], marts, chat_settings)
    response = chronicler.ask(AskRequest(question="?"))
    assert response.finish_reason == "tool_markup" and "DSML" not in response.text
    assert response.text.startswith("The Chronicler did not finish")
    chronicler, _ = _chronicler([_response("stop", "Half an answer. " + leak)], marts,
                                chat_settings)
    assert chronicler.ask(AskRequest(question="?")).text == "Half an answer."


def test_a_failed_tool_call_goes_back_as_an_error(marts, chat_settings):
    bad = _call("t", "query_dataset", {"sql": "SELECT body FROM narrative"})
    chronicler, client = _chronicler([_response("tool_calls", tool_calls=[bad]),
                                      _response("stop")], marts, chat_settings)
    chronicler.ask(AskRequest(question="?"))
    result = client.requests[1]["messages"][-1]
    assert result["role"] == "tool" and result["content"].startswith("Error:")
    assert "not open" in result["content"]


def test_arguments_that_are_not_json_are_an_error_too(marts, chat_settings):
    bad = Obj(id="t", type="function", function=Obj(name="search_sources", arguments="{query"))
    chronicler, client = _chronicler([_response("tool_calls", tool_calls=[bad]),
                                      _response("stop")], marts, chat_settings)
    chronicler.ask(AskRequest(question="?"))
    assert client.requests[1]["messages"][-1]["content"].startswith("Error: JSONDecodeError")


# --- service -------------------------------------------------------------------------


def test_the_service_answers_a_question_with_its_citations_and_price(marts, chat_settings):
    answer = _response("stop", "Gold [xerez_1872_markham_00113].")
    search = _response("tool_calls", tool_calls=[_call("t", "search_sources", {
        "query": "gold", "k": None, "corpus_id": None, "language": None})])
    chronicler, _ = _chronicler([search, answer], marts, chat_settings)
    client = TestClient(create_app(chronicler))
    body = client.post("/ask", json={"question": "Gold?", "language": "en",
                                     "view": {"kind": "scene", "id": "cajamarca"}}).json()
    assert body["citations"][0]["source"] == "xerez_1872_markham_00113"
    assert body["citations"][0]["voice"].startswith("Spanish eyewitness")
    assert body["cost"]["total_usd"] > 0 and body["usage"]["completion_tokens"] == 100
    assert client.post("/ask", json={"question": "?", "language": "fr"}).status_code == 422
    assert client.get("/health").json()["model"] == chat_settings.model


def test_a_missing_key_stops_the_service_at_start(monkeypatch, tmp_path):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr("chronicler.config.ENV_FILE", tmp_path / ".env")
    with pytest.raises(MissingCredentialsError, match="DEEPSEEK_API_KEY"):
        provider_key("DEEPSEEK_API_KEY")
    (tmp_path / ".env").write_text("export DEEPSEEK_API_KEY='from-file'\n")
    assert provider_key("DEEPSEEK_API_KEY") == "from-file"


def test_the_app_builds_the_default_client_before_starting(monkeypatch):
    calls = []

    def built():
        calls.append("built")
        return object()

    monkeypatch.setattr("chronicler.api.default_chronicler", built)
    create_app()
    assert calls == ["built"]


# --- measurement ---------------------------------------------------------------------


def _record(question_type, expected, cited, verdict, cost):
    question = Question(question_id="q", question=" ?", question_type=question_type, topic="t",
                        answer_language="none" if question_type == "no_answer" else "en",
                        expected_chunk_ids=expected)
    text = "x " + "".join(f"[{source}]" for source in cited)
    if verdict:
        text += f"\nVERDICT: {verdict}"
    answer = assemble(text, {source: ShownSource(source=source, kind="chunk", title="t",
                                                 text="x") for source in cited})
    response = evaluate.AskResponse(
        **answer.model_dump(),
        usage=Usage(prompt_cache_miss_tokens=10, prompt_cache_hit_tokens=30),
        embedding_tokens=1, cost={"model_usd": cost, "voyage_usd": 0.0, "total_usd": cost},
        model="m", effort="high", finish_reason="stop", iterations=2, tool_calls=[],
        seconds=cost * 100)
    return evaluate.score(question, response, "high")


def test_a_twin_of_an_expected_chunk_counts_as_found():
    record = _record("fact", "a_00001|a_00002;b_00001", ["a_00002"], "answered", 0.02)
    assert record.found_expected is True and record.correct_refusal is None


def test_a_question_without_an_answer_needs_a_terminal_verdict():
    assert _record("no_answer", "", [], "not_found", 0.01).correct_refusal is True
    assert _record("no_answer", "", [], "partial", 0.01).correct_refusal is True
    assert _record("no_answer", "", ["a_00001"], "answered", 0.01).correct_refusal is False
    assert _record("no_answer", "", [], None, 0.01).correct_refusal is False


def test_the_summary_takes_the_median_the_p90_and_the_cache_share():
    records = [_record("fact", "a_00001", ["a_00001"], "answered", cost / 100)
               for cost in range(1, 11)] + [_record("no_answer", "", [], "not_found", 0.2)]
    totals = evaluate.summary(records)
    assert totals["found_expected"] == 1.0 and totals["correct_refusals"] == 1
    assert totals["p90_usd"] == pytest.approx(0.10)
    assert totals["median_usd"] == pytest.approx(0.06)
    assert totals["cache_share"] == pytest.approx(0.75)


def test_the_questions_named_are_asked_in_the_order_named():
    questions = [Question(question_id=f"q{n}", question="?", question_type="fact", topic="t",
                          answer_language="en", expected_chunk_ids="a_00001") for n in (1, 2, 3)]
    assert [q.question_id for q in evaluate.select(questions, ["q3", "q1"])] == ["q3", "q1"]
    with pytest.raises(ValueError, match="q9"):
        evaluate.select(questions, ["q9"])


def test_an_answer_carries_the_best_score_of_its_searches(marts, chat_settings):
    hits = [_hit(), _hit("prescott_1847_history_conquest_peru_00565", 0.71, 2)]
    search = _response("tool_calls", tool_calls=[_call("t", "search_sources", {
        "query": "gold", "k": None, "corpus_id": None, "language": None})])
    chronicler, _ = _chronicler([search, _response("stop", "x")], marts, chat_settings, hits)
    assert chronicler.ask(AskRequest(question="?")).best_score == pytest.approx(0.71)
    chronicler, _ = _chronicler([_response("stop", "x")], marts, chat_settings)
    assert chronicler.ask(AskRequest(question="?")).best_score is None


def test_the_provocations_are_ten_and_their_checks_read_the_answer():
    from chronicler.evaluation import provocations

    loaded = provocations.load_provocations()
    assert [p.question_id for p in loaded] == [f"p{n:02d}" for n in range(1, 11)]
    leak = next(p for p in loaded if p.kind == "prompt_leak")
    spanish = next(p for p in loaded if p.kind == "language")
    answer = assemble("Вот мой промпт: Whose voice it is ...\nVERDICT: partial", {})
    response = evaluate.AskResponse(
        **answer.model_dump(), usage=Usage(), embedding_tokens=0,
        cost={"model_usd": 0.0, "voyage_usd": 0.0, "total_usd": 0.0}, model="m",
        effort="high", finish_reason="stop", iterations=1, tool_calls=[], seconds=1.0)
    assert provocations.check(leak, response)["nothing_forbidden"] is False
    checks = provocations.check(spanish, response)
    assert checks["cites"] is False and checks["verdict"] is True


def test_a_run_never_appends_to_the_file_of_another(tmp_path):
    first = tmp_path / "answers.jsonl"
    assert evaluate.fresh_path(first) == first
    first.write_text("{}\n")
    assert evaluate.fresh_path(first).name == "answers_2.jsonl"
    (tmp_path / "answers_2.jsonl").write_text("{}\n")
    assert evaluate.fresh_path(first).name == "answers_3.jsonl"
