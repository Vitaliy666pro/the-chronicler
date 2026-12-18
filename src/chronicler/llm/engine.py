"""The loop of one question: the model asks for tools, the tools answer, the model answers.

The provider is DeepSeek, in its OpenAI-compatible format (decision of 10.10.2026). The
loop is our own: each question needs its own ledger of the sources shown (to check every
citation), the usage of each request with the hour it was sent (DeepSeek halves its
prices off peak), ``finish_reason`` read before the text (a filtered answer has none),
and a last request with tools off when the iterations run out. With the loop in one
function the service runs in the tests on a fake client, without the network.

Thinking mode with tools wants the ``reasoning_content`` of every earlier turn sent back
in full, or the next request is a 400; the assistant turns are therefore appended whole.
The prefix - system prompt, then the tools - never changes, so DeepSeek's automatic
context cache serves it from the second question on.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from chronicler.llm.answer import Answer, assemble
from chronicler.llm.pricing import Usage, request_cost_usd, voyage_cost_usd
from chronicler.llm.prompt import system_prompt
from chronicler.tools.sources import Retriever, Toolbox, View, tool_definitions
from chronicler.config import Chat

LANGUAGES = {"en": "English", "ru": "Russian"}
FILTERED_TEXT = {
    "en": "The Chronicler cannot answer this question.",
    "ru": "Хронист не может ответить на этот вопрос.",
}
UNFINISHED_TEXT = {
    "en": "The Chronicler did not finish this answer. Try asking a narrower question.",
    "ru": "Хронист не закончил ответ. Попробуйте задать вопрос поуже.",
}
# When the tools are off, DeepSeek can still try to call one and write the call as its
# internal markup into the text; nothing from the first piece of markup on is an answer.
TOOL_MARKUP = re.compile(r"<[｜|]+\s*DSML")
# Said before the last request: without it the model, still wanting to search, writes
# the call it cannot make into the answer instead of answering.
LAST_TURN = {"role": "system", "content": (
    "The tools are closed for this question. Answer now from what they returned, with "
    "the same rules: citations, the verdict line; if it is not enough, say what is missing.")}


class AskRequest(BaseModel):
    """A question of a reader."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    language: Literal["en", "ru"] = "en"
    view: View | None = None


class Cost(BaseModel):
    """List price of one answer, US dollars."""

    model_config = ConfigDict(extra="forbid")

    model_usd: float
    voyage_usd: float
    total_usd: float


class AskResponse(Answer):
    """An answer with what it cost and how it was reached."""

    usage: Usage
    embedding_tokens: int
    cost: Cost
    model: str
    effort: str
    finish_reason: str | None
    iterations: int
    tool_calls: list[str]
    best_score: float | None = None
    seconds: float


class Turn(BaseModel):
    """One request of the loop: its usage, its model and when it was sent."""

    model_config = ConfigDict(extra="forbid")

    usage: Usage
    model: str
    sent_at: dt.datetime


class Chronicler:
    """The service behind ``POST /ask``: one client, one retriever, one dataset."""

    def __init__(self, client, retriever: Retriever, marts_path: Path, settings: Chat) -> None:
        self.client = client
        self.retriever = retriever
        self.marts_path = marts_path
        self.settings = settings
        self.tools = tool_definitions(marts_path, settings)
        self.system = {"role": "system", "content": system_prompt()}

    def ask(self, request: AskRequest) -> AskResponse:
        """Answer one question: request, run the tools it asks for, repeat, answer."""
        started = time.monotonic()
        toolbox = Toolbox(self.retriever, self.marts_path, self.settings, request.view)
        messages: list[dict] = [self.system, {"role": "user", "content": _question(request)}]
        turns: list[Turn] = []
        for iteration in range(1, self.settings.max_iterations + 1):
            if iteration == self.settings.max_iterations:
                messages.append(LAST_TURN)
            sent_at = dt.datetime.now(dt.timezone.utc)
            response = self._create(messages, tools_on=iteration < self.settings.max_iterations)
            turns.append(Turn(usage=Usage.of(response.usage), model=str(response.model),
                              sent_at=sent_at))
            choice = response.choices[0]
            if choice.finish_reason != "tool_calls" or not choice.message.tool_calls:
                break
            messages.append(_assistant_turn(choice.message))
            messages.extend(_run_tools(toolbox, choice.message.tool_calls))
        return self._respond(request, choice, toolbox, turns, time.monotonic() - started)

    def _create(self, messages: list[dict], tools_on: bool):
        """One request; the last one of a question has the tools switched off."""
        thinking = {"thinking": {"type": "enabled" if self.settings.thinking else "disabled"}}
        effort = {"reasoning_effort": self.settings.effort} if self.settings.thinking else {}
        return self.client.chat.completions.create(
            model=self.settings.model, messages=messages, tools=self.tools,
            tool_choice="auto" if tools_on else "none", max_tokens=self.settings.max_tokens,
            extra_body=thinking, **effort)

    def _respond(self, request: AskRequest, choice, toolbox: Toolbox, turns: list[Turn],
                 seconds: float) -> AskResponse:
        """The answer, or the filtered one, with the usage and the price of every turn."""
        text, finish_reason = _answer_text(choice)
        if finish_reason in ("content_filter", "tool_markup") and not text:
            fallback = FILTERED_TEXT if finish_reason == "content_filter" else UNFINISHED_TEXT
            answer = Answer(text=fallback[request.language], citations=[], verdict=None,
                            unverified_sources=[])
        else:
            answer = assemble(text, toolbox.shown)
        usage = sum((turn.usage for turn in turns), Usage())
        model_usd = sum(request_cost_usd(turn.usage, turn.model, turn.sent_at, self.settings)
                        for turn in turns)
        voyage = voyage_cost_usd(toolbox.embedding_tokens, self.retriever.embedding_model)
        return AskResponse(
            **answer.model_dump(), usage=usage, embedding_tokens=toolbox.embedding_tokens,
            cost=Cost(model_usd=model_usd, voyage_usd=voyage, total_usd=model_usd + voyage),
            model=turns[-1].model, effort=self.settings.effort if self.settings.thinking
            else "off", finish_reason=finish_reason, iterations=len(turns),
            tool_calls=toolbox.calls, best_score=_best_score(toolbox), seconds=round(seconds, 2))


def _answer_text(choice) -> tuple[str, str | None]:
    """The text of the last response and why it ended; tool markup is cut off it."""
    if choice.finish_reason == "content_filter":
        return "", "content_filter"
    text = choice.message.content or ""
    leak = TOOL_MARKUP.search(text)
    if leak is None:
        return text, choice.finish_reason
    return text[:leak.start()].strip(), "tool_markup"


def _best_score(toolbox: Toolbox) -> float | None:
    """The cosine of the closest passage any search of the question found: how near the
    sources came, the number the threshold of D19 is set against."""
    scores = [record.score for record in toolbox.shown.values()
              if record.kind == "chunk" and record.score is not None]
    return max(scores, default=None)


def _question(request: AskRequest) -> str:
    """The user turn: the language the answer must be in, then the question itself."""
    return (f"Answer in {LANGUAGES[request.language]}.\n\n"
            f"Question of the reader:\n{request.question}")


def _assistant_turn(message) -> dict:
    """An assistant turn as it goes back: text, tool calls and the reasoning, all of it."""
    turn = {"role": "assistant", "content": message.content or "",
            "tool_calls": [call.model_dump(exclude_none=True) for call in message.tool_calls]}
    reasoning = getattr(message, "reasoning_content", None)
    if reasoning is not None:
        turn["reasoning_content"] = reasoning
    return turn


def _run_tools(toolbox: Toolbox, calls) -> list[dict]:
    """Every tool call of a turn, run in parallel, all answered before the next request.

    The OpenAI format has no error flag on a tool message, so a failed call answers with
    a text that starts with ``Error``: the model reads it and can correct the call.
    """
    with ThreadPoolExecutor(max_workers=max(len(calls), 1)) as pool:
        return list(pool.map(lambda call: _result(toolbox, call), calls))


def _result(toolbox: Toolbox, call) -> dict:
    """The tool message of one call."""
    try:
        content = toolbox.run(call.function.name, json.loads(call.function.arguments or "{}"))
    except Exception as error:  # every failure is the model's to see and to fix
        content = f"Error: {type(error).__name__}: {error}"
    return {"role": "tool", "tool_call_id": call.id, "content": content}
