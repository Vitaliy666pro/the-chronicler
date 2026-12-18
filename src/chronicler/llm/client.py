"""Build the real Chronicler from the environment, without a web session layer.

Only an API key and the configured model client are set up here. Authentication,
cookies, rate limits and daily budgets belong to a deployment, not to this library.
"""

from __future__ import annotations

import os
from functools import lru_cache

import openai

from chronicler.config import load_settings
from chronicler.llm.engine import Chronicler
from chronicler.retrieval.embed import ENV_FILE
from chronicler.retrieval.retriever import default_retriever


class MissingCredentialsError(RuntimeError):
    """The key of the chat provider is missing or refused."""


def provider_key(name: str) -> str:
    """The key from the environment or the root ``.env``; never from config or code."""
    key = os.environ.get(name) or _env_value(name)
    if not key:
        raise MissingCredentialsError(f"{name} is not set: export it or put it in {ENV_FILE}")
    return key


def _env_value(name: str) -> str | None:
    """``NAME=value`` of the root dotenv file, the way the Voyage key is read."""
    if not ENV_FILE.is_file():
        return None
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip().removeprefix("export ").strip() == name and value.strip():
            return value.strip().strip("\"'")
    return None


def check_access(client: openai.OpenAI) -> None:
    """Fail at start, not on the first reader: one free call to the models endpoint."""
    root = str(client.base_url).rstrip("/").removesuffix("/beta")
    try:
        client.with_options(base_url=root).models.list()
    except openai.AuthenticationError as error:
        raise MissingCredentialsError("the chat provider refused the key") from error


def build_chronicler(effort: str | None = None, model: str | None = None) -> Chronicler:
    """The service on the local index, marts and API, at configured or given effort."""
    settings = load_settings()
    update = {name: value for name, value in (("effort", effort), ("model", model)) if value}
    chat = settings.chat.model_validate({**settings.chat.model_dump(), **update})
    client = openai.OpenAI(
        api_key=provider_key(chat.api_key_env),
        base_url=chat.base_url,
        max_retries=2,
        timeout=300.0,
    )
    check_access(client)
    return Chronicler(client, default_retriever(), settings.marts_path, chat)


@lru_cache(maxsize=1)
def default_chronicler() -> Chronicler:
    """The service of ``chronicler serve``, built once per process."""
    return build_chronicler()
