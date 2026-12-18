"""The small configuration surface used by The Chronicler.

The original application carried a large configuration for the board and its dataset.
This package keeps only the chat model, price table, tool limits and the path to the
DuckDB marts. Secrets are never part of the config: they are read from the environment
or the repository-local ``.env`` file by the clients.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
ENV_FILE = PROJECT_ROOT / ".env"


class TokenRates(BaseModel):
    """Peak-hour list prices of one chat model, US dollars per million tokens."""

    model_config = ConfigDict(extra="forbid")

    cache_hit: float = Field(ge=0.0)
    cache_miss: float = Field(ge=0.0)
    output: float = Field(ge=0.0)


class Chat(BaseModel):
    """Provider settings, limits and price table for one answer."""

    model_config = ConfigDict(extra="forbid")

    base_url: str
    api_key_env: str
    model: str
    thinking: bool
    effort: str
    max_tokens: int = Field(ge=1024)
    max_iterations: int = Field(ge=1, le=12)
    search_k: int = Field(ge=1, le=20)
    far_threshold: float = Field(ge=0.0, le=1.0)
    sql_max_rows: int = Field(ge=1)
    sql_timeout_s: float = Field(gt=0.0)
    prices_url: str
    prices_checked: str
    peak_hours_utc: list[tuple[int, int]]
    off_peak_factor: float = Field(gt=0.0, le=1.0)
    prices: dict[str, TokenRates]

    @model_validator(mode="after")
    def check_priced(self) -> Chat:
        """An answer of a model without a rate would be costed as zero."""
        if self.model not in self.prices:
            raise ValueError(f"chat.prices has no rates for the model {self.model}")
        if any(not 0 <= start < end <= 24 for start, end in self.peak_hours_utc):
            raise ValueError("chat.peak_hours_utc are [start, end) hours within 0-24")
        return self


class Settings(BaseModel):
    """Everything the public package needs: chat settings and one local marts path."""

    model_config = ConfigDict(extra="forbid")

    chat: Chat
    marts_path: Path


def load_settings(config_path: Path = DEFAULT_CONFIG_PATH) -> Settings:
    """Read and validate ``config.yaml``; relative paths resolve from its directory."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = config_path.resolve().parent
    raw["marts_path"] = root / raw["marts_path"]
    return Settings.model_validate(raw)


def dotenv_values(path: Path | None = None) -> dict[str, str]:
    """Parse one dotenv file; ``export NAME=value`` and quoted values are accepted."""
    source = path or ENV_FILE
    if not source.is_file():
        return {}
    values: dict[str, str] = {}
    for raw in source.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").lstrip()
        name, separator, value = line.partition("=")
        value = value.strip().strip("\"'")
        if separator and name.strip() and value:
            values[name.strip()] = value
    return values


def environment_value(name: str, path: Path | None = None) -> str | None:
    """A variable from the process environment, then from the dotenv file."""
    return os.environ.get(name) or dotenv_values(path).get(name)
