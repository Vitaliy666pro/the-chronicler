"""The price of one question: the tokens of every request of its loop and of its embeddings.

One question is several requests (the model asks for a search, reads it, asks for the
dataset, answers), and every request is billed in full: the whole prefix is sent again
each time, its cached part at the cache-hit rate. So the usage is summed over the
iterations, not read off the last response. The reasoning of thinking mode is billed
as output and is already inside ``completion_tokens``. DeepSeek halves its prices off
peak, so each request is priced at the hour it was sent.
"""

from __future__ import annotations

import datetime as dt

from pydantic import BaseModel, ConfigDict

from chronicler.config import Chat, TokenRates
from chronicler.retrieval.embed import PRICE_PER_MILLION_TOKENS

MILLION = 1_000_000


class Usage(BaseModel):
    """Tokens of one or more requests, split the way the price list splits them."""

    model_config = ConfigDict(extra="forbid")

    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0

    @classmethod
    def of(cls, usage: object) -> Usage:
        """The usage block of a response; the absent counters are zero.

        ``prompt_cache_hit_tokens`` and ``prompt_cache_miss_tokens`` are DeepSeek's own
        fields beside the OpenAI ones; the reasoning tokens are a part of the completion.
        """
        def count(owner: object, name: str) -> int:
            return int(getattr(owner, name, 0) or 0)

        hit = count(usage, "prompt_cache_hit_tokens")
        miss = count(usage, "prompt_cache_miss_tokens") or count(usage, "prompt_tokens") - hit
        return cls(prompt_cache_hit_tokens=hit, prompt_cache_miss_tokens=miss,
                   completion_tokens=count(usage, "completion_tokens"),
                   reasoning_tokens=count(getattr(usage, "completion_tokens_details", None),
                                          "reasoning_tokens"))

    def __add__(self, other: Usage) -> Usage:
        return Usage(**{name: getattr(self, name) + getattr(other, name)
                        for name in Usage.model_fields})

    def prompt_tokens(self) -> int:
        """Every input token, whatever the cache did with it."""
        return self.prompt_cache_hit_tokens + self.prompt_cache_miss_tokens

    def cache_share(self) -> float:
        """Share of the input tokens read from the cache: the saving the cache made."""
        total = self.prompt_tokens()
        return self.prompt_cache_hit_tokens / total if total else 0.0


def is_peak(moment: dt.datetime, settings: Chat) -> bool:
    """True in the peak hours of a weekday, UTC."""
    utc = moment.astimezone(dt.timezone.utc)
    return utc.weekday() < 5 and any(start <= utc.hour < end
                                     for start, end in settings.peak_hours_utc)


def model_cost_usd(usage: Usage, rates: TokenRates, factor: float = 1.0) -> float:
    """List price of the tokens at one model's rates, times the off-peak factor."""
    return factor * (usage.prompt_cache_hit_tokens * rates.cache_hit
                     + usage.prompt_cache_miss_tokens * rates.cache_miss
                     + usage.completion_tokens * rates.output) / MILLION


def request_cost_usd(usage: Usage, model: str, moment: dt.datetime, settings: Chat) -> float:
    """Price of one request at the rates of its model and the hour it was sent."""
    rates = settings.prices.get(model, settings.prices[settings.model])
    return model_cost_usd(usage, rates, 1.0 if is_peak(moment, settings)
                          else settings.off_peak_factor)


def voyage_cost_usd(tokens: int, model: str) -> float:
    """List price of the question embeddings, before the free allowance of Voyage."""
    return tokens * PRICE_PER_MILLION_TOKENS[model] / MILLION
