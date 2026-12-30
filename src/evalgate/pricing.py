"""Turn token counts into USD using a versioned, editable price table.

Prices are USD per million tokens, list rates as of December 2026 from the
Anthropic and OpenAI pricing pages. They will drift. Edit PRICES when a
provider changes a rate; evalgate does not fetch prices at runtime, because
a CI gate should not depend on a pricing website being up.

Unknown models raise. A silent $0 would make a cost gate pass by accident.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPrice:
    input_per_mtok: float
    output_per_mtok: float
    cache_read_per_mtok: float


# Keys are model ids as sent to the provider. Aliases point at the same row.
PRICES: dict[str, ModelPrice] = {
    # Offline demo. Small non-zero rates so cost scorers have something to check.
    "mock": ModelPrice(0.50, 1.50, 0.05),
    # Anthropic
    "claude-sonnet-5-6": ModelPrice(2.00, 10.00, 0.10),
    "claude-haiku-5-5": ModelPrice(0.10, 0.50, 0.01),
    "claude-sonnet-4-5-20250929": ModelPrice(3.00, 15.00, 0.30),
    "claude-sonnet-4-5": ModelPrice(3.00, 15.00, 0.30),
    "claude-haiku-4-5-20251001": ModelPrice(1.00, 5.00, 0.10),
    "claude-haiku-4-5": ModelPrice(1.00, 5.00, 0.10),
    # OpenAI (Standard short-context list rates)
    "gpt-6.2-sol": ModelPrice(2.00, 10.00, 0.10),
    "gpt-6-luna": ModelPrice(0.10, 0.50, 0.01),
    # Deprecated on the OpenAI platform; list rates still published.
    "gpt-4o-mini": ModelPrice(0.15, 0.60, 0.075),
}


class UnknownModelPrice(KeyError):
    """The model is not in PRICES, so cost cannot be computed."""


def cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
) -> float:
    """Bill uncached input, output, and cache reads at the model's list rates.

    Callers should pass uncached input tokens. Anthropic already reports
    `input_tokens` separately from `cache_read_input_tokens`. OpenAI's
    `prompt_tokens` includes cached tokens, so the OpenAI adapter subtracts
    them before calling this function.
    """
    try:
        price = PRICES[model]
    except KeyError as exc:
        raise UnknownModelPrice(
            f"no price for model {model!r}; add it to evalgate.pricing.PRICES"
        ) from exc
    million = 1_000_000
    return (
        input_tokens * price.input_per_mtok
        + output_tokens * price.output_per_mtok
        + cache_read_tokens * price.cache_read_per_mtok
    ) / million
