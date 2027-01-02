#!/usr/bin/env python
"""Token counting and cost estimate for LLMs called via Hugging Face Inference Providers.

Used by examples/extract_ci_impacts_providers.ipynb. The provider is the suffix of the model name,
e.g. "openai/gpt-oss-20b:parasail".
"""

__author__ = "Anna Buch, TU Berlin"
__email__ = "anna.buch@tu-berlin.de"

import json
import urllib.request
from dataclasses import dataclass, field
from functools import cache

ROUTER_MODELS_URL = "https://router.huggingface.co/v1/models"


@cache
def router_prices() -> dict:
    """{(model id, provider): (USD per 1M input tokens, USD per 1M output tokens)} of the HF router, {} if not reachable"""
    try:
        with urllib.request.urlopen(ROUTER_MODELS_URL, timeout=10) as response:
            models = json.load(response)["data"]
    except Exception:
        return {}
    prices = {}
    for model in models:
        for provider in model.get("providers", []):
            pricing = provider.get("pricing") or {}
            if pricing.get("input") is not None and pricing.get("output") is not None:
                prices[(model["id"], provider["provider"])] = (float(pricing["input"]), float(pricing["output"]))
    return prices


def model_price(model: str) -> tuple[float, float] | None:
    """Price (USD per 1M input / output tokens) of "<model id>:<provider>", None without provider suffix or if unknown"""
    if ":" not in model:
        return None
    model_id, provider = model.rsplit(":", 1)
    return router_prices().get((model_id, provider))


@dataclass
class Usage:
    """Token usage of one model during a run, filled by the LangChain callback handler: llm.callbacks = [usage.handler]"""

    model: str
    handler: object = field(default=None)

    def __post_init__(self):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self.handler = UsageMetadataCallbackHandler()

    @property
    def input_tokens(self) -> int:
        return sum(u.get("input_tokens", 0) for u in self.handler.usage_metadata.values())

    @property
    def output_tokens(self) -> int:
        return sum(u.get("output_tokens", 0) for u in self.handler.usage_metadata.values())

    @property
    def cost_usd(self) -> float | None:
        price = model_price(self.model)
        if price is None:
            return None
        return (self.input_tokens * price[0] + self.output_tokens * price[1]) / 1e6


def run_usage(usages: list[Usage]) -> dict:
    """Total tokens and estimated cost of a run (cost None if a price is unknown)"""
    costs = [u.cost_usd for u in usages]
    return {
        "input_tokens": sum(u.input_tokens for u in usages),
        "output_tokens": sum(u.output_tokens for u in usages),
        "est_cost_usd": round(sum(costs), 5) if costs and None not in costs else None,
    }
