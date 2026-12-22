#!/usr/bin/env python
"""LLM-extractor and LLM-as-a-judge of the web demo, with token counting and cost estimate per run.

Used by hf_space/app.py and hf_space/check_providers.py. The model parameters are the same as in
examples/extract_ci_impacts.py. The models are called via Hugging Face Inference Providers (router); the provider is
pinned with a suffix of the model name, e.g. "openai/gpt-oss-20b:coreweave" (see configs/config_space.yaml).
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
    """Token usage of one model during a run, filled by the LangChain callback handler of the model"""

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


class AccessError(Exception):
    """The visitor may not run the pipeline, the message is shown in the app"""


def select_api_key(
    on_space: bool,
    payer: str,
    allowed_users: set[str],
    router: bool,
    username: str | None,
    visitor_token: str | None,
    owner_token: str | None,
    vllm_api_key: str | None,
) -> str:
    """API key of the LLM endpoints after the access check, raises AccessError if the visitor may not run the pipeline.

    on_space: running on a Hugging Face Space (locally there is no access check and owner_token (env HF_TOKEN) is used)
    payer: "owner" (owner_token, only usernames in allowed_users) or "visitor" (visitor_token of the signed-in visitor)
    router: the LLMs are called via Hugging Face Inference Providers, else own vLLM servers (vllm_api_key, paid by the owner)
    """
    owner_pays = payer == "owner" or not router
    if on_space and owner_pays:
        if username is None:
            raise AccessError("Please sign in with Hugging Face first.")
        if username.lower() not in allowed_users:
            raise AccessError(f"Your account '{username}' is not allowed to run the pipeline. Ask the Space owner for access.")

    if not router:
        api_key = vllm_api_key
    elif owner_pays or not on_space:
        api_key = owner_token if owner_pays else (visitor_token or owner_token)
    else:
        api_key = visitor_token
    if not api_key:
        raise AccessError("The Space secret HF_TOKEN is not set." if owner_pays and on_space else "Please sign in with Hugging Face first.")
    return api_key


def build_models(api_key: str, extractor_model: str, extractor_base_url: str, judge_model: str | None, judge_base_url: str):
    """LLM-extractor (incl. LangGraph workflow), LLM-as-a-judge (None if judge_model is None) and their token usage"""
    from langchain_openai import ChatOpenAI

    import src.models.graph as lg
    import src.models.llm_extract as le
    import src.models.llm_judge as lj
    import src.models.prompts as pr
    from src.models.schemas import JUDGE_FIELD_SCHEMA
    from src.tools.ner import get_infrastructure_entities

    usages = [Usage(extractor_model)]
    llm = ChatOpenAI(
        model=extractor_model,
        base_url=extractor_base_url,
        api_key=api_key,
        temperature=0,  # reproducible; note: gpt-oss can then get stuck repeating its reasoning until max_tokens (OpenAI recommends 1.0)
        seed=42,
        timeout=300,
        max_tokens=8192,  # reasoning + answer; normal answers need ~2-3k tokens, a loop fails sooner and cheaper
        reasoning_effort="medium",  # gpt-oss: low | medium | high; "high" did not finish within 16384 tokens
        callbacks=[usages[0].handler],
    )
    llm_extract = le.LlmExtract(model=extractor_model, base_url=extractor_base_url, api_key=api_key, tools=[get_infrastructure_entities], llm=llm)
    lg.build_graph(llm_extract)

    llm_judge = None
    if judge_model:
        usages.append(Usage(judge_model))
        judge_llm = ChatOpenAI(
            model=judge_model,
            base_url=judge_base_url,
            api_key=api_key,
            temperature=0,
            seed=42,
            timeout=300,
            max_tokens=8000,  # reasoning + answer
            extra_body={"chat_template_kwargs": {"enable_thinking": True}},  # reasoning_binary
        )
        llm_judge = lj.LlmJudge(
            model=judge_model,
            base_url=judge_base_url,
            api_key=api_key,
            prompt=pr.judge_prompt,
            field_schema=JUDGE_FIELD_SCHEMA,
            extra_rules=pr.JUDGE_EXTRA_RULES,
            ner_fn=lambda text: get_infrastructure_entities.invoke({"text": text}) or [],
            batch_size=2,  # fewer records per call, more tokens per record for thinking
            llm=judge_llm,
        )
    return llm_extract, llm_judge, usages
