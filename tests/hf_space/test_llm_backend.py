import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "hf_space"))
import llm_backend as lb

KEYS = {"visitor_token": "hf_visitor", "owner_token": "hf_owner", "vllm_api_key": "vllm_key"}


def select(**kwargs):
    args = {"on_space": True, "payer": "owner", "allowed_users": {"a-buch"}, "router": True, "username": "A-Buch", **KEYS}
    return lb.select_api_key(**(args | kwargs))


def test_owner_pays_only_for_allowed_users():
    assert select() == "hf_owner"  # username is compared case-insensitively
    with pytest.raises(lb.AccessError, match="not allowed"):
        select(username="stranger")
    with pytest.raises(lb.AccessError, match="sign in"):
        select(username=None)
    with pytest.raises(lb.AccessError, match="HF_TOKEN is not set"):
        select(owner_token=None)


def test_visitor_pays_with_own_token():
    assert select(payer="visitor", username="stranger") == "hf_visitor"
    with pytest.raises(lb.AccessError, match="sign in"):
        select(payer="visitor", visitor_token=None)


def test_own_vllm_servers_are_paid_by_owner():
    assert select(router=False, payer="visitor") == "vllm_key"
    with pytest.raises(lb.AccessError):
        select(router=False, payer="visitor", username="stranger")


def test_local_run_uses_env_token_without_access_check():
    assert select(on_space=False, username=None) == "hf_owner"
    assert select(on_space=False, payer="visitor", username=None, visitor_token=None) == "hf_owner"


def test_model_price_and_run_usage(monkeypatch):
    monkeypatch.setattr(lb, "router_prices", lambda: {("openai/gpt-oss-20b", "coreweave"): (0.03, 0.13)})
    assert lb.model_price("openai/gpt-oss-20b:coreweave") == (0.03, 0.13)
    assert lb.model_price("openai/gpt-oss-20b") is None  # no provider pinned

    usage = lb.Usage("openai/gpt-oss-20b:coreweave")
    usage.handler.usage_metadata = {"gpt-oss-20b": {"input_tokens": 1_000_000, "output_tokens": 500_000}}
    unknown = lb.Usage("google/gemma-4-31B-it")
    assert lb.run_usage([usage]) == {"input_tokens": 1_000_000, "output_tokens": 500_000, "est_cost_usd": 0.095}
    assert lb.run_usage([usage, unknown])["est_cost_usd"] is None
