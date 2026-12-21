#!/usr/bin/env python
"""Check Hugging Face Inference Providers for the web demo: runs the first paragraph of examples/example_input.txt
through the real pipeline step (LLM-extractor -> postprocessing -> LLM-as-a-judge) with each provider and reports
the records, judge verdicts, errors, tokens and estimated cost. Costs a few cents per provider.

Needs a token with the permission "Make calls to Inference Providers" in the environment variable HF_TOKEN.

usage (from the project root):
    HF_TOKEN=hf_... uv run python hf_space/check_providers.py              # providers of configs/config_space.yaml
    HF_TOKEN=hf_... uv run python hf_space/check_providers.py deepinfra groq   # other extractor providers
    HF_TOKEN=hf_... uv run python hf_space/check_providers.py deepinfra --judge-provider coreweave
"""

__author__ = "Anna Buch, TU Berlin"
__email__ = "anna.buch@tu-berlin.de"

import argparse
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "hf_space"))
os.environ.setdefault("CI_IMPACTS_CONFIG", str(PROJECT_ROOT / "configs" / "config_space.yaml"))

import llm_backend  # noqa: E402

import src.pipeline as pl  # noqa: E402
from src.settings import settings as s  # noqa: E402

TEXT = (PROJECT_ROOT / "examples" / "example_input.txt").read_text().split("\n\n")[0].strip()


def base_model(model: str) -> str:
    """Model id without the provider suffix, e.g. openai/gpt-oss-20b:coreweave -> openai/gpt-oss-20b"""
    return model.split(":")[0]


def provider(model: str) -> str | None:
    """Provider suffix of the model name, e.g. openai/gpt-oss-20b:coreweave -> coreweave"""
    return model.split(":")[1] if ":" in model else None


def check(provider: str, judge_provider: str, token: str) -> bool:
    extractor_model = f"{base_model(s.LLM_EXTRACTOR_MODEL)}:{provider}"
    judge_model = f"{base_model(s.JUDGE_MODEL)}:{judge_provider}"
    print(f"\n=== extractor {extractor_model} | judge {judge_model}")
    for model in (extractor_model, judge_model):
        price = llm_backend.model_price(model)
        print(f"  price {model}: " + (f"${price[0]} / ${price[1]} per 1M input / output tokens" if price else "unknown (provider does not serve the model?)"))

    llm_extract, llm_judge, usages = llm_backend.build_models(token, extractor_model, s.LLM_EXTRACTOR_BASE_URL, judge_model, s.JUDGE_BASE_URL)
    pipeline = pl.CiImpactPipeline(None, llm_extract, llm_judge, retry_wait=5, verbose=False)
    time0 = time.time()
    df = pipeline.extract_chunk(pl.prepare_chunk_text(TEXT), "Check 2026", 0)
    if df is not None:
        df, _ = pipeline.postprocessor.run(df)
    duration = time.time() - time0

    usage = llm_backend.run_usage(usages)
    cost = f"${usage['est_cost_usd']:.4f}" if usage["est_cost_usd"] is not None else "unknown"
    print(f"  duration {duration:.0f} s, {usage['input_tokens']:,} input + {usage['output_tokens']:,} output tokens, estimated cost {cost}")
    for error in pipeline.errors:
        print(f"  ! extractor error: {error['error'][:500]}")
    if llm_extract.empty_answers:
        print(f"  ! {len(llm_extract.empty_answers)} empty structured answer(s) of the extractor (provider does not enforce forced tool calls?):")
        for empty in llm_extract.empty_answers[:3]:
            print(f"    {empty['schema']}: {empty['content'][:150]!r}")
    if llm_judge.last_error:
        print(f"  ! judge error: {str(llm_judge.last_error)[:500]}")

    if df is None or df.empty:
        print("  -> FAILED: no records extracted (expected: B267 federal road, electricity grid, ...)")
        return False
    print(df[["infrastructure_type", "location", "damage", "societal_impact_type", "judge_verdict"]].to_string(index=False))
    verdicts = df["judge_verdict"].value_counts().to_dict()
    ok = not pipeline.errors and not llm_extract.empty_answers and verdicts.get("not_judged", 0) < len(df)
    print(f"  -> {'OK' if ok else 'PROBLEM'}: {len(df)} records, judge verdicts {verdicts}")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("providers", nargs="*", default=[provider(s.LLM_EXTRACTOR_MODEL)], help="providers of the LLM-extractor")
    parser.add_argument("--judge-provider", default=provider(s.JUDGE_MODEL), help="provider of the judge, default: from the config")
    args = parser.parse_args()

    token = os.getenv("HF_TOKEN")
    if not token:
        sys.exit("Set the environment variable HF_TOKEN (token with the permission 'Make calls to Inference Providers').")
    results = {p: check(p, args.judge_provider, token) for p in args.providers}
    print("\nSummary:", ", ".join(f"{p}: {'OK' if ok else 'PROBLEM'}" for p, ok in results.items()))
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
