---
title: CI impacts extraction
emoji: 🌊
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.17.3
python_version: "3.12"
app_file: hf_space/app.py
pinned: false
license: agpl-3.0
short_description: Extract critical infrastructure impacts from text with LLMs
hf_oauth: true
hf_oauth_scopes:
  - inference-api
---

# CI impacts extraction – web demo

Paste a text or upload a PDF about a natural hazard event.
The pipeline extracts the damaged critical infrastructure and its cascading impacts. Results come as a small SQLite database and as a csv.
Source code and documentation: https://github.com/SWN-group-at-TU-Berlin/CI-impacts-information-retrieval

**LLMs:** two small-sized LLMs are used: one extracts the information (**extractor**, gpt-oss-20b), the other verifies
and, if needed, adapts each extracted record against the text (**judge**, gemma-4-31B-it).

**Access:** running the pipeline is limited to registered accounts. To get access, send an email with your Hugging Face username to [anna.buch@tu-berlin.de](mailto:anna.buch@tu-berlin.de). Everyone can look at the example database.

**Examples to try:** a short fictional flood report, the paper of Koks et al. (2022) on the July 2021 floods
([NHESS](https://doi.org/10.5194/nhess-22-3831-2022), CC BY 4.0, downloaded on request), and a link to a news article
of The Independent (Brown 2010, not included for copyright reasons: save it as PDF and upload it).

This file is the README of the **Space repository**. It is copied there by `.github/workflows/deploy_space.yml`.

## Who pays for the LLM calls?
The LLMs run on [Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers/en/pricing), with the
providers pinned in `configs/config_space.yaml` (model suffix `:<provider>`): LLM-extractor on **deepinfra**, judge on
**coreweave**. The extractor needs a provider which enforces forced tool calls (coreweave does not, gpt-oss then answers in
plain text and nothing is extracted). The Space variable `PAYER` sets who pays:

- `owner` (default): all runs use the Space secret `HF_TOKEN` of the owner (PRO account with credit). The Space is public,
  but only the Hugging Face accounts listed in `ALLOWED_USERS` can start a run after *Sign in with Hugging Face*.
  Everyone else can only view the interface and the example database.
- `visitor`: each signed-in visitor pays with their own token and quota (scope `inference-api`).

Every run logs its tokens and the estimated cost (provider prices from the router), also stored in the `runs` table.
Actual usage: https://huggingface.co/settings/billing. About $0.02–0.04 per 10-page document.

## Space settings (Settings → Variables and secrets)
| Name | Kind | Default | Purpose |
|---|---|---|---|
| `PAYER` | variable | `owner` | `owner` or `visitor`, see above |
| `ALLOWED_USERS` | variable | – | comma-separated Hugging Face usernames allowed to run the pipeline (`PAYER=owner`), e.g. `A-Buch,colleague1` |
| `HF_TOKEN` | secret | – | owner token with the permission *Make calls to Inference Providers* (`PAYER=owner`) |
| `LLM_EXTRACTOR_MODEL` | variable | `openai/gpt-oss-20b:deepinfra` | model and provider of the LLM-extractor |
| `JUDGE_MODEL` | variable | `google/gemma-4-31B-it:coreweave` | model and provider of the LLM-as-a-judge |
| `LLM_EXTRACTOR_BASE_URL`, `JUDGE_BASE_URL`, `VLLM_API_KEY` | secrets | HF router | own vLLM servers instead of Inference Providers (always paid by the owner) |
| `MAX_PDF_PAGES`, `MAX_CHUNKS` | variables | `15`, `40` | limits per run: max. PDF pages, max. chunks sent to the LLMs (no setting for users; if reached, the log says how many chunks were skipped) |
| `GPU_DURATION` | variable | `120` | ZeroGPU: max. seconds of GPU time per run for document cleaning, translation and NER |

Changing a variable restarts the Space, no new deploy needed. Before switching the provider, check it with
`HF_TOKEN=hf_... uv run python hf_space/check_providers.py <provider> --judge-provider <provider>` (one example chunk, about 0.1 cent).

Hardware: **ZeroGPU** or *CPU basic*. The LLMs run elsewhere, so the Space only runs OCR, translation and NER. On ZeroGPU
these run in `prepare_chunks()` (decorated with `@spaces.GPU`) on a GPU, which counts against the visitor's daily ZeroGPU quota.
The LLM calls run outside it, so waiting for the API uses no GPU time.
