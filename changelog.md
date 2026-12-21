

# Change Log
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/)
and this project adheres to [Semantic Versioning](http://semver.org/).


## [Unreleased]
<!-- summary -->

### Added
- Web demo for a Hugging Face Space (`hf_space/`): paste a text or upload a PDF and run the pipeline; the LLMs are called via
  Hugging Face Inference Providers with the token of the signed-in visitor (`configs/config_space.yaml`)
- Relational results database (SQLite) of the extracted records: `src/results_db.py`, example in `examples/example_results.sqlite`
  (illustrative records, built by `examples/build_example_db.py`)
- Workflow `.github/workflows/deploy_space.yml` to deploy the web demo to the Space
- Web demo paid by the Space owner (`PAYER=owner`, Space secret `HF_TOKEN`), runs limited to the accounts in `ALLOWED_USERS`;
  providers pinned (extractor: deepinfra, judge: coreweave); tokens and estimated cost per run in the log and the `runs` table; provider check
  `hf_space/check_providers.py`
- Web demo: max. chunks per run set only by the Space variable `MAX_CHUNKS` (default 40, no slider), warning in the log when the limit is reached
- Web demo: open an uploaded results file (.sqlite, or .csv of the pipeline) in "Browse the results database"; result download fields are download-only
- Web demo: example documents to try the pipeline (fictional example text, Koks et al. 2022 PDF from NHESS)
- `Postprocessor` (`src/postprocess.py`) with the postprocessing steps of the evaluation notebook: splitting of combined
  entries, grouping of primary and secondary CI into groups and sectors, cleaning of locations, damages, amounts and
  cascading impacts (empty if `has_cascading_impacts` is False), removal of duplicates
- `CiImpactPipeline` also saves the LLM responses before the postprocessing (`interim_llm_chain_judge_<citation>.csv`)
<!-- - Re-implement developed postgres database for document storage and RAG -->

### Changed
- `CiImpactPipeline` runs the postprocessing after the LLM-as-a-judge; a record with several locations, CI types or
  impacts is now returned as several rows
- `split_ci_entities()` also splits at commas and removes "the", e.g. "the N3, N322 and N332 roads"
- CI patterns: catenaries are recognised as CI, "access roads" are no longer excluded
- LLM-extractor and judge prompts: road names (e.g. "A1", "MA21") are extracted as `infrastructure_name`, `infrastructure_type`
  contains only the road type ("highway" instead of "A1 highway")

### Removed
- `postprocess_response()` and `CiImpactPipeline.postprocess()`, replaced by `Postprocessor`

<!-- dont forget relase link update -->


## [0.3.0] - 2026-12-19
Installation on macOS/Windows ([#40](https://github.com/SWN-group-at-TU-Berlin/CI-impacts-information-retrieval/issues/40)), venv settings for developer group, removal of unused packages

### Fixed
- Installation on macOS and Windows failed because of `flash-attn` (prebuilt wheel only for Linux x86_64)
- `LookupError` for the NLTK resource `wordnet` when processing PDFs (hyphenated words): it is downloaded when missing
- `supports_flash_attention()` returns False instead of a CUDA error when flash-attn or a CUDA GPU is missing

### Changed
- **Breaking (developers):** `uv sync` installs only the packages needed to run the pipeline; the development tools
  (pytest, ruff, pre-commit, scalene) and `flash-attn` (Linux x86_64 only) are in the dev group: `uv sync --group dev`
- **Breaking:** settings have no defaults in `src/settings.py` anymore, all values come from `configs/config.yaml`;
  own config files (`CI_IMPACTS_CONFIG`) must contain all entries
- Damage category: if the text mentions several damages, the one that refers directly to the infrastructure asset is used,
  the most severe one only if several refer equally well to it (before: always the most severe one); the results can differ
- Secret for Hugging Face consistently named `HF_TOKEN` (before also `HUGGINGFACE_TOKEN` in `configs/config.yaml`)
- CI builds the default venv on Ubuntu, macOS and Windows, and the developer venv on Ubuntu

### Removed
- Unused dependencies, e.g. `deepspeed`, `rust` (a Ribo-Seq tool, not the Rust language), `haystack`/`haystack-ai`,
  `langchain` (`langgraph` is now a direct dependency), geo/plotting packages (`geopandas`, `folium`, `pygmt`, …)
- Unused code in `src/document_cleaning.py` (`add_paragraph()`, handling of special characters)





## [0.2.0] - 2026-11-26
Documentation split into `docs/`, renaming of LLM 1 to LLM-extractor, settings read from a config file

### Added
- Documentation in `docs/`: `installation.md` (step-by-step setup incl. vLLM on an HPC cluster and running the pipeline),
  `configuration.md` (all settings), `extracted_features.md`, `troubleshooting.md`
- Table of the extracted features (description, type, allowed values) in `docs/extracted_features.md`, generated from
  the extraction schemas by `docs/generate_extracted_features.py` and kept up to date by the pre-commit hook `extracted-features-doc`
- Config file `configs/config.yaml` for paths, LLM servers and models; another config file can be used via `CI_IMPACTS_CONFIG`
- `.env_example`: optional entries `HF_TOKEN`, `HF_HOME` and examples for overriding config entries

### Changed
- **Breaking:** the settings `LLM1_BASE_URL` and `LLM1_MODEL` are renamed to `LLM_EXTRACTOR_BASE_URL` and `LLM_EXTRACTOR_MODEL`;
  rename them in your `.env` / own config files
- "LLM 1" is now called **LLM-extractor** (docs, docstrings, log messages and the judge prompt)
- Settings are read from environment variables > `.env` > `configs/config.yaml` (highest priority first)
- README shortened to overview, requirements, quickstart and links to the docs; tests and pre-commit instructions moved to `CONTRIBUTING.md`
- Translation models are cached in `HF_CACHE_DIR` (default: Hugging Face cache) instead of a hard-coded local folder
- The spaCy pipeline (`SPACY_MODEL_PIPELINE`) is created automatically on the first run if it does not exist
- `DataHandler` gets the evaluation folder and file name as arguments instead of reading them from the settings

### Removed
- Hard-coded, machine-specific paths (hostname switch for `PATH_DATA`, local Hugging Face mirror)
- Outdated notebooks (`notebooks/`, `examples/extract_ci_impacts.ipynb`) and Jupyter/old run scripts in `run_scripts/`


## [0.1.0] - 2026-11-16
First public release: a software project for extracting damage on critical infrastructure (CI) and cascading impacts from text sources with LLMs, tested on around 300 manually extracted CI-damage cases, commit history since Nov. 2025

### Added
- Document processing (`src/document_cleaning.py`): `PdfProcess` (Docling with EasyOCR) and `HtmlProcess`
  (web pages listed in `text_sources_html.csv`), text cleaning, language detection, and translation to English
  with Helsinki-NLP models (`src/models/llm_translate.py`)
- Chunking with Docling `HybridChunker` and an NER pre-filter (spaCy + CI entity patterns, `src/tools/ner.py`):
  only chunks that mention infrastructure are passed to the LLMs
- LLM extraction (`LlmExtract`, gpt-oss-20b) as a LangGraph workflow (`src/models/graph.py`):
  - direct impacts: infrastructure type, amount, name, location and damage category
  - cascading impacts: economic, societal, environmental and secondary infrastructure impacts
- LLM-as-a-judge (`LlmJudge`, gemma-4-31B-it) that checks each extracted record against the source text,
  using the same rules as the extraction LLM
- Postprocessing (`src/postprocess.py`): grouping of CI types into subgroups and sectors, mapping of damages to
  categories, cleaning of locations
- End-to-end pipeline `CiImpactPipeline` (`src/pipeline.py`) and an example (`examples/extract_ci_impacts.*`)
- Evaluation against a manually labelled dataset (precision, recall, F1, paragraph-wise matching) and figures
  (precision/recall bar plots, Sankey plot of cascading impacts)
- vLLM server scripts for 1 or 2 GPU nodes on the HPC cluster (`run_scripts/serve_vllm_*.sbatch`)
- Unit tests (pytest), pre-commit hooks (ruff, pre-commit-hooks) and GitHub Actions CI (actionlint, build, tests)

<!-- -  LLM extraction workflow publicly accessible;
- Init and extend workflow comprising:
        * LLM for extracting general infrastructure impacts, location and damage type (LLM 1) using tool
        * Standalone LLM for enriching locations (GeoLLM) [ initialized in the beginning but removed later, will be te-implemented in an upcoming release]
        * LLM-as-a-judge to recheck LLM1 response -->

### Changed
- LLMs are severed by vLLM instead of being called through the Nvidia NIM API. The latter caused increasingly TimeOutErrors due to heavy API-usage. Running them requires GPU node (s) with at least 80 GB of memory
- License changed from CC-BY-NC-ND to a stricter version AGPL v3 (i.e. modified versions, including those offered as a network service, must be published under the AGPL or GPL license)

### Removed
- Standalone location-enrichment LLM (GeoLLM): it hallucinated coordinates taken from other entries and could not geolocate areal features such as rivers or valleys


[Unreleased]: https://github.com/SWN-group-at-TU-Berlin/CI-impacts-information-retrieval/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/SWN-group-at-TU-Berlin/CI-impacts-information-retrieval/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/SWN-group-at-TU-Berlin/CI-impacts-information-retrieval/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/SWN-group-at-TU-Berlin/CI-impacts-information-retrieval/releases/tag/v0.1.0
