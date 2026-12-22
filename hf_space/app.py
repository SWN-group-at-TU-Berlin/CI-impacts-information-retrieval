#!/usr/bin/env python
"""Web demo (Gradio, Hugging Face Space) of the CI impact extraction pipeline.

Paste a text or upload a PDF -> document cleaning -> chunking -> NER pre-filter -> LLM-extractor -> postprocessing
-> LLM-as-a-judge (optional) -> results as SQLite database (src/results_db.py) and csv.

The LLMs are called via Hugging Face Inference Providers (provider pinned in configs/config_space.yaml). Who pays is set
by the Space variable PAYER: "owner" (Space secret HF_TOKEN, only accounts in ALLOWED_USERS may run the pipeline) or
"visitor" (token of the signed-in visitor), see hf_space/README.md.

run locally from the project root:
    HF_TOKEN=<your token> uv run python hf_space/app.py
"""

__author__ = "Anna Buch, TU Berlin"
__email__ = "anna.buch@tu-berlin.de"

import os
import re
import shutil
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("CI_IMPACTS_CONFIG", str(PROJECT_ROOT / "configs" / "config_space.yaml"))

# ZeroGPU: `spaces` must be imported before torch / CUDA are initialized. Only the functions decorated with
# @spaces.GPU get a GPU (for a limited time per call); everything else, incl. the LLM API calls, runs on CPU.
# On CPU hardware and locally the decorator does nothing.
try:
    import spaces
except ImportError:  # local run without the `spaces` package
    spaces = None


def gpu(duration: int):
    return spaces.GPU(duration=duration) if spaces is not None else (lambda fn: fn)


import gradio as gr  # noqa: E402
import llm_backend  # noqa: E402
import pandas as pd  # noqa: E402

import src.results_db as rdb  # noqa: E402
from src.settings import settings as s  # noqa: E402

EXAMPLE_DB = PROJECT_ROOT / "examples" / "example_results.sqlite"
EXAMPLE_TEXT = (PROJECT_ROOT / "examples" / "example_input.txt").read_text()
FEATURES_DOC = PROJECT_ROOT / "docs" / "extracted_features.md"
HF_ROUTER = "router.huggingface.co"

# example documents to try the pipeline: the openly licensed PDF is downloaded on request and cached
EXAMPLE_PDF_DIR = Path(s.PATH_DATA) / "example_pdfs"
EXAMPLE_DOCS = {
    "Example text (fictional flood report)": {"kind": "text"},
    "Koks et al. 2022 – July 2021 floods, NHESS (PDF, 8 pages, CC BY 4.0)": {
        "kind": "pdf",
        "url": "https://nhess.copernicus.org/articles/22/3831/2022/nhess-22-3831-2022.pdf",
        "filename": "Koks 2022 - Brief communication.pdf",  # "<authors> <year> - <title>" -> citation "Koks 2022"
        "source": "Koks, E. E. et al.: Brief communication: Critical infrastructure impacts of the 2021 mid-July western European "
        "flood event, Nat. Hazards Earth Syst. Sci., 22, 3831–3838, https://doi.org/10.5194/nhess-22-3831-2022, 2022 (CC BY 4.0)",
    },
}

MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "15"))
MAX_CHUNKS = int(os.getenv("MAX_CHUNKS", "40"))  # max. chunks sent to the LLMs per run (cost/time limit), set by the Space owner
GPU_DURATION = int(os.getenv("GPU_DURATION", "120"))  # ZeroGPU: max. seconds of GPU time for document cleaning + NER per run
ON_SPACE = "SPACE_ID" in os.environ
# who pays the LLM calls: "owner" -> Space secret HF_TOKEN, "visitor" -> token of the signed-in visitor
PAYER = os.getenv("PAYER", "owner").strip().lower()
# Hugging Face usernames which may run the pipeline (comma separated), required for PAYER=owner on the Space
ALLOWED_USERS = {u.strip().lower() for u in os.getenv("ALLOWED_USERS", "").split(",") if u.strip()}


def oauth_available() -> bool:
    """Sign-in with Hugging Face: on a Space with hf_oauth, locally only if logged in (Gradio mocks the login with the local token)"""
    if "SPACE_ID" in os.environ:
        return True
    from huggingface_hub import get_token

    return get_token() is not None


RESULT_COLUMNS = [
    "citation_id",
    "chunk_id",
    "infrastructure_type",
    "infrastructure_group",
    "location",
    "damage",
    "economic_impact_type",
    "economic_impact_amount",
    "societal_impact_type",
    "societal_impact_amount",
    "environmental_impact_type",
    "secondary_infrastructure_asset",
    "judge_verdict",
    "chunk_text",  # text passage the record was extracted from
]

# Column widths of the result tables: fixed widths make the table wider than the page, so it scrolls horizontally
# instead of squeezing every column; long text columns get more space to stay readable
COLUMN_WIDTH = 170  # px
WIDE_COLUMN_WIDTHS = {"chunk_text": 650, "text": 650, "judge_reason": 350, "judge_evidence": 350, "assets_org": 350}


def table(df: pd.DataFrame | None, **kwargs):
    """Result table (gr.Dataframe) with column widths fitting its columns, as layout component or as output value
    of an event (None clears the table). kwargs: further gr.Dataframe arguments
    """
    if df is None:
        return None
    return gr.Dataframe(value=df, column_widths=[f"{WIDE_COLUMN_WIDTHS.get(c, COLUMN_WIDTH)}px" for c in df.columns], **kwargs)


# --- Models, loaded once on first use ------------------------------------------------------------------------------

_chunker = None


def get_chunker():
    """Same chunker as in examples/extract_ci_impacts.py"""
    global _chunker
    if _chunker is None:
        from docling.chunking import HybridChunker
        from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
        from transformers import AutoTokenizer

        tokenizer = HuggingFaceTokenizer(
            tokenizer=AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2"),
            max_tokens=256,
        )
        _chunker = HybridChunker(tokenizer=tokenizer, merge_peers=True)
    return _chunker


def ensure_docling_models() -> None:
    """Download the Docling models (layout, EasyOCR) for the PDF processing, if not yet done"""
    path = Path(s.DOCLING_ARTIFACTS)
    if path.exists() and any(path.iterdir()):
        return
    from docling.utils.model_downloader import download_models

    download_models(
        output_dir=path,
        with_layout=True,
        with_easyocr=True,
        with_tableformer=False,
        with_code_formula=False,
        with_picture_classifier=False,
        with_rapidocr=False,
    )


def resolve_api_key(oauth_token: gr.OAuthToken | None, profile: gr.OAuthProfile | None) -> str:
    """API key of the LLM endpoints after the access check, raises gr.Error if the visitor may not run the pipeline.
    Own vLLM servers -> VLLM_API_KEY; Inference Providers -> Space secret HF_TOKEN (PAYER=owner) or token of the visitor.
    Locally (not on a Space) there is no access check, the environment variable HF_TOKEN is used if not signed in.
    """
    try:
        return llm_backend.select_api_key(
            on_space=ON_SPACE,
            payer=PAYER,
            allowed_users=ALLOWED_USERS,
            router=HF_ROUTER in s.LLM_EXTRACTOR_BASE_URL,
            username=profile.username if profile is not None else None,
            visitor_token=oauth_token.token if oauth_token is not None else None,
            owner_token=os.getenv("HF_TOKEN"),
            vllm_api_key=s.VLLM_API_KEY,
        )
    except llm_backend.AccessError as e:
        raise gr.Error(str(e)) from e


def api_error_hint(error: str) -> str | None:
    """Explanation of LLM API errors that would occur for every chunk (authentication, quota, model), else None"""
    hints = {
        "401": "the API key was rejected. Sign out and sign in with Hugging Face again.",
        "402": "the Inference Providers credit of the paying account is used up (owner: buy credit under huggingface.co/settings/billing).",
        "403": "your Hugging Face login/token is not allowed to call Inference Providers. Sign out and sign in again and "
        "allow the 'inference' permission; a token in HF_TOKEN needs the permission 'Make calls to Inference Providers'.",
        "404": f"the model is not available on Inference Providers: check LLM_EXTRACTOR_MODEL ({s.LLM_EXTRACTOR_MODEL}) and JUDGE_MODEL ({s.JUDGE_MODEL}).",
        "429": "too many requests or quota exceeded. Try again later.",
    }
    return next((f"LLM API error {code}: {hint}" for code, hint in hints.items() if f"Error code: {code}" in error), None)


# --- Documents -----------------------------------------------------------------------------------------------------


def text_to_document(text: str, name: str, output_dir: Path):
    """Cleaned DoclingDocument of a pasted text, with the same cleaning and translation steps as for the PDFs
    (methods of src.document_cleaning._DocProcessing). Paragraphs are separated by blank lines.
    """
    import src.document_cleaning as dc

    processor = dc.PdfProcess(output_dir=output_dir, overwrite=True)
    language = processor.detect_language(text[:2000])
    paragraphs = [processor.clean_paragraph(p) for p in re.split(r"\n\s*\n", text) if p.strip()]
    paragraphs = [p for p in (processor.finalize_paragraph(p, language) for p in paragraphs if p) if p]
    return processor.save(name, paragraphs, ["Text"] * len(paragraphs)), language


def load_example(choice: str):
    """Fill the inputs with the selected example document: (text, pdf file, note)"""
    example = EXAMPLE_DOCS[choice]
    if example["kind"] == "text":
        return EXAMPLE_TEXT, None, "Example text loaded (fictional, written for this demo). Click **Run pipeline**."
    path = EXAMPLE_PDF_DIR / example["filename"]
    if not path.exists():
        import urllib.request

        EXAMPLE_PDF_DIR.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(example["url"], timeout=60) as response:
                data = response.read()
            if not data.startswith(b"%PDF"):
                raise ValueError("the download is not a PDF")
            path.write_bytes(data)
        except Exception as e:
            gr.Warning(f"Cannot download the example PDF: {e}")
            return gr.update(), gr.update(), f"Download failed, get the PDF from {example['url']} and upload it above."
    return "", str(path), f"PDF loaded: {example['source']}. Click **Run pipeline**."


def check_pdf(pdf_path: str) -> None:
    import pypdfium2

    n_pages = len(pypdfium2.PdfDocument(pdf_path))
    if n_pages > MAX_PDF_PAGES:
        raise gr.Error(f"The PDF has {n_pages} pages, the demo processes at most {MAX_PDF_PAGES}.")


def pdf_to_document(pdf_path: str, output_dir: Path):
    """Cleaned DoclingDocument of an uploaded PDF (OCR with Docling), its name '<authors> <year> - <title>' and language"""
    import src.document_cleaning as dc

    stem = Path(pdf_path).stem
    # the citation is taken from the file name "<authors> <year> - <title>", see dc.extract_citation_info;
    # other names (e.g. "nhess-22-3831-2022", where "3831" would be taken as year) get the prefix "Upload <year> - "
    if not re.match(r"^\D+ (19|20)\d{2} - ", stem):
        stem = f"Upload {date.today().year} - {stem}"
    filepath = output_dir / f"{stem}.pdf"
    shutil.copy(pdf_path, filepath)
    processor = dc.PdfProcess(output_dir=output_dir, overwrite=True)
    _, _, title = dc.extract_citation_info(stem)
    return processor.process(filepath), stem, processor.detect_language(title)


@gpu(duration=GPU_DURATION)
def prepare_chunks(text: str, pdf_file: str | None, workdir: str) -> dict:
    """Document cleaning (OCR, translation) -> chunking -> NER pre-filter. On ZeroGPU this step runs on a GPU.
    Returns only plain data (no DoclingDocument), as ZeroGPU passes the result from the GPU worker back to the app.
    """
    import src.pipeline as pl
    from src.tools.ner import get_infrastructure_entities

    if pdf_file is not None:
        doclingdoc, name, language = pdf_to_document(pdf_file, Path(workdir))
        source_type = "pdf"
    else:
        name = f"Text {date.today().year} - pasted text"
        doclingdoc, language = text_to_document(text, name, Path(workdir))
        source_type = "text"
    citation = pl.get_citation(name)

    chunk_meta = []
    for chunk_no, chunk in enumerate(get_chunker().chunk(dl_doc=doclingdoc)):
        chunk_text = pl.prepare_chunk_text(chunk.text)
        entities = get_infrastructure_entities.invoke({"text": chunk_text}) or []
        chunk_meta.append({"citation_id": citation, "chunk_id": chunk_no, "text": chunk_text, "ner_entities": entities, "passed_ner": bool(entities)})
    return {"name": name, "citation": citation, "language": language, "source_type": source_type, "chunks": chunk_meta}


# --- Pipeline run --------------------------------------------------------------------------------------------------


def run_pipeline(
    text: str,
    pdf_file,
    use_judge: bool,
    oauth_token: gr.OAuthToken | None = None,
    profile: gr.OAuthProfile | None = None,
):
    """Generator for the UI: yields (log, records table, db file, csv file, table names)"""
    import src.pipeline as pl

    log = []

    def update(df=None, db=None, csv=None):
        tables = gr.update(choices=rdb.list_tables(db), value="v_cases_flat") if db else gr.update()
        return "\n".join(log), table(df), db, csv, tables, db if db else gr.update()

    if not (text and text.strip()) and pdf_file is None:
        raise gr.Error("Paste a text or upload a PDF.")
    api_key = resolve_api_key(oauth_token, profile)

    workdir = Path(tempfile.mkdtemp(prefix="ci_impacts_"))
    started_at, time0 = time.strftime("%Y-%m-%dT%H:%M:%S"), time.time()

    # 1. document cleaning, 2. chunking, 3. NER pre-filter (on the GPU on ZeroGPU)
    if pdf_file is not None:
        check_pdf(pdf_file)
        ensure_docling_models()  # download on CPU, before the GPU time starts
        log.append(f"- Processing PDF `{Path(pdf_file).name}` (OCR, translation, NER; can take a few minutes) …")
    else:
        log.append("- Cleaning the text (translation, NER) …")
    yield update()
    prepared = prepare_chunks(text, pdf_file, str(workdir))
    name, citation, language, source_type = prepared["name"], prepared["citation"], prepared["language"], prepared["source_type"]
    chunks, chunk_meta = [c["text"] for c in prepared["chunks"]], prepared["chunks"]
    log.append(f"- Document `{citation}`, language `{language}`" + (" (translated to English)" if language != "en" else ""))
    passed_ner = [c for c in chunk_meta if c["passed_ner"]]
    to_llm = passed_ner[:MAX_CHUNKS]
    log.append(f"- {len(chunks)} chunks, {len(passed_ner)} mention infrastructure, {len(to_llm)} are sent to the LLMs")
    if len(to_llm) < len(passed_ner):
        log.append(
            f"- ⚠ **Only the first {MAX_CHUNKS} of {len(passed_ner)} chunks are processed** (limit per run), "
            "the rest of the document is not extracted. Split the document to process all of it."
        )
    yield update()

    # 4. LLM-extractor -> LLM-as-a-judge -> postprocessing, per chunk
    llm_extract, llm_judge, usages = llm_backend.build_models(api_key, s.LLM_EXTRACTOR_MODEL, s.LLM_EXTRACTOR_BASE_URL, s.JUDGE_MODEL if use_judge else None, s.JUDGE_BASE_URL)
    # retry_wait: a failed chunk (e.g. 429, rate limit of the provider) is retried once after 30 s
    pipeline = pl.CiImpactPipeline(get_chunker(), llm_extract, llm_judge, retry_wait=30, verbose=False)
    records = []
    for i, chunk in enumerate(to_llm):
        log.append(f"- Chunk {i + 1}/{len(to_llm)}: {', '.join(chunk['ner_entities'][:5])} …")
        yield update(pd.concat(records, ignore_index=True)[[c for c in RESULT_COLUMNS if c in records[0]]] if records else None)
        n_errors, n_empty = len(pipeline.errors), len(llm_extract.empty_answers)
        df = pipeline.extract_chunk(chunk["text"], citation, chunk["chunk_id"])
        if df is not None:
            df, _ = pipeline.postprocessor.run(df)
            df = df if not df.empty else None  # only records which are not about CI
        empty = llm_extract.empty_answers[n_empty:]
        empty_note = f" (⚠ {len(empty)} empty structured answer(s): {', '.join(sorted({e['schema'] for e in empty}))})" if empty else ""
        if len(pipeline.errors) > n_errors:
            error = pipeline.errors[-1]["error"]
            log[-1] = log[-1].removesuffix(" …") + f" → ⚠ **LLM error:** `{error[:400]}`"
            hint = api_error_hint(error)
            if hint:  # the same error would occur for every chunk: stop instead of skipping all chunks
                log.append(f"- ⛔ **Stopped:** {hint}")
                gr.Warning(hint)
                break
        elif df is not None:
            records.append(df)
            log[-1] = log[-1].removesuffix(" …") + f" → {len(df)} record(s)" + empty_note
        else:
            log[-1] = log[-1].removesuffix(" …") + " → no CI impacts" + empty_note
    if llm_extract.empty_answers:
        hint = (
            f"{len(llm_extract.empty_answers)} structured answer(s) of the LLM-extractor came back empty: the model answered in "
            f"plain text instead of calling the output tool, so these parts were not extracted. If this happens for most chunks, "
            f"the provider of {s.LLM_EXTRACTOR_MODEL} does not enforce forced tool calls: switch the provider (LLM_EXTRACTOR_MODEL) "
            f"after checking it with hf_space/check_providers.py."
        )
        log.append(f"- ⚠ **Warning:** {hint}")
        if not records:
            gr.Warning(hint)
    if not passed_ner:
        log.append("- ⚠ No chunk mentions an infrastructure asset (NER pre-filter), so nothing was sent to the LLMs.")

    usage = llm_backend.run_usage(usages)
    cost = f", estimated cost ${usage['est_cost_usd']:.4f}" if usage["est_cost_usd"] is not None else ""
    log.append(f"- LLM usage: {usage['input_tokens']:,} input + {usage['output_tokens']:,} output tokens{cost}")

    # 5. results database
    df_all = pd.concat(records, ignore_index=True) if records else pd.DataFrame()
    stem = re.sub(r"\W+", "_", citation)
    csv_path = workdir / f"llm_chain_judge_{stem}.csv"
    df_all.to_csv(csv_path, index=False)
    db_path = rdb.write_results_db(
        df_all,
        workdir / f"ci_impacts_{stem}.sqlite",
        documents=[{"citation_id": citation, "title": name, "source_type": source_type, "language": language}],
        chunks=chunk_meta,
        run={
            "extractor_model": s.LLM_EXTRACTOR_MODEL,
            "judge_model": s.JUDGE_MODEL if use_judge else None,
            "started_at": started_at,
            "duration_s": round(time.time() - time0, 1),
            "n_errors": len(pipeline.errors),
            **usage,
        },
        ci_patterns=pipeline.postprocessor.ci_patterns,
    )
    log.append(f"- **Done** in {time.time() - time0:.0f} s: {len(df_all)} infrastructure case(s)")
    df_show = df_all[[c for c in RESULT_COLUMNS if c in df_all.columns]] if not df_all.empty else pd.DataFrame(columns=RESULT_COLUMNS)
    yield update(df_show, str(db_path), str(csv_path))


def show_table(db_path, table_name):
    if not db_path or not table_name:
        return None
    return table(rdb.read_table(db_path, table_name))


def open_results_file(path: str | None):
    """Uploaded results file -> (database path for the browser, table dropdown, table, note).
    .sqlite/.db: results database of this app (src/results_db.py); .csv: flat table of the pipeline
    (llm_chain_judge_<citation>.csv of this app or of the HPC pipeline), converted to a results database.
    """
    if not path:
        return gr.update(), gr.update(), gr.update(), ""
    path = Path(path)
    try:
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
            missing = {"citation_id", "chunk_id", "infrastructure_type"} - set(df.columns)
            if missing:
                raise ValueError(f"not a results table of the pipeline, columns missing: {', '.join(sorted(missing))}")
            if "chunk_text" not in df.columns:
                df["chunk_text"] = None
            db_path = rdb.write_results_db(df, Path(tempfile.mkdtemp(prefix="ci_impacts_upload_")) / f"{path.stem}.sqlite")
            note = f"`{path.name}`: {len(df)} records, converted to a results database."
        else:
            db_path = path
            tables = rdb.list_tables(db_path)
            if "infrastructure_cases" not in tables:
                raise ValueError("not a results database of this app (table infrastructure_cases missing)")
            note = f"`{path.name}`: results database opened."
        tables = rdb.list_tables(db_path)
        table_name = "v_cases_flat" if "v_cases_flat" in tables else tables[0]
        return str(db_path), gr.update(choices=tables, value=table_name), table(rdb.read_table(db_path, table_name)), note
    except Exception as e:
        raise gr.Error(f"Cannot open {path.name}: {e}") from e


# --- UI ------------------------------------------------------------------------------------------------------------

SCHEMA_MD = """
| Table | One row per | Key columns |
|---|---|---|
| `documents` | input document | `citation_id`, `source_type`, `language`, `n_chunks` |
| `chunks` | text chunk (max. 256 tokens) | `chunk_no`, `text`, `ner_entities`, `passed_ner` |
| `infrastructure_cases` | damaged infrastructure asset | `infrastructure_type`, `infrastructure_group`, `infrastructure_sector`, `location`, `damage`, `judge_verdict` |
| `economic_impacts` | economic impact of a case | `origin`, `type`, `amount`, `unit` |
| `societal_impacts` | societal impact of a case | `origin`, `type`, `amount`, `unit` |
| `environmental_impacts` | environmental impact of a case | `origin`, `type`, `amount`, `unit` |
| `secondary_infrastructure_impacts` | cascading effect on another asset | `target_asset`, `target_group`, `target_sector` |
| `judge_adaptations` | field changed by the LLM-as-a-judge | `field`, `old_value`, `new_value` |
| `runs` | pipeline run | `extractor_model`, `judge_model`, `duration_s`, `input_tokens`, `output_tokens`, `est_cost_usd` |
| `v_cases_flat` (view) | infrastructure case | same columns as the flat csv of the pipeline |

`documents 1─n chunks 1─n infrastructure_cases 1─n {economic, societal, environmental, secondary_infrastructure}_impacts, judge_adaptations`
"""

INTRO_MD = f"""
# Critical infrastructure impacts from text

Extracts damaged **critical infrastructure** and their **cascading impacts** (economic, societal, environmental,
other infrastructure) from a text or PDF about a natural hazard event.
Code and documentation: [GitHub](https://github.com/SWN-group-at-TU-Berlin/CI-impacts-information-retrieval).

**LLMs:** two small-sized LLMs are used: one extracts the information (**extractor**, `{s.LLM_EXTRACTOR_MODEL}`),
the other verifies and, if needed, adapts each extracted record against the text (**judge**, `{s.JUDGE_MODEL}`).

""" + (
    "**Access:** running the pipeline is limited to registered accounts. To get access, send an email with your "
    "Hugging Face username to [anna.buch@tu-berlin.de](mailto:anna.buch@tu-berlin.de), then sign in with Hugging Face. "
    "Everyone can look at the example database."
    if PAYER == "owner"
    else "**Costs:** the LLMs run on **your** Hugging Face account after you sign in (free accounts: small monthly quota)."
)

with gr.Blocks(title="CI impacts extraction") as demo:
    gr.Markdown(INTRO_MD)
    with gr.Tab("Run pipeline"):
        if oauth_available():
            gr.LoginButton()
        else:
            gr.Markdown("*Running locally without Hugging Face login: the LLMs are called with the environment variable `HF_TOKEN`.*")
        with gr.Row():
            with gr.Column(scale=3):
                text_in = gr.Textbox(label="Text (paragraphs separated by blank lines)", lines=12, placeholder="Paste a report or news article …")
                with gr.Row():
                    example_in = gr.Dropdown(list(EXAMPLE_DOCS), value=list(EXAMPLE_DOCS)[0], label="Try an example document", scale=4)
                    example_btn = gr.Button("Load example", size="sm", scale=1)
                example_note = gr.Markdown()
            with gr.Column(scale=2):
                pdf_in = gr.File(label=f"…or upload a PDF (max. {MAX_PDF_PAGES} pages)", file_types=[".pdf"], type="filepath")
                judge_in = gr.Checkbox(value=True, label="Run LLM-as-a-judge")
                run_btn = gr.Button("Run pipeline", variant="primary")
        log_out = gr.Markdown()
        records_out = gr.Dataframe(label="Extracted infrastructure cases", wrap=True)
        with gr.Row():
            db_out = gr.File(label="Results database (.sqlite)", interactive=False)
            csv_out = gr.File(label="Flat table (.csv)", interactive=False)
        with gr.Accordion("Browse the results database", open=False):
            gr.Markdown("Shows the results of the last run, or of a results file you open here (`.sqlite` or `.csv` of this app or of the pipeline).")
            upload_in = gr.File(label="Open a results file (.sqlite or .csv)", file_types=[".sqlite", ".db", ".csv"], type="filepath")
            upload_note = gr.Markdown()
            browse_db = gr.State()  # path of the database shown in the browser
            table_in = gr.Dropdown(label="Table", choices=[])
            table_out = gr.Dataframe(wrap=True)

        example_btn.click(load_example, inputs=example_in, outputs=[text_in, pdf_in, example_note])
        run_btn.click(
            run_pipeline,
            inputs=[text_in, pdf_in, judge_in],
            outputs=[log_out, records_out, db_out, csv_out, table_in, browse_db],
            concurrency_limit=1,  # the LangGraph workflow holds the LLM-extractor in a module global (src/models/graph.py)
        )
        table_in.change(show_table, inputs=[browse_db, table_in], outputs=table_out)
        upload_in.upload(open_results_file, inputs=upload_in, outputs=[browse_db, table_in, table_out, upload_note])

    with gr.Tab("Example database"):
        gr.Markdown(
            "Output format of the pipeline for the example text (*Try an example document* → *Example text*). The records of this example are "
            "**illustrative** (hand-written in the format of the LLMs, see `examples/build_example_db.py`), not a real model output."
        )
        gr.Markdown(SCHEMA_MD)
        example_db = gr.State(str(EXAMPLE_DB))
        example_table_in = gr.Dropdown(label="Table", choices=rdb.list_tables(EXAMPLE_DB), value="v_cases_flat")
        example_table_out = table(rdb.read_table(EXAMPLE_DB, "v_cases_flat"), wrap=True)
        gr.File(value=str(EXAMPLE_DB), label="Download example database")
        example_table_in.change(show_table, inputs=[example_db, example_table_in], outputs=example_table_out)

    with gr.Tab("Extracted features"):
        gr.Markdown(FEATURES_DOC.read_text())


if __name__ == "__main__":
    demo.queue().launch(allowed_paths=[str(EXAMPLE_PDF_DIR)])
