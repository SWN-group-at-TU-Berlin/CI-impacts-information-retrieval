"""
This file is part of CI-impacts-information-retrieval.

CI-impacts-information-retrieval: program to extract information about damage to critical
infrastructure and its cascading effects on other infrastructure, society, economy and environment.
Copyright (C) 2026  Digital Water Systems, TU Berlin, contact: Anna Buch <anna.buch@tu-berlin.de>

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as
published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
License of this project: <https://github.com/SWN-group-at-TU-Berlin/CI-impacts-information-retrieval/blob/main/LICENSE.md>

---

CI impact extraction pipeline per chunk and document (LLm-extract and LLM-judge)
"""

import re
import time
from pathlib import Path

import pandas as pd
from docling_core.transforms.chunker import BaseChunker
from docling_core.types import DoclingDocument

import src.document_cleaning as dc
import src.models.llm_extract as le
import src.models.llm_judge as lj
import src.postprocess as pp
from src.tools.ner import get_infrastructure_entities, load_ci_patterns


def prepare_chunk_text(text: str) -> str:
    """Add the punctuation of e.g. and i.e. back for the LLMs, it is removed during the document cleaning
    (dc._DocProcessing.clean_paragraph: `e.g.  -> `eg `) to avoid sentence splits by the chunker
    """
    text = re.sub(r"\beg\s+", "e.g. ", text)
    return re.sub(r"\bie\s+", "i.e. ", text)


def get_citation(name: str) -> str:
    """Citation id <authors> <year> of a document name `<authors> <year> - <title>`"""
    author, year, _ = dc.extract_citation_info(name)
    return f"{author} {year}".replace("  ", " ").strip()


class CiImpactPipeline:
    """Extraction of CI impacts from cleaned documents (see dc.PdfProcess, dc.HtmlProcess). Per chunk: NER pre-filter
    -> LLM-extractor -> LLM-as-a-judge (optional, only records about CI), per document: postprocessing (pp.Postprocessor).
    Records before and after the postprocessing are saved as csv in output_dir.

    usage:
        pipeline = CiImpactPipeline(chunker, llm_extract, llm_judge, output_dir=OUTPUT_DIR)
        df_records = pipeline.run(documents)
    """

    def __init__(
        self,
        chunker: BaseChunker,
        llm_extract: le.LlmExtract,
        llm_judge: lj.LlmJudge | None = None,
        ci_patterns: pd.DataFrame | None = None,
        output_dir: Path | None = None,
        max_retries: int = 1,
        retry_wait: int = 60,
        verbose: bool = True,
        postprocessor: pp.Postprocessor | None = None,
    ) -> None:
        self.chunker = chunker
        self.llm_extract = llm_extract
        self.llm_judge = llm_judge
        # output_dir files per document: interim_llm_chain_judge_<citation>.csv (all LLM records before the postprocessing)
        # and llm_chain_judge_<citation>.csv (postprocessed records)
        # ci_patterns: CI types and their subgroups, for grouping the extracted infrastructure types (not used if a postprocessor is given)
        self.postprocessor = postprocessor or pp.Postprocessor(ci_patterns if ci_patterns is not None else load_ci_patterns())
        self.output_dir = Path(output_dir) if output_dir is not None else None
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.retry_wait = retry_wait
        self.verbose = verbose
        self.errors: list[dict] = []  # chunks skipped due to errors of LLM-extractor (e.g. LengthLimitError)
        self.not_grouped = pd.DataFrame()  # records whose infrastructure type is no CI type

    def extract_chunk(self, text: str, citation: str, chunk_no: int) -> pd.DataFrame | None:
        """Records of one chunk: LLM-extractor -> LLM-as-a-judge, not postprocessed. None if there are no CI impacts or the extraction failed."""
        # NER pre-filter: only chunks which mention infrastructure are passed to the LLMs
        if not get_infrastructure_entities.invoke({"text": text}):
            return None

        # LLM-extractor
        try:
            result = self.llm_extract.extract(text, max_retries=self.max_retries, retry_wait=self.retry_wait)
        except Exception as e:
            print(f"! LLM-extractor failed for chunk {chunk_no} of {citation}: {type(e).__name__}: {e}")
            self.errors.append(
                {
                    "citation_id": citation,
                    "chunk_id": chunk_no,
                    "response": None,
                    "error": f"{type(e).__name__}: {e}",
                }
            )
            return None
        if not result.get("is_infrastructure_case"):
            return None

        try:
            df = le.result_to_dataframe(result).reset_index(drop=True)
        except Exception as e:
            print(f"! Cannot convert LLM-extractor response of chunk {chunk_no} of {citation}: {e}")
            self.errors.append(
                {
                    "citation_id": citation,
                    "chunk_id": chunk_no,
                    "response": str(result),
                    "error": f"{type(e).__name__}: {e}",
                }
            )
            return None
        df["citation_id"], df["chunk_id"], df["chunk_text"] = citation, chunk_no, text
        if df.empty or df["infrastructure_type"].isna().all():
            return None

        # NOTE no check if the amounts are mentioned in the text
        # df = pp.remove_amounts_not_in_text(df, "societal_impact_amount", "chunk_text")

        # LLM-as-a-judge
        if self.llm_judge is not None:
            # only records about CI are judged, the others are kept without verdict until the postprocessing
            is_ci = df.index.isin(self.postprocessor.filter_ci(df)[0].index)
            if is_ci.any():
                df_judged = self.llm_judge.judge(df[is_ci], text)
                if self.verbose:
                    print(lj.format_judge_report(df_judged, verdicts="adapted"))  # verdict counts + adapted records (old -> new)
                df = pd.concat([df_judged, df[~is_ci]]).sort_index()
        return df

    def extract_document(self, name: str, doclingdoc: DoclingDocument) -> pd.DataFrame:
        """Postprocessed records of all chunks of a cleaned document, saved as csv in output_dir (before and after the postprocessing)"""
        citation = get_citation(name)
        chunks = list(self.chunker.chunk(dl_doc=doclingdoc))
        records = []
        for chunk_no, chunk in enumerate(chunks):
            if self.verbose:
                print(f"[{citation}] chunk {chunk_no + 1}/{len(chunks)}")
            df = self.extract_chunk(prepare_chunk_text(chunk.text), citation, chunk_no)
            if df is not None:
                records.append(df)
        df_interim = pd.concat(records, ignore_index=True) if records else pd.DataFrame()
        filename = f"llm_chain_judge_{citation}.csv"
        if self.output_dir is not None:  # before the postprocessing, to not lose the LLM responses if it fails
            df_interim.to_csv(self.output_dir / f"interim_{filename}", encoding="utf-8", index=False)

        # after the judge, as it compares the values with the wording of the text and can adapt them
        df_doc = df_interim
        if not df_interim.empty:
            df_doc, not_grouped = self.postprocessor.run(df_interim)
            self.not_grouped = pd.concat([self.not_grouped, not_grouped], ignore_index=True)

        if self.output_dir is not None:
            df_doc.to_csv(self.output_dir / filename, encoding="utf-8", index=False)
            pd.DataFrame(self.errors, columns=["citation_id", "chunk_id", "response", "error"]).astype(str).to_csv(
                self.output_dir / "llm_responses_errors.csv",
                encoding="utf-8",
                index=False,
            )
        return df_doc

    def run(self, documents: dict) -> pd.DataFrame:
        """Records of all documents ({name: DoclingDocument})"""
        time0 = time.time()
        results = []
        for doc_no, (name, doclingdoc) in enumerate(documents.items()):
            print(f"\n######## Processing document [{doc_no + 1}/{len(documents)}]: {name} ########")
            df_doc = self.extract_document(name, doclingdoc)
            print(f"{name}: {len(df_doc)} records")
            results.append(df_doc)
        print(f"CI impact extraction took {(time.time() - time0) / 60:.1f} min, {len(self.errors)} chunks skipped due to errors")
        return pd.concat(results, ignore_index=True) if results else pd.DataFrame()
