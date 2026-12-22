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
"""

from types import SimpleNamespace

import pandas as pd
import pytest
import spacy

import src.pipeline as pl
from src.tools import ner


@pytest.fixture
def fake_nlp_model(monkeypatch):
    """Mock of the spaCy model pipeline (spacy_model_pipeline/, not available e.g. on GitHub Actions):
    blank English model + the CI patterns of the project, used by the NER tool get_infrastructure_entities
    """
    nlp = spacy.blank("en")
    ruler = nlp.add_pipe("span_ruler", config={"spans_key": None, "annotate_ents": True, "overwrite": False})
    ruler.from_disk(ner.NER_PATTERNS_DIR)
    monkeypatch.setattr(ner, "get_nlp_model", lambda: nlp)
    return nlp


def test_prepare_chunk_text_restores_abbreviations_only_as_words():
    assert pl.prepare_chunk_text("roads, eg the A1, ie closed; the leg was hurt") == "roads, e.g. the A1, i.e. closed; the leg was hurt"


def test_get_citation():
    assert pl.get_citation("Koks et al 2022 - Brief communication") == "Koks 2022"


class FakeExtract:
    def __init__(self, result):
        self.result, self.calls = result, 0

    def extract(self, text, **kwargs):
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class FakeJudge:
    def judge(self, df, text):
        return df.assign(judge_verdict="correct")


class FakeChunker:
    def __init__(self, texts):
        self.texts = texts

    def chunk(self, dl_doc):
        return [SimpleNamespace(text=t) for t in self.texts]


def records(**kwargs):
    return pd.DataFrame(
        [
            {
                "infrastructure_type": "roads",
                "location": "Berlin",
                "damage": "inundation",
                "societal_impact_amount": None,
                **kwargs,
            }
        ]
    )


def make_pipeline(monkeypatch, result, texts, tmp_path=None):
    monkeypatch.setattr(pl.le, "result_to_dataframe", lambda result: records())
    patterns = pd.DataFrame()
    monkeypatch.setattr(
        pl.pp,
        "group_ci_types",
        lambda df, col, col_grouped, patterns, **kw: df.assign(**{col_grouped: "Transportation"}),
    )
    return pl.CiImpactPipeline(
        FakeChunker(texts),
        FakeExtract(result),
        FakeJudge(),
        ci_patterns=patterns,
        output_dir=tmp_path,
        verbose=False,
    )


def test_pipeline_runs_ner_filter_llm_extractor_and_judge(monkeypatch, tmp_path, fake_nlp_model):
    pipeline = make_pipeline(
        monkeypatch,
        {"is_infrastructure_case": True},
        ["The roads in Berlin were flooded.", "The weather was nice."],
        tmp_path,
    )
    df = pipeline.run({"Koks 2022 - Brief communication": object()})
    assert pipeline.llm_extract.calls == 1  # second chunk has no infrastructure entity (NER pre-filter)
    assert df[["citation_id", "chunk_id", "infrastructure_group", "judge_verdict"]].values.tolist() == [["Koks 2022", 0, "Transportation", "correct"]]
    assert (tmp_path / "llm_chain_judge_Koks 2022.csv").exists()


def test_pipeline_records_llm_errors(monkeypatch, fake_nlp_model):
    pipeline = make_pipeline(monkeypatch, RuntimeError("server down"), ["The roads in Berlin were flooded."])
    df = pipeline.extract_document("Koks 2022 - Brief communication", object())
    assert df.empty
    assert pipeline.errors[0]["error"] == "RuntimeError: server down"


def test_pipeline_saves_records_before_and_after_postprocessing(monkeypatch, tmp_path, fake_nlp_model):
    seen = []

    class RecordingJudge:
        def judge(self, df, text):
            seen.append(df["location"].tolist())
            return df.assign(judge_verdict="adapted", location="Bonn and Cologne")

    df_llm = pd.concat([records(infrastructure_type="theatre"), records(location="the city of Berlin", infrastructure_amount="20,000")], ignore_index=True)
    monkeypatch.setattr(pl.le, "result_to_dataframe", lambda result: df_llm.copy())
    pipeline = pl.CiImpactPipeline(FakeChunker(["The roads were flooded."]), FakeExtract({"is_infrastructure_case": True}), RecordingJudge(), output_dir=tmp_path, verbose=False)
    df = pipeline.extract_document("Koks 2022 - Brief communication", object())

    assert seen == [["the city of Berlin"]]  # only records about CI, with the wording of the text
    assert df["location"].tolist() == ["Bonn", "Cologne"]  # adaptations of the judge are postprocessed
    assert pipeline.not_grouped["infrastructure_type"].tolist() == ["theatre"]

    interim = pd.read_csv(tmp_path / "interim_llm_chain_judge_Koks 2022.csv")
    assert interim["infrastructure_type"].tolist() == ["theatre", "roads"]
    assert interim["location"].tolist() == ["Berlin", "Bonn and Cologne"]
    assert interim["infrastructure_amount"].iloc[1] == "20,000"
    assert "infrastructure_group" not in interim.columns
    final = pd.read_csv(tmp_path / "llm_chain_judge_Koks 2022.csv")
    assert final["location"].tolist() == ["Bonn", "Cologne"]


def test_pipeline_saves_empty_files_for_documents_without_impacts(monkeypatch, tmp_path, fake_nlp_model):
    pipeline = make_pipeline(monkeypatch, {"is_infrastructure_case": False}, ["The roads in Berlin were flooded."], tmp_path)
    assert pipeline.extract_document("Koks 2022 - Brief communication", object()).empty
    assert (tmp_path / "interim_llm_chain_judge_Koks 2022.csv").exists()
    assert (tmp_path / "llm_chain_judge_Koks 2022.csv").exists()
