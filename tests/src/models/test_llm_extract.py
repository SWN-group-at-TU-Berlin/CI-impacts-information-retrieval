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
from typing import Literal

import pandas as pd
import pytest
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from src.models import llm_extract as le
from src.models import llm_judge as lj


class FakeLLM:
    """Chat model returning the given contents in turn"""

    def __init__(self, contents=()):
        self.contents = list(contents)
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        content = self.contents.pop(0)
        if isinstance(content, Exception):
            raise content
        return SimpleNamespace(content=content, response_metadata={"finish_reason": "stop"})

    def bind_tools(self, tools, **kwargs):
        return SimpleNamespace(tools=tools, kwargs=kwargs)


class FakeGraph:
    def __init__(self, results):
        self.results = list(results)
        self.calls = 0

    def invoke(self, state):
        self.calls += 1
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return {**state, **result}


def make_extraction(results):
    extraction = le.LlmExtract("m", "url", "key", tools=["ner_tool"], llm=FakeLLM())
    extraction.graph = FakeGraph(results)
    return extraction


def test_ci_extraction_binds_tools():
    extraction = le.LlmExtract("m", "url", "key", tools=["ner_tool"], llm=FakeLLM())
    assert extraction.llm_tool.tools == ["ner_tool"]
    assert extraction.llm_tool.kwargs == {
        "tool_choice": "any",
        "parallel_tool_calls": False,
    }


def test_ci_extraction_extract_retries_other_errors():
    extraction = make_extraction([ConnectionError("server down"), {"is_infrastructure_case": True}])
    result = extraction.extract("text", max_retries=1, retry_wait=0)
    assert result == {"text": "text", "is_infrastructure_case": True}
    assert extraction.graph.calls == 2


def test_ci_extraction_extract_does_not_retry_length_limit():
    extraction = make_extraction([le.LengthLimitError("max_tokens"), {}])
    with pytest.raises(le.LengthLimitError):
        extraction.extract("text", max_retries=1, retry_wait=0)
    assert extraction.graph.calls == 1


def test_ci_extraction_extract_requires_compiled_graph():
    with pytest.raises(AssertionError):
        le.LlmExtract("m", "url", "key", llm=FakeLLM()).extract("text")


class Case(BaseModel):
    ci_asset: str = Field(description="Damaged infrastructure asset.")
    damage: Literal[None, "inundation", "disruption"] | None = Field(default=None, description="Damage category.")


JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "FIELD RULES:\n{field_rules}"),
        ("human", "TEXT:\n{text}\nNER: {ner_entities}\nRECORDS:\n{records}"),
    ]
)


def make_judge(contents, **kwargs):
    return lj.LlmJudge(
        "m",
        "url",
        "key",
        prompt=JUDGE_PROMPT,
        field_schema={
            "infrastructure_type": (Case, "ci_asset"),
            "damage": (Case, "damage"),
        },
        extra_rules={"damage": ["Use null if no damage is stated."]},
        llm=FakeLLM(contents),
        retry_wait=0,
        **kwargs,
    )


def test_ci_judge_field_rules_and_allowed_values():
    judge = make_judge([])
    assert judge.allowed_values == {"damage": ["inundation", "disruption"]}
    assert "- Allowed values (or null): inundation, disruption" in judge.field_rules
    assert "- Use null if no damage is stated." in judge.field_rules


def test_ci_judge_judges_in_batches():
    df = pd.DataFrame(
        {
            "infrastructure_type": ["roads", "bridges", "rail"],
            "damage": ["inundation"] * 3,
        }
    )
    contents = [
        '[{"record_id": 0, "verdict": "correct"}, {"record_id": 1, "verdict": "adapted", "adapted_fields": {"damage": "disruption"}}]',
        '[{"record_id": 0, "verdict": "false"}]',
    ]
    judge = make_judge(contents, batch_size=2)
    df_judged = judge.judge(df, "Roads were flooded. Bridges were closed. Rail is fine.")
    assert judge.llm.calls == 2
    assert df_judged["judge_verdict"].tolist() == ["correct", "adapted", "false"]
    assert df_judged["damage"].tolist() == ["inundation", "disruption", "inundation"]


def test_ci_judge_is_skipped_after_consecutive_failures():
    df = pd.DataFrame({"infrastructure_type": ["roads"], "damage": ["inundation"]})
    judge = make_judge([ValueError("down")] * 4, max_consecutive_failures=2, max_retries=0)
    for _ in range(3):
        df_judged = judge.judge(df, "Roads were flooded.")
    assert judge.llm.calls == 2  # third chunk is skipped
    assert judge.is_skipped
    assert df_judged["judge_verdict"].tolist() == [lj.NOT_JUDGED]
    judge.reset()
    assert not judge.is_skipped


def test_build_graph_compiles_with_ner_tool():
    from src.models import graph as lg
    from src.tools.ner import get_infrastructure_entities

    extraction = le.LlmExtract("m", "url", "key", tools=[get_infrastructure_entities], llm=FakeLLM())
    graph = lg.build_graph(extraction)
    assert extraction.graph is graph
    assert {
        "is_infrastructure_case",
        "assets",
        "tools",
        "extract_asset_information",
        "detect_cascading_impacts",
        "economic_impacts",
        "societal_impacts",
        "secondary_infrastructure_impacts",
        "environmental_impacts",
    } <= set(graph.nodes)


def test_infrastructure_case_fields_are_named_as_record_columns():
    from src.models.schemas import JUDGE_FIELD_SCHEMA, InfrastructureCase

    case = InfrastructureCase(
        is_infrastructure_case=True,
        infrastructure_type="roads",
        location="Berlin",
        damage="flooded",
    )
    assert case.damage == "inundation"  # free-text damage mapped to its category
    for column in [
        "infrastructure_type",
        "infrastructure_amount",
        "infrastructure_name",
    ]:
        assert column in InfrastructureCase.model_fields
        assert JUDGE_FIELD_SCHEMA[column] == (InfrastructureCase, column)


def test_prompts_ask_for_road_names():
    from src.models import prompts as pr

    text = pr.asset_information_prompt.format(text="The MA21 was flooded.", entities=[])
    assert "Only for roads" in text
    assert 'infrastructure_type="highway", infrastructure_amount=None, infrastructure_name="A1"' in text
    assert "The MA21 was flooded." in text
    assert not any("road name" in rule for rule in pr.location_rules)  # no location rules for the judge
    assert any("road type" in rule for rule in pr.JUDGE_EXTRA_RULES["infrastructure_type"])


@pytest.mark.parametrize(
    "source_asset, expected",
    [
        ("highway", [True, False, False]),  # type of the record
        ("the A1 highway", [True, False, False]),  # name of the record
        ("N322 roads", [False, True, False]),  # one of several names
        ("A11 highway", [False, False, False]),
        ("bridges", [False, False, True]),
    ],
)
def test_match_assets_by_type_or_name(source_asset, expected):
    df = pd.DataFrame({"infrastructure_type": ["highway", "roads", "bridges"], "infrastructure_name": ["A1", "N3, N322 and N332", None]})
    df["_asset_normalized"] = df["infrastructure_type"].apply(le.normalize_asset)
    assert le.match_assets(df, le.normalize_asset(source_asset)).tolist() == expected


@pytest.mark.parametrize("n_empty, expected_calls, expected_flag", [(0, 1, True), (4, 5, True), (100, 5, None)])
def test_detect_cascade_is_skipped_after_max_tries(monkeypatch, n_empty, expected_calls, expected_flag):
    from src.models import graph as lg

    calls = []

    def fake_structured_llm(schema):
        def invoke(messages):
            calls.append(messages)
            return None if len(calls) <= n_empty else schema(has_cascading_impacts=True)

        return SimpleNamespace(invoke=invoke)

    monkeypatch.setattr(lg, "structured_llm", fake_structured_llm)
    result = lg.detect_cascade({"text": "The road was flooded.", "infrastructure_cases": SimpleNamespace(cases=[])})
    assert len(calls) == expected_calls
    assert result["has_cascading_impacts"].has_cascading_impacts is expected_flag
