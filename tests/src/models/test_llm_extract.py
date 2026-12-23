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
        "detect_economic_impacts",
        "detect_societal_impacts",
        "detect_environmental_impacts",
        "detect_secondary_infrastructure_impacts",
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


def _cases():
    from src.models.schemas import InfrastructureCase

    return [
        InfrastructureCase(is_infrastructure_case=True, infrastructure_type="roads", location="Bonn", damage="flooded"),
        InfrastructureCase(is_infrastructure_case=True, infrastructure_type="bridge", location="Ahr", damage="collapsed"),
    ]


def test_detect_cascade_asks_one_question_per_infrastructure_case(monkeypatch):
    from src.models import graph as lg
    from src.models.schemas import detection_schema

    schema = detection_schema("has_societal_impacts")
    answers = [schema(has_societal_impacts=True), None, None, None]  # 2nd case: no valid answer within MAX_DETECTION_ATTEMPTS
    prompts = []

    def invoke(messages):
        prompts.append(messages[0].content)
        return answers.pop(0)

    monkeypatch.setattr(lg, "structured_llm", lambda schema: SimpleNamespace(invoke=invoke))
    state = lg.detect_cascade({"text": "text", "ci_damages": _cases()}, flag="has_societal_impacts")

    assert state == {"has_societal_impacts": [True, None]}
    assert len(prompts) == 1 + lg.MAX_DETECTION_ATTEMPTS
    assert 'CI_DAMAGE: infrastructure_type="roads", location="Bonn", damage="inundation"' in prompts[0]
    assert "non-monetary consequence for people" in prompts[0]  # only the question of this type
    assert "natural environment" not in prompts[0]


def test_cascade_routing_extracts_only_detected_cases():
    from langgraph.graph import END

    from src.models import graph as lg
    from src.models.schemas import InfrastructureCases

    state = {"text": "text", "infrastructure_cases": InfrastructureCases(cases=_cases())}
    sends = lg.route_cascade_detections(state)
    assert [send.node for send in sends] == ["detect_economic_impacts", "detect_societal_impacts", "detect_environmental_impacts", "detect_secondary_infrastructure_impacts"]
    assert lg.route_cascade_detections({**state, "infrastructure_cases": InfrastructureCases(cases=[])}) == END

    # one extraction per case detected as True or without valid detection (None), with only this case
    sends = lg.route_cascade_extraction({**state, "has_societal_impacts": [None, True]}, node="societal_impacts", flag="has_societal_impacts")
    assert [(send.node, send.arg["case_index"], [c.infrastructure_type for c in send.arg["ci_damages"]]) for send in sends] == [
        ("societal_impacts", 0, ["roads"]),
        ("societal_impacts", 1, ["bridge"]),
    ]
    sends = lg.route_cascade_extraction({**state, "has_societal_impacts": [False, None]}, node="societal_impacts", flag="has_societal_impacts")
    assert [send.arg["case_index"] for send in sends] == [1]
    assert lg.route_cascade_extraction({**state, "has_societal_impacts": [False, False]}, node="societal_impacts", flag="has_societal_impacts") == END


def test_cascade_part_of_graph_assigns_impacts_to_their_case(monkeypatch):
    """Detection and extraction nodes with the edges of build_graph(): parallel calls per case, impacts joined by the reducers of GraphState"""
    from functools import partial

    from langgraph.graph import END, StateGraph

    from src.models import graph as lg
    from src.models.schemas import GraphState, InfrastructureCase, InfrastructureCases, SocietalImpact

    # same infrastructure type twice: the impact of the Bonn roads must not be assigned to the Cologne roads
    cases = [
        InfrastructureCase(is_infrastructure_case=True, infrastructure_type="roads", location="Bonn", damage="flooded"),
        InfrastructureCase(is_infrastructure_case=True, infrastructure_type="roads", location="Cologne", damage="flooded"),
    ]

    def fake_structured_llm(schema):
        fields = list(schema.model_fields)
        if fields != ["impacts"]:  # detection: only societal impacts of the Bonn roads
            flag = fields[0]
            return SimpleNamespace(invoke=lambda messages: schema(**{flag: flag == "has_societal_impacts" and "Bonn" in messages[0].content.split("CI_DAMAGE:")[-1]}))
        impact = SocietalImpact(source_asset="roads", impact_type="residents", amount="200")
        return SimpleNamespace(invoke=lambda messages: schema(impacts=[impact] if schema.__name__ == "SocietalImpacts" else []))

    monkeypatch.setattr(lg, "structured_llm", fake_structured_llm)
    builder = StateGraph(GraphState)
    builder.add_node("start", lambda state: {"infrastructure_cases": InfrastructureCases(cases=cases), "assets_org": InfrastructureCases(cases=cases)})
    for node, flag in lg.CASCADE_TYPES.items():
        builder.add_node(f"detect_{node}", partial(lg.detect_cascade, flag=flag))
        builder.add_node(node, partial(lg.extract_cascade, node=node))
        builder.add_conditional_edges(f"detect_{node}", partial(lg.route_cascade_extraction, node=node, flag=flag), [node, END])
    builder.set_entry_point("start")
    builder.add_conditional_edges("start", lg.route_cascade_detections, [f"detect_{node}" for node in lg.CASCADE_TYPES] + [END])
    result = builder.compile().invoke({"text": "The flooded roads in Bonn left 200 residents unable to travel. Roads in Cologne were flooded."})

    assert result["has_societal_impacts"] == [True, False]
    assert [case_index for case_index, _ in result["societal_impacts"]] == [0]
    df = le.result_to_dataframe(result)
    assert df[["location", "societal_impact_type", "societal_impact_amount"]].values.tolist() == [["Bonn", "people", "200"], ["Cologne", "", ""]]


def test_result_to_dataframe_has_one_detection_per_type_and_case():
    from src.models.schemas import InfrastructureCases

    cases = InfrastructureCases(cases=_cases())
    result = {"infrastructure_cases": cases, "assets_org": cases, "has_societal_impacts": [True, None], "has_economic_impacts": [False, None]}
    df = le.result_to_dataframe(result)
    assert df[["has_societal_impacts", "has_economic_impacts"]].values.tolist() == [[True, False], [None, None]]
    assert "has_cascading_impacts" not in df.columns
    assert df["has_environmental_impacts"].isna().all()  # type not detected (e.g. older graph results)
