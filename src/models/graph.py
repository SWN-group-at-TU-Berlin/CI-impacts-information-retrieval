#!/usr/bin/env python
"""LangGraph workflow of LLM-extractor: nodes, routing and graph structure for the extraction of CI impacts.
The graph is built for a LlmExtract (src/models/llm_extract.py) with build_graph(llm_extract).
"""

__author__ = "Anna Buch, TU Berlin"
__email__ = "anna.buch@tu-berlin.de"

import ast
from functools import partial
from typing import Literal

from langchain_core.messages import HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Send

from src.models.prompts import *  # noqa: F403  prompts of the graph nodes
from src.models.schemas import *  # noqa: F403  output schemas and GraphState
from src.tools.ner import load_ci_patterns

# LLM-extractor used by the graph nodes, set by build_graph()
_llm_extract = None


def structured_llm(schema):
    """LLM-extractor with structured output (see LlmExtract.structured)"""
    return _llm_extract.structured(schema)


def llm_tool():
    """LLM-extractor with the bound NER tool (see LlmExtract.llm_tool)"""
    return _llm_extract.llm_tool


###########################################################################
# Routing
###########################################################################


def should_continue_is_case(state) -> Literal["assets", END]:
    """Route to decide if paragraph text contains infrastructure damages caused by natural hazard"""

    if state["is_infrastructure_case"] is False:
        return END

    return "assets"


def should_continue(state) -> Literal["tools", "extract_asset_information"]:
    """Route to tool handler, or proceed with info-extraction if already conducted tool called"""
    # Get the last message
    print("state", state)
    last_message = state["messages"][-1]
    # If the last message is a tool call, check if it's a Done tool call
    if last_message.tool_calls:
        return "tools"  # run_tool
    # Otherwise, proceed with next node
    return "extract_asset_information"


###########################################################################
# Nodes
###########################################################################


def extract_asset_information(state: GraphState) -> GraphState:
    # Structured-output model
    llm_structured = structured_llm(InfrastructureCases)

    # The ToolNode puts the tool result into the message history
    tool_message = state["messages"][-1]
    assets_list = ast.literal_eval(tool_message.content)  # str -> list

    # remove non-CI types
    ci_patterns = load_ci_patterns()
    assets_list = pp.keep_ci_types(assets_list, ci_patterns)  # (e.g. "24Rhein")
    print("tool_message.content", assets_list)

    messages = [HumanMessage(content=asset_information_prompt.format(text=state["text"], entities=assets_list))]
    result = llm_structured.invoke(messages)
    print("cld:", result)

    i = 0
    while result is None:
        result = llm_structured.invoke(messages)
        try:
            print(f"cld {i}", len(result), result)
        except (TypeError, AttributeError):
            print(f"cld {i}", result)

        if i == 1:
            response_list = []

            llm_structured = structured_llm(InfrastructureCase)

            for asset in assets_list:
                result = llm_structured.invoke([HumanMessage(content=asset_information_prompt.format(text=state["text"], entities=asset))])
                print(f"cld response for {asset}:", result)
                try:
                    response_list.append(result)
                except AttributeError:
                    pass  # avoid to concate enties without Infrastructure case

            # postprocess
            response_list = [x for x in response_list if x is not None]  # keep only InfrastructureCase entries
            result = InfrastructureCases(cases=response_list)

            print("response_list", result)
            return {"assets_org": result, "infrastructure_cases": result}
        i += 1

    return {
        "assets_org": result,
        "infrastructure_cases": result,
    }


def extract_assets(state):
    messages = state.get("messages", [])

    if not messages:
        messages = [HumanMessage(content=asset_prompt.format(text=state["text"]))]

    result = llm_tool().invoke(messages)

    i = 0
    while not result.tool_calls or len(result.tool_calls) == 0:
        print(f"⚠️ No tool calls were returned by the model.Trying again [{i}]")
        result = llm_tool().invoke(messages)
        if i == 5:
            return None
        i += 1

    print("Tool call:", result.tool_calls)

    print("asset m", messages)
    print("asset ", result)

    # NOTE ToolNode expects a list of messages, thus state["assets"] = result does not work
    return {"messages": [result]}


def determine_infrastructure_case(state):
    llm_structured = structured_llm(InfrastructureCase)

    messages = [HumanMessage(content=is_case_prompt.format(text=state["text"]))]

    result = llm_structured.invoke(messages)
    print("is CI Damage", result.is_infrastructure_case)

    return {"is_infrastructure_case": result.is_infrastructure_case}


MAX_DETECTION_ATTEMPTS = 3

# extraction node of each cascading impact type -> its detection (field of CascadingImpactDetection, also the key in GraphState)
CASCADE_TYPES = {
    "economic_impacts": "has_economic_impacts",
    "societal_impacts": "has_societal_impacts",
    "environmental_impacts": "has_environmental_impacts",
    "secondary_infrastructure_impacts": "has_secondary_infrastructure_impacts",
}


def format_ci_damage(case) -> str:
    """One infrastructure case as given to the cascade detection, e.g. 'infrastructure_type="roads", location="Berlin", damage="inundation"'"""
    fields = ("infrastructure_type", "infrastructure_name", "location", "damage")
    return ", ".join(f'{field}="{getattr(case, field)}"' for field in fields if getattr(case, field, None))


def detect_cascade(state, flag: str) -> GraphState:
    """Detection node of one cascading impact type (e.g. flag='has_societal_impacts', bound with functools.partial in build_graph()),
    started by Send() from route_cascade_detections(). Zero-shot question per infrastructure case (record of infrastructure_type, location
    and damage), one LLM call per case. Returns {flag: [True/False per case]}, None for a case without valid answer after MAX_DETECTION_ATTEMPTS.
    """
    llm_structured = structured_llm(detection_schema(flag))
    detections = []
    for case in state["ci_damages"]:
        messages = [HumanMessage(content=prompt_has_cascade.format(question=cascade_question(flag), text=state["text"], ci_damage=format_ci_damage(case)))]
        result = None
        for _ in range(MAX_DETECTION_ATTEMPTS):
            result = llm_structured.invoke(messages)
            if result is not None:
                break
        detections.append(getattr(result, flag) if result is not None else None)
    print(flag, list(zip(map(format_ci_damage, state["ci_damages"]), detections)))
    return {flag: detections}


# extraction node of each cascading impact type -> structured output and prompt
CASCADE_EXTRACTORS = {
    "economic_impacts": (EconomicImpacts, economic_impact_prompt),
    "societal_impacts": (SocietalImpacts, societal_impact_prompt),
    "environmental_impacts": (EnvironmentalImpacts, environmental_impact_prompt),
    "secondary_infrastructure_impacts": (SecondaryInfrastructureImpacts, infrastructure_impact_prompt),
}


def extract_cascade(state, node: str) -> GraphState:
    """Extraction node of one cascading impact type (node bound with functools.partial in build_graph()) for ONE infrastructure case,
    started by Send() from route_cascade_extraction(). The TEXT is the whole chunk, CI_DAMAGES only this case.
    Returns {node: [(case index, impact), ...]}, empty if no impact or no valid answer.
    """
    schema, prompt = CASCADE_EXTRACTORS[node]
    result = structured_llm(schema).invoke([HumanMessage(content=prompt.format(text=state["text"], ci_damages=state["ci_damages"]))])
    impacts = result.impacts if result is not None else []
    print(node, format_ci_damage(state["ci_damages"][0]), impacts)
    return {node: [(state["case_index"], impact) for impact in impacts]}


def route_cascade_detections(state: GraphState):
    """Start the detection of the four cascading impact types in parallel, END if there are no infrastructure cases"""
    cases = state["infrastructure_cases"].cases
    if not cases:
        return END
    return [Send(f"detect_{node}", {"text": state["text"], "ci_damages": cases}) for node in CASCADE_TYPES]


def route_cascade_extraction(state: GraphState, node: str, flag: str):
    """Route after the detection of one cascading impact type (node and flag bound with functools.partial in build_graph()):
    one extraction per infrastructure case for which the type was detected (True) or the detection has no valid answer (None),
    END if it was rejected (False) for all of them.
    """
    cases = state["infrastructure_cases"].cases
    detections = state.get(flag) or [None] * len(cases)
    sends = [
        Send(node, {"text": state["text"], "ci_damages": [case], "case_index": case_index})
        for case_index, (case, detected) in enumerate(zip(cases, detections))
        if detected is not False
    ]
    return sends or END


###########################################################################
# Graph
###########################################################################


def build_graph(llm_extract):
    """Build and compile the LangGraph workflow of LLM-extractor for the given LlmExtract (src/models/llm_extract.py).
    The graph is also stored as llm_extract.graph, run it with llm_extract.extract(text).

    NOTE NIviDiA API LIMIT: dont do parallel specialist calls, or parallel nodes
    "hitting concurrency limits. You could deliberately make the two specialist agents sequential if rate/concurrency limits become a problem."
    """
    global _llm_extract
    _llm_extract = llm_extract

    builder = StateGraph(GraphState)

    builder.add_node("is_infrastructure_case", determine_infrastructure_case)
    builder.add_node("assets", extract_assets)
    builder.add_node("tools", ToolNode(llm_extract.tools))
    builder.add_node("extract_asset_information", extract_asset_information)
    for node, flag in CASCADE_TYPES.items():
        builder.add_node(f"detect_{node}", partial(detect_cascade, flag=flag))
    for node in CASCADE_EXTRACTORS:
        builder.add_node(node, partial(extract_cascade, node=node))

    # Set arcs
    builder.set_entry_point("is_infrastructure_case")
    builder.add_conditional_edges("is_infrastructure_case", should_continue_is_case, ["assets", END])
    builder.add_conditional_edges("assets", should_continue, ["tools", "extract_asset_information"])
    builder.add_edge("tools", "extract_asset_information")
    # Cascading-impacts
    # each impact type: detection per infrastructure case (parallel, Send) -> extraction of the detected cases only
    builder.add_conditional_edges("extract_asset_information", route_cascade_detections, [f"detect_{node}" for node in CASCADE_TYPES] + [END])
    for node, flag in CASCADE_TYPES.items():
        builder.add_conditional_edges(f"detect_{node}", partial(route_cascade_extraction, node=node, flag=flag), [node, END])

    return llm_extract.compile(builder)
