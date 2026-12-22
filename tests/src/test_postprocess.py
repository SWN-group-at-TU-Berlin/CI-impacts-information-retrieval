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

import numpy as np
import pandas as pd
import pytest

from src import postprocess as pp
from src.models.schemas import InfrastructureCase
from src.tools.ner import load_ci_patterns


def test_split_ci_entities_on_and_or():
    df = pd.DataFrame({"ci": ["roads and bridges", "trains OR buses"]})
    result = pp.split_ci_entities(df, ["ci"])
    assert result["ci"].tolist() == ["roads", "bridges", "trains", "buses"]


def test_split_ci_entities_shared_head_word():
    df = pd.DataFrame({"ci": ["water and gas pipelines", "power or water supply"]})
    result = pp.split_ci_entities(df, ["ci"])
    assert result["ci"].tolist() == [
        "water pipelines",
        "gas pipelines",
        "power supply",
        "water supply",
    ]


def test_split_ci_entities_multiword_parts_not_given_shared_head():
    df = pd.DataFrame({"ci": ["rail lines and local bus services"]})
    result = pp.split_ci_entities(df, ["ci"])
    assert result["ci"].tolist() == ["rail lines", "local bus services"]


def test_split_ci_entities_on_commas():
    df = pd.DataFrame({"ci": ["the N3, N322 and N332 roads", "roads, bridges, and tunnels", "1,000 roads"]})
    result = pp.split_ci_entities(df, ["ci"])
    assert result["ci"].tolist() == ["N3 roads", "N322 roads", "N332 roads", "roads", "bridges", "tunnels", "1,000 roads"]


def test_split_ci_entities_no_split_inside_words():
    df = pd.DataFrame({"ci": ["Anderson road", "  hospital  "]})
    result = pp.split_ci_entities(df, ["ci"])
    assert result["ci"].tolist() == ["Anderson road", "hospital"]


def test_split_ci_entities_keeps_other_columns():
    df = pd.DataFrame({"ci": ["roads and bridges"], "location": ["Berlin"]})
    result = pp.split_ci_entities(df, ["ci"])
    assert result.to_dict("records") == [
        {"ci": "roads", "location": "Berlin"},
        {"ci": "bridges", "location": "Berlin"},
    ]


def test_split_ci_entities_multiple_columns_cross_product():
    df = pd.DataFrame({"ci": ["roads and bridges"], "location": ["Berlin or Hamburg"]})
    result = pp.split_ci_entities(df, ["ci", "location"])
    assert list(zip(result["ci"], result["location"])) == [
        ("roads", "Berlin"),
        ("roads", "Hamburg"),
        ("bridges", "Berlin"),
        ("bridges", "Hamburg"),
    ]


def test_split_ci_entities_missing_and_empty_values_kept_as_nan():
    df = pd.DataFrame({"ci": [np.nan, "", "roads"]})
    result = pp.split_ci_entities(df, ["ci"])
    assert len(result) == 3
    assert result["ci"].iloc[:2].isna().all()
    assert result["ci"].iloc[2] == "roads"


def test_map_damage_to_category():
    assert pp.map_damage_to_category("severely damaged") == "structural_damage"
    assert pp.map_damage_to_category("Outage(s)") == "service_loss"
    assert pp.map_damage_to_category("traffic jam(s)") == "disruption"
    assert pp.map_damage_to_category("repaired") == "restored_recovered"
    assert pp.map_damage_to_category("disruption") == "disruption"  # already a category
    assert pp.map_damage_to_category("unknown damage") is None
    assert pp.map_damage_to_category(np.nan) is None
    assert pp.map_damage_to_category(None) is None


def test_describe_damage_categories():
    text = pp.describe_damage_categories()
    assert len(text.split("\n")) == len(pp.DAMAGE_CATEGORIES)
    assert text.startswith("- structural_damage: physical damage")


def test_postprocess_locations_removes_the_in_and_passing_only_at_the_beginning():
    df = pd.DataFrame(
        {
            "location": [
                "the Ahr valley, Germany",
                "in the Ahr valley",
                "passing Cologne",
                "near the A1",
                "Sinzig (in North Rhine-Westphalia)",
                "roads in Berlin",
                "Bridge passing the Elbe",
                "between the A1 and B2",
                "Theale",
                "Berlin",
            ]
        }
    )
    assert pp.postprocess_locations(df, "location").tolist() == [
        "Ahr valley",
        "Ahr valley",
        "Cologne",
        "A1",
        "Sinzig",
        "roads in Berlin",
        "Bridge passing the Elbe",
        "A1 and B2",
        "Theale",
        "Berlin",
    ]


@pytest.fixture(scope="module")
def postprocessor():
    return pp.Postprocessor(load_ci_patterns())


def make_records(*records):
    """Records as returned by the pipeline, incl. a column with unhashable objects"""
    default = {
        "infrastructure_type": "roads",
        "infrastructure_amount": None,
        "location": "Berlin",
        "damage": "inundation",
        "economic_impact_origin": None,
        "economic_impact_type": None,
        "economic_impact_amount": None,
        "societal_impact_origin": None,
        "societal_impact_type": None,
        "societal_impact_amount": None,
        "secondary_infrastructure_asset": None,
        "has_cascading_impacts": False,
        "assets_org": InfrastructureCase(is_infrastructure_case=True, infrastructure_type="roads"),
        "chunk_text": "text",
    }
    return pd.DataFrame([{**default, **r} for r in records])


def test_postprocessor_missing_values_and_amounts(postprocessor):
    df = make_records(
        {"infrastructure_amount": "20,000", "damage": "NAN", "location": "none"},
        {"infrastructure_amount": "One"},
        {"infrastructure_amount": "1.0"},
        {"infrastructure_amount": "11"},
    )
    df = postprocessor.normalize_amounts(postprocessor.normalize_missing_values(df))
    assert df["infrastructure_amount"].iloc[0] == "20000"
    assert df["infrastructure_amount"].iloc[1:3].isna().all()
    assert df["infrastructure_amount"].iloc[3] == "11"
    assert df.loc[0, ["damage", "location"]].isna().all()


def test_postprocessor_splits_combined_entries_without_mixing_rows(postprocessor):
    df, _ = postprocessor.run(
        make_records(
            {"infrastructure_type": "road and rail network", "location": "Bonn to Koblenz", "has_cascading_impacts": True},
            {"location": "close to Sinzig"},
        )
    )
    assert df[["infrastructure_type", "location", "has_cascading_impacts"]].values.tolist() == [
        ["road network", "Bonn", True],
        ["rail network", "Bonn", True],
        ["road network", "Koblenz", True],
        ["rail network", "Koblenz", True],
        ["roads", "Sinzig", False],
    ]
    assert df["location_orig"].iloc[0] == "Bonn to Koblenz"
    assert df["infrastructure_sector"].notna().all()


def test_postprocessor_drops_unusable_records(postprocessor):
    df, not_ci = postprocessor.run(
        make_records(
            {"infrastructure_type": "theatre"},
            {"location": None},  # kept
            {"location": "central Europe"},
            {"location": "Valencia (Europe)"},
            {"chunk_text": None},
            {},
            {},  # duplicate
        )
    )
    assert not_ci["infrastructure_type"].tolist() == ["theatre"]
    assert len(df) == 2
    assert pd.isna(df["location"].iloc[0])
    assert df["location"].iloc[1] == "Berlin"


@pytest.mark.parametrize(
    "location, expected",
    [
        ("Malaga airport", "Malaga"),
        ("Port of Valencia", "Valencia"),
        ("Valencia port", "Valencia"),
        ("the city of Bonn (Germany)", "Bonn"),
        ("villages around Cologne", "Cologne"),
        ("region of Rheinland-Pfalz", "Rhineland-Palatinate"),
        ("Ahrweiler district", "Ahrweiler"),
        ("Ahrweiler District", "Ahrweiler"),
        ("City of Bonn", "Bonn"),
        ("Maramureş County", "Maramureş"),
        ("B518", "B518"),
        ("the A1 motorway", "A1 motorway"),
        ("Portland", "Portland"),
        ("airport", None),
        (None, None),
    ],
)
def test_postprocessor_clean_locations(postprocessor, location, expected):
    result = postprocessor.clean_locations(make_records({"location": location}))["location"].iloc[0]
    assert pd.isna(result) if expected is None else result == expected


@pytest.mark.parametrize(
    "infrastructure_type, group",
    [
        ("catenary masts", "transport_others"),
        ("access roads", "road_network"),
    ],
)
def test_postprocessor_groups_access_roads_and_catenaries(postprocessor, infrastructure_type, group):
    df = postprocessor.group_ci(make_records({"infrastructure_type": infrastructure_type}), "infrastructure_type", "infrastructure")
    assert df["infrastructure_group"].iloc[0] == group


def test_postprocessor_clean_damages(postprocessor):
    df = postprocessor.clean_damages(make_records({"damage": "dyke break(s)"}, {"damage": None}))
    assert df["damage"].iloc[0] == "dyke breaks"
    assert pd.isna(df["damage"].iloc[1])


def test_postprocessor_cascading_impacts(postprocessor):
    df, _ = postprocessor.run(
        make_records(
            {"secondary_infrastructure_asset": "electricity, roads"},
            {"location": "Bonn", "economic_impact_origin": "repair_recovery_cost", "economic_impact_amount": "5 million"},
            {"location": "Bonn", "societal_impact_type": "people, people", "societal_impact_amount": "3,400"},
        ).assign(has_cascading_impacts=True)
    )
    assert df["secondary_infrastructure_asset"].iloc[0] == "electricity"
    assert df["secondary_infrastructure_sector"].iloc[0] == "Energy"
    # identical to the damaged asset -> cleared incl. group and sector
    assert df.loc[1, ["secondary_infrastructure_asset", "secondary_infrastructure_group", "secondary_infrastructure_sector"]].isna().all()
    # no impact type -> no origin and amount
    assert df.loc[2, ["economic_impact_origin", "economic_impact_amount"]].isna().all()
    assert df.loc[3:, ["societal_impact_type", "societal_impact_amount"]].values.tolist() == [["people", "3400"]]


def test_postprocessor_does_not_change_the_input_and_handles_no_remaining_records(postprocessor):
    df = make_records({"infrastructure_type": "theatre"})
    df_ci, not_ci = postprocessor.run(df)
    assert df_ci.empty
    assert len(not_ci) == 1
    assert df["infrastructure_type"].tolist() == ["theatre"]
    assert "infrastructure_group" not in df.columns


def test_postprocessor_drops_missing_values_in_combined_entries(postprocessor):
    record = {"economic_impact_type": "repair cost, none", "economic_impact_origin": "repair_recovery_cost", "has_cascading_impacts": True}
    df, _ = postprocessor.run(make_records(record))
    assert df[["economic_impact_type", "economic_impact_origin"]].values.tolist() == [["repair cost", "repair_recovery_cost"]]


def test_postprocessor_clears_only_unconfirmed_cascades(postprocessor):
    cascade = {
        "infrastructure_amount": "20",
        "economic_impact_type": "repair cost, price increase",
        "economic_impact_unit": "EUR",
        "environmental_impact_type": "soil",
        "secondary_infrastructure_asset": "electricity",
    }
    df, _ = postprocessor.run(make_records({**cascade, "has_cascading_impacts": False}, {**cascade, "location": "Bonn", "has_cascading_impacts": True}))
    assert df["location"].tolist() == ["Berlin", "Bonn", "Bonn"]
    cascade_columns = [c for c in df.columns if c.startswith(pp.Postprocessor.CASCADE_PREFIXES)]
    assert df.loc[0, cascade_columns].isna().all()
    assert df.loc[0, ["infrastructure_type", "infrastructure_amount", "damage"]].tolist() == ["roads", "20", "inundation"]  # direct impact is kept
    assert df["economic_impact_type"].iloc[1:].tolist() == ["repair cost", "price increase"]
    assert df["secondary_infrastructure_group"].iloc[1:].notna().all()

    assert postprocessor.keep_confirmed_cascades(df)["location"].tolist() == ["Bonn", "Bonn"]
    assert postprocessor.keep_confirmed_cascades(pd.DataFrame()).empty


def test_postprocessor_groups_only_with_ci_type_patterns():
    patterns = pd.DataFrame(
        {
            "label": ["LOC_TYPE", "CI_TYPE", "LOC_TYPE"],
            "pattern": [[{"TEXT": {"REGEX": regex}}] for regex in [".*city.*", ".*bridge.*", ".*river.*"]],
            "subgroup_name": [np.nan, "bridges", np.nan],
            "sector": [np.nan, "Transportation", np.nan],
        }
    )
    df, not_ci = pp.Postprocessor(patterns).filter_ci(make_records({"infrastructure_type": "river bridge"}, {"infrastructure_type": "city"}))
    assert df[["infrastructure_type", "infrastructure_group", "infrastructure_sector"]].values.tolist() == [["river bridge", "bridges", "Transportation"]]
    assert not_ci["infrastructure_type"].tolist() == ["city"]
