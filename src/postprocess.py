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

Postprocess LLM responses
"""

import re

import numpy as np
import pandas as pd

import src.evaluation as ev
from src.settings import init_logger

logger = init_logger(__name__)


# General damage categories of an infrastructure asset (InfrastructureCase.damage), ordered from most to least severe,
# each with a short definition and the detailed damage keywords it replaces
DAMAGE_CATEGORIES = {
    "structural_damage": {
        "definition": "physical damage to or destruction of the asset itself",
        "keywords": [
            "damaged",
            "severely damaged",
            "highly damaged",
            "destroyed",
            "largely destroyed",
            "heavily destroyed",
            "dam failure(s)",
            "dyke break(s)",
            "dike break(s)",
            "breached dike(s)",
            "broken embankment(s)",
            "derailed",
        ],
    },
    "inundation": {
        "definition": "the asset is flooded or covered by water",
        "keywords": ["flooded", "inundated", "water on"],
    },
    "contamination": {
        "definition": "the asset or its service (e.g. drinking water) is contaminated or polluted",
        "keywords": ["contaminated", "polluted"],
    },
    "service_loss": {
        "definition": "the service (only water/wastewater/telecommunication/IT/energy/gas) provided by the asset is lost or the assets' capacity is limited or exceeded, e.g. outage, blackout, overloaded/overwhelmed, congested network(s), supply of water, electricity or gas",
        "keywords": [
            "outage(s)",
            "blackout",
            "loss of water/electricity/gas/telecommunication/it",
            "no supply",
            "limited/exceeded capacity",
            "overwhelmed",
            "overheated",
            "left without water/electricity/gas/telecommunication/it",
            "failure(s)",
        ],
    },
    "obstruction": {
        "definition": "the asset is obstructed by debris or trees",
        "keywords": [
            "obstruction",
            "debris",
            "debris on",
            "fallen tree(s)",
            "broken tree(s)",
            "overturned tree(s)",
            "uprooted tree(s)",
            "felled tree(s)",
        ],
    },
    "disruption": {
        "definition": "the operation of the asset (only transportation) is disrupted, restricted, or stopped, e.g. closures, blockages, delays, cancellations, traffic jams",
        "keywords": [
            "disrupted",
            "blocked",
            "impassable",
            "partly closed",
            "closed",
            "closure(s)",
            "(partly) out of service",
            "cut off",
            "traffic jam(s)",
            "traffic disruption(s)",
            "traffic congestion(s)",
            "delay(s)",
            "flight delay(s)",
            "train delay(s)",
            "train failure(s)",
            "cancellation(s)",
            "canceled",
        ],
    },
    "affected": {
        "definition": "the asset is reported as (indirectly) affected or impacted without further details, or reported as (indirectly) affected/impacted by a hazard (e.g., fire, wind, flood, heat, drought) without further details",
        "keywords": ["affected", "affected by a hazard", "indirectly affected"],
    },
    "restored_recovered": {
        "definition": "the asset or its service is restored, repaired, rebuilt or reconnected",
        "keywords": [
            "re-established",
            "reestablished",
            "restored",
            "reconnected",
            "rebuild",
            "repaired",
            "debris removal",
        ],
    },
}

_DAMAGE_KEYWORD_TO_CATEGORY = {keyword: category for category, entry in DAMAGE_CATEGORIES.items() for keyword in entry["keywords"]}


def describe_damage_categories() -> str:
    """Damage categories with definition and examples, one per line (e.g. for prompts and schema descriptions)."""
    return "\n".join(f"- {category}: {entry['definition']} (e.g. {', '.join(entry['keywords'])})" for category, entry in DAMAGE_CATEGORIES.items())


def map_damage_to_category(damage: object) -> str | None:
    """Map a detailed damage keyword to its general damage category, e.g. "severely damaged" -> "structural_damage".
    Values that are already a category are returned unchanged, unknown values and NaN give None.
    """
    if damage is None or (isinstance(damage, float) and pd.isna(damage)):
        return None
    damage = str(damage).strip().lower()
    if damage in DAMAGE_CATEGORIES:
        return damage
    return _DAMAGE_KEYWORD_TO_CATEGORY.get(damage)


def keep_ci_types(ci_list: list, ci_patterns: pd.DataFrame) -> list:
    """Keep the entries of ci_list which match at least one CI pattern"""
    # load regular expressions and subgroups from NER patterns as dict
    regexes_1 = [{ci_patterns["pattern"][i][0]["TEXT"]["REGEX"]: ci_patterns["subgroup_name"][i]} for i in range(len(ci_patterns)) if len(ci_patterns["pattern"][i]) == 1]
    # for all special cases with "LOWER"-pattern
    regexes_2 = [
        {ci_patterns["pattern"][i][0]["TEXT"]["REGEX"] + " " + ci_patterns["pattern"][i][1]["LOWER"]: ci_patterns["subgroup_name"][i]}
        for i in range(len(ci_patterns))
        if len(ci_patterns["pattern"][i]) == 2
    ]
    regexes = regexes_1 + regexes_2
    # TODO condense function - rmeove redundance to group_ci_types()

    patterns = [next(iter(r)) for r in regexes]

    # Keep elements matching at least one regex
    ci_list = [x for x in ci_list if any(re.match(pattern, x) for pattern in patterns)]

    return ci_list


def group_ci_types(
    df: pd.DataFrame,
    col_type: str,
    col_grouped: str,
    ci_patterns: pd.DataFrame,
    grouping_scheme: str = "subgroup_name",
) -> pd.DataFrame:
    """Write the grouping_scheme value of the CI pattern matching col_type into col_grouped, records without match keep their value.
    Modifies df in place, col_type and col_grouped are converted to strings.
    """
    # load regular expressions and subgroups from NER patterns as dict
    regexes_1 = [{ci_patterns["pattern"][i][0]["TEXT"]["REGEX"]: ci_patterns[grouping_scheme][i]} for i in range(len(ci_patterns)) if len(ci_patterns["pattern"][i]) == 1]
    # for all special cases with "LOWER"-pattern
    regexes_2 = [
        {ci_patterns["pattern"][i][0]["TEXT"]["REGEX"] + " " + ci_patterns["pattern"][i][1]["LOWER"]: ci_patterns[grouping_scheme][i]}
        for i in range(len(ci_patterns))
        if len(ci_patterns["pattern"][i]) == 2
    ]
    regexes = regexes_1 + regexes_2

    # records which match no CI pattern keep an empty group (NaN)
    if col_grouped not in df.columns:
        df[col_grouped] = None

    for i, r in enumerate(regexes):
        # get regex pattern for CI type (key) and its subgroup (value)
        # NOTE, nice shortcut: get key containing regex by unpacking each dict into list, then get key
        pattern = [*r][0]
        subgroup = r[pattern]

        # assign subgroups to CI records, na=False to remove all records which not match patterns
        df[[col_type, col_grouped]] = df[[col_type, col_grouped]].astype(str)
        mask = is_ci_entity(df[col_type], pattern)
        df.loc[mask, col_grouped] = subgroup

    return df


def is_ci_entity(ci_entity: pd.Series, regex_pattern: str) -> pd.Series:
    """Returns boolean mask where records in pd.Series are a certain CI type based on regex pattern"""
    return ci_entity.str.match(regex_pattern)


def postprocess_locations(df: pd.DataFrame, location_col: str) -> pd.Series:
    """Remove surrounding text for locations"""
    # TODO condense function

    cleanup_patterns = [r"\(", ", "]
    for i in cleanup_patterns:
        # rm text after opening brackets, e.g. "Ahr valley (Germany)" --> "Ahr valley"
        df[location_col] = df[location_col].str.split(i, regex=True).str[0].str.strip()

    # remove all remaining brackets and commas
    # set this after cleaning up "( " and ", " as it otherwise would take the later location
    df[location_col] = df[location_col].replace(r"[\(\),]", " ", regex=True).str.strip()

    ## remove "near ", "close to", "the ", "in ", "passing ", ... only at the beginning of the location (also several, e.g. "in the Ahr valley"),
    ## within the location the text stays unchanged (e.g. "roads in Berlin"), and final double whitespace
    df[location_col] = (
        df[location_col]
        .str.replace(
            r"^(?:near |between |close to |parts of |direction of |passing |along |the |in )+",
            " ",
            regex=True,
        )
        .str.strip()
    )
    df[location_col] = df[location_col].str.replace("  ", " ").str.strip()

    return df[location_col]


def split_text_into_multiple_rows(df: pd.DataFrame, column: str, split_at: str = " and ") -> pd.DataFrame:
    """Split the text in column at split_at (regex) into multiple rows and remove duplicate rows"""
    # split CIs and LOCs with "and" into multiple rows
    # NOTE: Removes info from CI - drops info if CI is singular o plural (e.g, road and railway infrastrcutre --> "road", "railway infrastructure")
    try:
        df[column] = df[column].str.split(rf"{split_at}")
        df_e = df.explode(column=column)
        df_e = df_e.drop_duplicates().reset_index(drop=True)
    except (TypeError, AttributeError):
        ## explode lists to string
        df_e = df.explode(column).astype(str)
        df_e[column] = df_e[column].str.split(split_at).explode(column)
        df_e = df_e.drop_duplicates()
    return df_e


def split_ci_entities(
    df: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """Split entries at 'and', 'or' and commas; expand the resulting entities into separate rows."""

    df = df.copy()

    def split_entity_string(text: object) -> list[str]:
        """Entities of one entry, an empty list for missing or empty values"""
        if pd.isna(text):
            return []

        text = str(text).strip()

        if not text:
            return []

        # Split on standalone "and" / "or" and on commas followed by a space (not "1,000 roads")
        parts = [part for part in re.split(r"\s*,\s+(?:(?:and|or)\s+)?|\s+(?:and|or)\s+", text, flags=re.IGNORECASE) if part.strip()]

        if len(parts) == 1:
            return [text]

        # without article, e.g. "the N3, N322 and N332 roads" -> "N3 roads", "N322 roads", "N332 roads"
        parts = [re.sub(r"^the\s+", "", part.strip(), flags=re.IGNORECASE) for part in parts]

        # Handle shared final word, e.g. "water and gas pipelines" -> "water pipelines", "gas pipelines".
        # Only single-word parts are treated as modifiers of the shared head; multi-word parts
        # are complete entities already, e.g. "rail lines and local bus services"
        right_words = parts[-1].split()

        if len(right_words) >= 2:
            shared_head = right_words[-1]

            parts = [(f"{part} {shared_head}" if len(part.split()) == 1 and part.lower() != shared_head.lower() else part) for part in parts[:-1]] + [parts[-1]]

        return parts

    # Split each requested column
    for column in columns:
        df[column] = df[column].apply(split_entity_string)

    # Explode each column sequentially
    for column in columns:
        df = df.explode(column, ignore_index=True)

    return df


def remove_amounts_not_in_text(
    df: pd.DataFrame,
    amount_column: str = "societal_impact_amount",
    text_column: str = "chunk_text",
) -> pd.DataFrame:
    """Set amounts to NaN when one of their numbers does not occur in the text, i.e. likely hallucinated or calculated by the LLM.
    Numbers are compared after ev.normalize_numbers, e.g. "20,000" (amount) <-> "20 000" (text).
    Amounts without digits (e.g. "thousands") are kept, number words are not converted, e.g. "1,500,000" <-> "1.5 million" is removed.
    """
    df = df.copy()

    def not_in_text(amount: object, text: str) -> bool:
        """True if a number of amount does not occur in text, False for missing amounts"""
        if ev.is_missing_impact(amount):
            return False
        return not set(ev.extract_numbers(amount)) <= set(ev.extract_numbers(text))

    # boolean mask instead of index labels, the index is not unique after splitting entries into multiple rows
    mask = np.array(
        [not_in_text(amount, text) for amount, text in zip(df[amount_column], df[text_column])],
        dtype=bool,
    )
    if mask.any():
        logger.info(f"Removing {mask.sum()} {amount_column} entries, their numbers do not occur in {text_column}: {df.loc[mask, amount_column].tolist()}")
    df.loc[mask, amount_column] = np.nan

    return df


class Postprocessor:
    """Postprocessing of the records extracted by the LLMs (one row per infrastructure case).

    filter_ci() groups the CI types and separates records which are not about CI, it is also used to select the records for the LLM-as-a-judge.
    run() applies all postprocessing steps. It is used after the judge, as the judge compares the values with the text
    (e.g. "20,000" must not be changed to "20000" before) and can adapt them.

    usage:
        postprocessor = Postprocessor(ci_patterns)
        df_records, df_not_ci = postprocessor.run(df_records)
        df_cascades = postprocessor.keep_confirmed_cascades(df_records)
    """

    MISSING_VALUES = ("", "nan", "none")
    AMOUNT_COLUMNS = ("infrastructure_amount", "economic_impact_amount", "societal_impact_amount")
    CASCADE_PREFIXES = ("economic_impact_", "societal_impact_", "environmental_impact_", "secondary_infrastructure_")
    # columns of the cascading impacts which can hold several comma-separated values
    CASCADE_LIST_COLUMNS = (
        "economic_impact_origin",
        "economic_impact_type",
        "societal_impact_origin",
        "societal_impact_type",
        "secondary_infrastructure_asset",
    )

    # "close to" is no separator, it is removed in clean_locations()
    LOCATION_SEPARATORS = r" and | or | near |(?<!\bclose )\bto |, |; "
    DAMAGE_SEPARATORS = r" and | or |, |; "

    # TODO convert the hardcoded removals to rules, check which ones are already addressed by previous cleaning steps (e.g handling of speical characters, such as ş, á)
    # (pattern, replacement), applied in this order
    LOCATION_REPLACEMENTS = (
        (r"\b[Aa]irports?\b", " "),  # "Malaga airport" -> "Malaga"
        (r"^[Pp]ort of ", ""),
        (r"\s+[Pp]orts?\b", ""),
        (r"\b(?:[Cc]ity|[Tt]own) of ", ""),
        (r"\b[Vv]illages (?:around|of) ", ""),
        (r"\bof ", ""),
        (r"\b[Rr]egion ", ""),
        (r"\b(?:[Cc]ity|[Dd]istrict)\b", ""),
        (r"\s+basin\b", ""),
        (r"\bsuch as ", " "),
        # harmonise spellings
        (r"Mar amureş\b", "Maramureş"),
        (r"Maramureş(?: Depression| County)+", "Maramureş"),
        (r"Rheinland-Pfalz|RhinelandPalatinate", "Rhineland-Palatinate"),
        (r"\s+", " "),
    )

    def __init__(self, ci_patterns: pd.DataFrame) -> None:
        # load ner-patterns only for CI-type, not LOC-type
        if "label" in ci_patterns.columns:
            ci_patterns = ci_patterns[ci_patterns["label"] == "CI_TYPE"].reset_index(drop=True)
        self.ci_patterns = ci_patterns

    def run(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Apply all postprocessing steps. Returns the records about CI and the records whose infrastructure type matches no CI type."""
        df = self.normalize_missing_values(df)
        df = self.drop_records_without_text(df)
        df = self.normalize_amounts(df)

        # direct impacts
        if "location" in df.columns and "location_orig" not in df.columns:
            df["location_orig"] = df["location"]  # copy for tracing back
        df = self.split_direct_impacts(df)
        df, not_ci = self.filter_ci(df)
        df = self.drop_irrelevant_locations(df)
        df = self.clean_locations(df)
        df = self.clean_damages(df)

        # cascading impacts, the secondary CI are grouped at the end to match the final asset
        df = self.clear_unconfirmed_cascades(df)
        df = self.split_cascading_impacts(df)
        df = self.clear_inconsistent_cascades(df)
        df = self.group_ci(df, "secondary_infrastructure_asset", "secondary_infrastructure")

        return self.drop_duplicates(df), self.drop_duplicates(not_ci)

    def normalize_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Strip whitespaces and set all representations of missing values ("NAN", "none", None, "", ...) to NaN"""

        def _normalize(value: object) -> object:
            """Stripped value, NaN if it represents a missing value"""
            if value is None:
                return np.nan
            if isinstance(value, str):
                value = value.strip()
                return np.nan if value.lower() in self.MISSING_VALUES else value
            return value

        return df.map(_normalize)

    def drop_records_without_text(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove records without the text they were extracted from"""
        return df.dropna(subset=["chunk_text"]) if "chunk_text" in df.columns else df

    def normalize_amounts(self, df: pd.DataFrame) -> pd.DataFrame:
        """Write numbers in one format, e.g. "20,000" -> "20000". An infrastructure amount of one is no additional information and set to NaN."""
        df = df.copy()
        for column in self._existing(df, self.AMOUNT_COLUMNS):
            df[column] = df[column].map(lambda x: ev.normalize_numbers(x) if isinstance(x, str) else x)
        if "infrastructure_amount" in df.columns:
            is_one = df["infrastructure_amount"].astype(str).str.lower().isin(["1", "1.0", "one"])
            df["infrastructure_amount"] = df["infrastructure_amount"].mask(is_one, np.nan)
        return df

    def split_direct_impacts(self, df: pd.DataFrame) -> pd.DataFrame:
        """One row per location, damage and CI type, e.g. "road and rail network" -> "road network" and "rail network"."""
        df = self._split_rows(df, "location", self.LOCATION_SEPARATORS)
        df = self._split_rows(df, "damage", self.DAMAGE_SEPARATORS)
        return split_ci_entities(df, columns=["infrastructure_type"])

    def group_ci(self, df: pd.DataFrame, column: str, prefix: str) -> pd.DataFrame:
        """Add the CI group and sector of the CI types in column as <prefix>_group and <prefix>_sector, NaN if it matches no CI type"""
        if column not in df.columns:
            return df
        df = df.copy()
        for suffix, grouping_scheme in {"group": "subgroup_name", "sector": "sector"}.items():
            df[f"{prefix}_{suffix}"] = None
            df = group_ci_types(df, column, f"{prefix}_{suffix}", self.ci_patterns, grouping_scheme=grouping_scheme)
        return self.normalize_missing_values(df)

    def filter_ci(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Group the CI types. Returns the records about CI and the records whose infrastructure type matches no CI type (e.g. theatres, stadiums).
        Records without location are kept.
        """
        df = df.copy()
        df["infrastructure_type"] = df["infrastructure_type"].replace(r"[\(\),]", "", regex=True)  # clean up CI from brackets and commas
        df = self.group_ci(df, "infrastructure_type", "infrastructure")
        is_ci = df["infrastructure_group"].notna()
        return df[is_ci], df[~is_ci]

    def drop_irrelevant_locations(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove records whose location mentions Europe as a whole, e.g. "central Europe"."""
        if "location" not in df.columns:
            return df
        location = df["location"].astype("string")
        irrelevant = location.str.contains("Europe", case=False, na=False)
        return df[~irrelevant.astype(bool)]

    def clean_locations(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove text around the location names and harmonise spellings, e.g. "the city of Malaga (Spain)" -> "Malaga".
        Road names such as "B518" are kept. Locations without a name (e.g. only "airport") are set to NaN.
        """
        if "location" not in df.columns:
            return df
        df = df.copy()
        df["location"] = df["location"].astype("string")
        df["location"] = postprocess_locations(df, "location")
        for pattern, replacement in self.LOCATION_REPLACEMENTS:
            df["location"] = df["location"].str.replace(pattern, replacement, regex=True).str.strip()
        # again, as the replacements can uncover leading words, e.g. "city of the ..."
        df["location"] = postprocess_locations(df, "location").astype(object)
        return self.normalize_missing_values(df)

    def clean_damages(self, df: pd.DataFrame) -> pd.DataFrame:
        """Write the plural without brackets, e.g. "dyke break(s)" -> "dyke breaks"."""
        if "damage" not in df.columns:
            return df
        return df.assign(damage=df["damage"].map(lambda x: x.replace("(s)", "s") if isinstance(x, str) else x))

    def clear_unconfirmed_cascades(self, df: pd.DataFrame) -> pd.DataFrame:
        """Set all cascading impacts to NaN if LLM-extractor did not confirm them (has_cascading_impacts is False), the direct impact is kept"""
        if "has_cascading_impacts" not in df.columns:
            return df
        df = df.copy()
        is_unconfirmed = df["has_cascading_impacts"].astype(str).str.lower() == "false"  # as string, e.g. if loaded from csv
        for column in [c for c in df.columns if c.startswith(self.CASCADE_PREFIXES)]:
            df[column] = df[column].astype(object).mask(is_unconfirmed, np.nan)
        return df

    def split_cascading_impacts(self, df: pd.DataFrame) -> pd.DataFrame:
        """Splits multiple cascading impacts in the same record, remove duplicates"""
        for column in self.CASCADE_LIST_COLUMNS:
            # remove duplicates after each split, as several columns with many (repeated) values are combined with each other
            df = self.drop_duplicates(self._split_rows(df, column, r", "))
        return df

    def clear_inconsistent_cascades(self, df: pd.DataFrame) -> pd.DataFrame:
        """Set a secondary asset to NaN if it is the damaged asset itself, and origin and amount of an impact if it has no impact type"""
        df = df.copy()
        if "secondary_infrastructure_asset" in df.columns:
            is_same = df["secondary_infrastructure_asset"] == df["infrastructure_type"]
            df["secondary_infrastructure_asset"] = df["secondary_infrastructure_asset"].mask(is_same, np.nan)
        for impact in ("economic_impact", "societal_impact"):
            if f"{impact}_type" not in df.columns:
                continue
            for column in self._existing(df, (f"{impact}_origin", f"{impact}_amount")):
                df[column] = df[column].mask(df[f"{impact}_type"].isna(), np.nan)
        return df

    def keep_confirmed_cascades(self, df: pd.DataFrame) -> pd.DataFrame:
        """Records for which LLM-extractor confirmed cascading impacts. Not part of run(), as it also removes records with only direct impacts."""
        if "has_cascading_impacts" not in df.columns:  # e.g. no records extracted
            return df.iloc[0:0]
        return df[df["has_cascading_impacts"].astype(str).str.lower() == "true"].reset_index(drop=True)

    @staticmethod
    def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
        """Remove identical records, compared as strings since some columns hold unhashable objects (assets_org)"""
        return df[~df.astype(str).duplicated()].reset_index(drop=True)

    @staticmethod
    def _existing(df: pd.DataFrame, columns: tuple[str, ...]) -> list[str]:
        """Those of the columns which are in df"""
        return [c for c in columns if c in df.columns]

    @staticmethod
    def _split_rows(df: pd.DataFrame, column: str, separators: str) -> pd.DataFrame:
        """Split the text in column at the separators (regex) into multiple rows, other values are kept.
        NOTE: split_text_into_multiple_rows() mixes up rows if a column holds unhashable objects (assets_org)
        """
        if column not in df.columns:
            return df

        def _split(value: object) -> list[object]:  # parts which are missing values are dropped, e.g. "repair cost, none"
            """Parts of a text, [NaN] if none is left, other values unchanged in a list"""
            if not isinstance(value, str):
                return [value]
            parts = [part.strip() for part in re.split(separators, value)]
            return [part for part in parts if part.lower() not in Postprocessor.MISSING_VALUES] or [np.nan]

        return df.assign(**{column: df[column].map(_split).astype(object)}).explode(column, ignore_index=True)
