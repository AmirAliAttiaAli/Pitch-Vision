"""Validate Task 8 tables and optional team context for the report generator."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isclose, isfinite
from pathlib import Path

import pandas as pd

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.tactical_report"

from ..match_phases.aggregation import PHASES, SUMMARY_COLUMNS, MatchPhases

IDENTITY = ["source", "match_id", "clock"]
TABLES = {
    "match": ("match.csv", []),
    "periods": ("periods.csv", ["period", "start_s", "end_s"]),
    "intervals": ("fixed_windows.csv", ["period", "start_s", "end_s", "window_s"]),
    "possession_phases": ("possession_phases.csv", []),
}
NUMBERS = ["numerator", "denominator", "value", "observations", "covered_s", "coverage_pct", "span_s"]


@dataclass(frozen=True)
class ReportInput:
    """Canonical summary tables for one source, match and clock."""

    match: pd.DataFrame
    periods: pd.DataFrame
    intervals: pd.DataFrame
    possession_phases: pd.DataFrame
    team_names: Mapping[str, str] = field(default_factory=dict)
    context: Mapping | None = None

    @classmethod
    def from_phases(cls, phases: MatchPhases, **metadata) -> "ReportInput":
        """Use the Task 8 result in memory."""
        return cls(**{name: getattr(phases, name) for name in TABLES}, **metadata)

    @classmethod
    def from_csv(cls, directory: Path | str, **metadata) -> "ReportInput":
        """Load the Task 8 CSVs, preserving textual identifiers."""
        tables = {name: pd.read_csv(Path(directory) / file, dtype="string", keep_default_na=False,
                                   na_values=[""])
                  for name, (file, _) in TABLES.items()}
        return cls(**tables, **metadata)


def validate_tables(data: ReportInput) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Normalize table types and verify provenance, keys and evidence arithmetic."""
    tables = {}
    for name, (_, timing) in TABLES.items():
        columns = IDENTITY + SUMMARY_COLUMNS + timing
        frame = getattr(data, name)
        if missing := set(columns).difference(frame.columns):
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")
        frame = frame[columns].copy()
        identifiers = IDENTITY + ["team_id", "metric", "phase"]
        frame[identifiers] = frame[identifiers].astype("string")
        phases = PHASES if name == "possession_phases" else {"all"}
        if (frame[identifiers].isna().any().any() or frame[identifiers].eq("").any().any()
                or not frame["phase"].isin(phases).all()):
            raise ValueError(f"{name} contains invalid identifiers or phases.")
        for column in NUMBERS + timing:
            frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
            if not frame[column].dropna().map(isfinite).all():
                raise ValueError(f"{name}.{column} contains a nonfinite value.")
        if frame.duplicated(["team_id", "metric", "phase", *timing]).any():
            raise ValueError(f"{name} has duplicate metric rows.")
        if timing:
            if (frame[timing].isna().any().any() or not frame["period"].ge(1).all()
                    or not frame["period"].mod(1).eq(0).all() or not frame["start_s"].ge(0).all()
                    or not frame["end_s"].gt(frame["start_s"]).all()
                    or ("window_s" in timing and not frame["window_s"].gt(0).all())):
                raise ValueError(f"{name} has invalid window or period bounds.")
            scope = ["period"] if name == "periods" else ["period", "window_s", "start_s"]
            if (frame[timing].drop_duplicates().duplicated(scope).any()
                    or (frame["span_s"] - (frame["end_s"] - frame["start_s"])).abs().gt(1e-7).any()):
                raise ValueError(f"{name} has inconsistent time spans.")
        for row in frame.itertuples(index=False):
            if (not (row.observations >= 1 and row.observations.is_integer() and row.span_s > 0)
                    or pd.isna(row.numerator) or row.denominator < 0):
                raise ValueError(f"{name} contains invalid observation counts or totals.")
            expected = row.numerator if pd.isna(row.denominator) else (
                row.numerator / row.denominator if row.denominator else None
            )
            if ((expected is None and not pd.isna(row.value))
                    or (expected is not None and not isclose(expected, row.value, abs_tol=1e-9))):
                raise ValueError(f"{name} contains a value inconsistent with its evidence.")
            if not ((pd.isna(row.covered_s) and pd.isna(row.coverage_pct)) or (
                0 <= row.coverage_pct <= 100 + 1e-7
                and isclose(row.coverage_pct, 100 * row.covered_s / row.span_s, abs_tol=1e-7)
            )):
                raise ValueError(f"{name} contains inconsistent time coverage.")
        tables[name] = frame
    identities = pd.concat([table[IDENTITY] for table in tables.values()]).drop_duplicates()
    if len(identities) != 1 or tables["match"].empty:
        raise ValueError("Provide observations for one match, source and clock, including match totals.")
    return identities.iloc[0].to_dict(), tables


def validate_context(context: Mapping | None, identity: dict, teams: set[str]) -> Mapping:
    """Accept structured formation samples and directed completed-pass links."""
    if context is None:
        return {}
    if (not isinstance(context, Mapping) or context.get("schema_version") != 1
            or any(context.get(key) != identity[key] for key in ("source", "match_id"))
            or not isinstance(context.get("teams"), Mapping)):
        raise ValueError("Team context must have schema version 1 and the report's source and match ID.")
    for team_id, team in context["teams"].items():
        if team_id not in teams or not isinstance(team, Mapping) or set(team) - {"formation", "passing_links"}:
            raise ValueError("Team context contains an unknown team or field.")
        if "formation" in team:
            formation = team["formation"]
            if (not isinstance(formation, Mapping)
                    or set(formation) != {"label", "observed_frames", "sampled_frames"}
                    or not isinstance(formation.get("label"), str) or not formation["label"].strip()
                    or type(formation.get("observed_frames")) is not int
                    or type(formation.get("sampled_frames")) is not int
                    or not 0 < formation["observed_frames"] <= formation["sampled_frames"]):
                raise ValueError("Formation context requires a label and coherent positive frame counts.")
        if "passing_links" in team:
            links = team["passing_links"]
            if not isinstance(links, list):
                raise ValueError("Passing links must be a list.")
            pairs = set()
            for link in links:
                if (not isinstance(link, Mapping) or set(link) != {"from_player", "to_player", "completed_passes"} or any(
                    not isinstance(link.get(key), str) or not link[key].strip()
                    for key in ("from_player", "to_player")
                ) or link["from_player"] == link["to_player"]
                    or type(link.get("completed_passes")) is not int or link["completed_passes"] <= 0):
                    raise ValueError("Each passing link needs two different player IDs and a positive pass count.")
                pair = (link["from_player"], link["to_player"])
                if pair in pairs:
                    raise ValueError("Directed passing links must be unique within each team.")
                pairs.add(pair)
    return context["teams"]
