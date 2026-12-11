"""Versioned input/output contract for the tactical analytics pipeline."""

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
from math import isfinite
from pathlib import Path

import pandas as pd

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.integration"

from ..match_phases.aggregation import PERIOD
from ..tactical_data.preprocessing import Pitch

CAPABILITIES = {"complete_ppda_feed", "shots", "passes_and_carries"}
TRACKING_COLUMNS = [*PERIOD, "frame_id", "timestamp_s", "entity_type", "coordinate_frame",
                    "team_id", "player_id", "x_m", "y_m", "possession_team_id", "possession_player_id"]
EVENT_COLUMNS = [*PERIOD, "event_id", "timestamp_s", "team_id", "player_id", "coordinate_frame",
                 "event_type", "subtype", "outcome", "possession_team_id", "x_m", "y_m"]


@dataclass(frozen=True)
class AnalysisInput:
    """One match or clip, on a period-relative clock with explicit source capabilities."""

    source: str
    match_id: str
    scope: str
    bounds: Mapping[int, tuple[float, float]]
    tracking: pd.DataFrame | None = None
    events: pd.DataFrame | None = None
    directions: Mapping[tuple[str, str, int, str], int] = field(default_factory=dict)
    capabilities: frozenset[str] = frozenset()
    team_names: Mapping[str, str] = field(default_factory=dict)
    team_context: Mapping | None = None
    pitch: Pitch = Pitch()
    notes: tuple[str, ...] = ()


def _check_table(data: AnalysisInput, table: pd.DataFrame, required: list[str], name: str) -> None:
    if missing := set(required).difference(table.columns):
        raise ValueError(f"{name} missing fields: {sorted(missing)}")
    if not (table["source"].eq(data.source).fillna(False).all()
            and table["match_id"].eq(data.match_id).fillna(False).all()
            and table["clock"].eq("period_elapsed").fillna(False).all()):
        raise ValueError(f"{name} must use the declared source, match ID and period_elapsed clock.")
    start = table["period"].map({key: bounds[0] for key, bounds in data.bounds.items()})
    end = table["period"].map({key: bounds[1] for key, bounds in data.bounds.items()})
    times = pd.to_numeric(table["timestamp_s"], errors="raise")
    if not (times.ge(start) & times.lt(end)).fillna(False).all():
        raise ValueError(f"{name} timestamps must be inside declared half-open period bounds.")


def validate_input(data: AnalysisInput) -> None:
    """Reject incompatible clocks, units, duplicate identities and malformed metadata."""
    if (not isinstance(data.source, str) or not data.source or not isinstance(data.match_id, str)
            or not data.match_id or data.scope not in {"clip", "match"} or not data.bounds):
        raise ValueError("Declare a source, match ID, clip/match scope and period bounds.")
    if any(type(period) is not int or period < 1 or period > 4
           or not all(isfinite(time) for time in (start, end)) or not 0 <= start < end
           for period, (start, end) in data.bounds.items()):
        raise ValueError("Declare finite time bounds for periods 1–4.")
    if data.capabilities - CAPABILITIES:
        raise ValueError("Unknown event-feed capability.")
    for key, direction in data.directions.items():
        source, match, period, team = key
        if ((source, match) != (data.source, data.match_id) or period not in data.bounds
                or not isinstance(team, str) or not team or direction not in (-1, 1)):
            raise ValueError("Attacking directions require matching period/team keys and +1 or -1.")
    if data.tracking is None and data.events is None:
        raise ValueError("Declare at least one tracking or event table.")
    if data.tracking is not None:
        table = data.tracking
        _check_table(data, table, TRACKING_COLUMNS, "tracking")
        if (not table["entity_type"].isin(["ball", "player", "official"]).all()
                or not table["coordinate_frame"].eq("fixed_pitch").fillna(False).all()):
            raise ValueError("Tracking requires fixed-pitch observations in metres.")
    if data.events is not None:
        table = data.events
        _check_table(data, table, EVENT_COLUMNS, "events")
        if table["event_id"].isna().any() or table["event_id"].duplicated().any():
            raise ValueError("Event IDs must be present and unique.")
        modes = set(table["coordinate_frame"].dropna())
        allowed = {"fixed_pitch", "pixel_only"} | ({"provider_relative"} if data.source == "statsbomb" else set())
        if modes - allowed or table["coordinate_frame"].isna().any():
            raise ValueError("Unsupported event coordinate frame.")
        metric_fields = [column for column in ("x_m", "y_m", "end_x_m", "end_y_m") if column in table]
        if table.loc[table["coordinate_frame"].eq("pixel_only"), metric_fields].notna().any().any():
            raise ValueError("Pixel-only events cannot populate metric coordinate fields.")


def read_table(path: Path) -> pd.DataFrame:
    """Read a table object in the JSON format emitted by write_table, or a Parquet file."""
    if path.suffix.casefold() == ".parquet":
        return pd.read_parquet(path, engine="pyarrow")
    with path.open(encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    return pd.DataFrame.from_records(payload["records"], columns=payload["columns"])


def write_table(table: pd.DataFrame, path: Path) -> None:
    """Persist columns even for empty tables and encode missing values as JSON null."""
    if path.suffix == ".parquet":
        table.to_parquet(path, index=False, engine="pyarrow")
        return
    payload = {"columns": list(table), "records": json.loads(table.to_json(orient="records", double_precision=15))}
    path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_input(manifest: Path) -> AnalysisInput:
    """Resolve relative table files against a version 1 analysis manifest."""
    metadata = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if metadata.get("schema_version") != 1:
        raise ValueError("Unsupported analysis manifest version.")
    source, match = metadata["source"], metadata["match_id"]
    directions = {}
    for entry in metadata.get("directions", []):
        key = (source, match, int(entry["period"]), str(entry["team_id"]))
        if key in directions:
            raise ValueError("Duplicate attacking direction.")
        directions[key] = entry["direction"]
    tables = {name: read_table(manifest.parent / metadata[name]) for name in ("tracking", "events") if name in metadata}
    return AnalysisInput(
        source, match, metadata["scope"], {int(key): tuple(value) for key, value in metadata["period_bounds"].items()},
        **tables, directions=directions, capabilities=frozenset(metadata.get("capabilities", [])),
        team_names=metadata.get("team_names", {}), team_context=metadata.get("team_context"),
        pitch=Pitch(*metadata.get("pitch_m", [105, 68])), notes=tuple(metadata.get("notes", [])),
    )
