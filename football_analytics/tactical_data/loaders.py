"""Read public football data into common tracking and event tables."""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .preprocessing import Pitch, add_metric_positions
else:
    # Direct script execution puts this directory on the import path.
    from preprocessing import Pitch, add_metric_positions

METRICA_PITCH = Pitch(1, 1)
STATSBOMB_PITCH = Pitch(120, 80)
EVENT_FIELDS = [
    "source", "match_id", "event_id", "period", "clock", "timestamp_s", "end_timestamp_s",
    "frame_id", "end_frame_id", "team_id", "player_id", "receiver_id", "event_type", "subtype",
    "outcome", "possession_id", "possession_team_id", "under_pressure", "shot_body_part",
    "confidence", "visible", "coordinate_frame",
]


def _timing(rows: pd.DataFrame, *, tracking: bool = False) -> pd.DataFrame:
    """Validate required start keys and keep nullable integer frame references."""
    for column in ("period", "frame_id", "end_frame_id"):
        if column in rows:
            values = pd.to_numeric(rows[column], errors="coerce").astype(float)
            valid = np.isfinite(values) & values.ge(1 if column == "period" else 0)
            rows[column] = values.where(valid & values.mod(1).eq(0)).astype("Int64")
    times = pd.to_numeric(rows["timestamp_s"], errors="coerce").astype(float)
    valid = rows["period"].notna() & np.isfinite(times) & times.ge(0)
    if tracking:
        valid &= rows["frame_id"].notna()
    return rows.loc[valid].assign(timestamp_s=times.loc[valid]).reset_index(drop=True)


def _metrica_tracking_file(
    path: Path | str, team: str, match_id: str, pitch: Pitch, *, include_ball: bool
) -> pd.DataFrame:
    """Expand one wide Metrica CSV into one row per entity and frame."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        headers = csv.reader(handle)
        team_header = next(headers, [])
        next(headers, None)
        labels = next(headers, [])
    if labels[:3] != ["Period", "Frame", "Time [s]"] or (len(labels) - 3) % 2:
        raise ValueError(f"Unexpected Metrica tracking header in {path}.")
    team_labels = {label.casefold() for label in team_header[3:] if label}
    if team_labels != {team}:
        raise ValueError(f"Expected Metrica {team} tracking in {path}.")
    entities = labels[3::2]
    if entities.count("Ball") != 1 or len(set(entities)) != len(entities) or "" in entities:
        raise ValueError(f"Expected unique player labels and one ball in {path}.")
    columns = ["period", "frame_id", "timestamp_s"]
    for entity in entities:
        columns.extend((f"{entity}_x", f"{entity}_y"))
    wide = pd.read_csv(path, skiprows=3, names=columns, header=None)
    wide = _timing(wide, tracking=True).drop_duplicates()
    if wide.duplicated(["period", "frame_id"]).any():
        raise ValueError(f"Conflicting rows for a tracking frame in {path}.")

    pieces = []
    for entity in entities:
        is_ball = entity == "Ball"
        if is_ball and not include_ball:
            continue
        rows = wide[columns[:3]].copy()
        rows["entity_type"] = pd.Categorical(["ball" if is_ball else "player"] * len(rows),
                                             categories=["ball", "player"])
        rows["team_id"] = pd.Categorical([None if is_ball else team] * len(rows), categories=["home", "away"])
        rows["player_id"] = pd.Series(pd.NA if is_ball else entity, index=rows.index, dtype="string")
        add_metric_positions(rows, wide[f"{entity}_x"], wide[f"{entity}_y"], pitch, METRICA_PITCH)
        pieces.append(rows)
    result = pd.concat(pieces, ignore_index=True)
    result["source"] = "metrica"
    result["match_id"] = str(match_id)
    result["clock"] = "match_elapsed"
    result["coordinate_frame"] = "fixed_pitch"
    result["confidence"] = pd.Series(pd.NA, index=result.index, dtype="Float64")
    result["calibration_confidence"] = pd.Series(pd.NA, index=result.index, dtype="Float64")
    result["visible"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
    return result


def load_metrica_tracking(
    home_path: Path | str, away_path: Path | str, *, match_id: str, pitch: Pitch = Pitch()
) -> pd.DataFrame:
    """Load both teams and one copy of the ball from a Metrica CSV-format match."""
    home = _metrica_tracking_file(home_path, "home", match_id, pitch, include_ball=True)
    away = _metrica_tracking_file(away_path, "away", match_id, pitch, include_ball=False)
    frame_keys = ["period", "frame_id"]
    home_times = home.loc[home["entity_type"].eq("ball")].set_index(frame_keys)["timestamp_s"]
    away_times = away.drop_duplicates(frame_keys).set_index(frame_keys)["timestamp_s"]
    shared = home_times.index.intersection(away_times.index)
    if not len(shared) or not np.allclose(home_times.loc[shared], away_times.loc[shared], rtol=0, atol=1e-6):
        raise ValueError("The home and away Metrica files do not share a consistent frame clock.")
    return pd.concat([home, away], ignore_index=True).sort_values(
        ["period", "timestamp_s", "frame_id"], kind="stable", ignore_index=True
    )


def _prepare_events(
    raw: pd.DataFrame, pitch: Pitch, source_pitch: Pitch
) -> pd.DataFrame:
    """Standardize event fields and preserve events with unavailable positions."""
    rows = _timing(raw)
    for column in ("match_id", "event_id", "team_id", "player_id", "receiver_id", "possession_team_id"):
        rows[column] = rows[column].astype("string")
    ends = pd.to_numeric(rows["end_timestamp_s"], errors="coerce").astype(float)
    valid_end = np.isfinite(ends) & ends.ge(rows["timestamp_s"])
    rows["end_timestamp_s"] = ends.where(valid_end)
    rows["end_frame_id"] = rows["end_frame_id"].where(valid_end)
    for column in ("under_pressure", "visible"):
        rows[column] = rows[column].astype("boolean")
    rows["confidence"] = pd.to_numeric(rows["confidence"], errors="coerce").astype("Float64")
    add_metric_positions(rows, rows["sx"], rows["sy"], pitch, source_pitch)
    add_metric_positions(rows, rows["ex"], rows["ey"], pitch, source_pitch, prefix="end_")
    rows = rows.drop(columns=["sx", "sy", "ex", "ey"]).drop_duplicates()
    if rows.duplicated(["source", "match_id", "event_id"]).any():
        raise ValueError("Conflicting records share the same event ID.")
    return rows.sort_values(["period", "timestamp_s"], kind="stable", ignore_index=True)


def load_metrica_events(
    path: Path | str, *, match_id: str, pitch: Pitch = Pitch()
) -> pd.DataFrame:
    """Read Metrica CSV events and keep original types, subtypes and frame references."""
    raw = pd.read_csv(path).rename(columns={
        "Team": "team_id", "Type": "event_type", "Subtype": "subtype", "Period": "period",
        "Start Frame": "frame_id", "End Frame": "end_frame_id", "Start Time [s]": "timestamp_s",
        "End Time [s]": "end_timestamp_s", "From": "player_id", "To": "receiver_id",
        "Start X": "sx", "Start Y": "sy", "End X": "ex", "End Y": "ey",
    })
    required = {"team_id", "event_type", "subtype", "period", "frame_id", "end_frame_id",
                "timestamp_s", "end_timestamp_s", "player_id", "receiver_id", "sx", "sy", "ex", "ey"}
    if required.difference(raw.columns):
        raise ValueError(f"Missing Metrica event columns: {sorted(required.difference(raw.columns))}")
    raw = raw.drop_duplicates().copy()
    raw["event_id"] = "row-" + (raw.index + 1).astype(str)
    raw["team_id"] = raw["team_id"].astype("string").str.strip().str.casefold()
    raw["event_type"] = raw["event_type"].astype("string").str.strip().str.casefold()
    raw["source"], raw["match_id"] = "metrica", str(match_id)
    raw["clock"], raw["coordinate_frame"] = "match_elapsed", "fixed_pitch"
    return _prepare_events(raw.reindex(columns=EVENT_FIELDS + ["sx", "sy", "ex", "ey"]), pitch, METRICA_PITCH)


def _xy(location: object) -> tuple[object, object]:
    if isinstance(location, (list, tuple)) and len(location) >= 2:
        return location[0], location[1]
    return None, None


def load_statsbomb_events(
    path: Path | str, *, match_id: str | None = None, pitch: Pitch = Pitch()
) -> pd.DataFrame:
    """Read one StatsBomb Open Data event JSON, keeping its period-relative clock."""
    path = Path(path)
    with path.open(encoding="utf-8-sig") as handle:
        records = json.load(handle)
    if not isinstance(records, list) or any(not isinstance(row, dict) for row in records):
        raise ValueError("Expected a JSON array of StatsBomb events.")
    events = []
    for record in records:
        if not record.get("id"):
            raise ValueError("Each StatsBomb event must have an id.")
        event_type = (record.get("type") or {}).get("name", "").casefold()
        action = record.get(event_type.replace(" ", "_"), {}) or {}
        x, y = _xy(record.get("location"))
        end_x, end_y = _xy(action.get("end_location"))
        outcome = (action.get("outcome") or {}).get("name")
        if event_type == "pass" and outcome is None:
            outcome = "Complete"
        events.append({
            "source": "statsbomb", "match_id": path.stem if match_id is None else str(match_id),
            "event_id": record["id"], "period": record.get("period"), "clock": "period_elapsed",
            "timestamp_s": record.get("timestamp"), "duration_s": record.get("duration"),
            "event_index": record.get("index"), "team_id": (record.get("team") or {}).get("id"),
            "player_id": (record.get("player") or {}).get("id"),
            "receiver_id": (action.get("recipient") or {}).get("id"),
            "event_type": event_type, "subtype": (action.get("type") or {}).get("name"),
            "outcome": outcome, "possession_id": record.get("possession"),
            "possession_team_id": (record.get("possession_team") or {}).get("id"),
            "under_pressure": record.get("under_pressure"), "visible": record.get("visible"),
            "confidence": record.get("confidence"), "shot_body_part": (action.get("body_part") or {}).get("name")
            if event_type == "shot" else None,
            "coordinate_frame": "provider_relative", "sx": x, "sy": y, "ex": end_x, "ey": end_y,
        })
    raw = pd.DataFrame(events, columns=EVENT_FIELDS + ["duration_s", "event_index", "sx", "sy", "ex", "ey"])
    for column in ("team_id", "player_id", "receiver_id", "possession_team_id"):
        raw[column] = raw[column].astype("Int64").astype("string")
    raw["timestamp_s"] = pd.to_timedelta(raw["timestamp_s"], errors="coerce").dt.total_seconds()
    raw["end_timestamp_s"] = raw["timestamp_s"] + pd.to_numeric(raw["duration_s"], errors="coerce")
    return _prepare_events(raw, pitch, STATSBOMB_PITCH)
