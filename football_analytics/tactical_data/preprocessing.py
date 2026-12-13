"""Shared coordinate, filtering and synchronization rules for provider data."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Pitch:
    """Pitch dimensions in metres, measured from a top-left origin."""

    length: float = 105.0
    width: float = 68.0

    def __post_init__(self) -> None:
        if not all(np.isfinite(value) and value > 0 for value in (self.length, self.width)):
            raise ValueError("Pitch dimensions must be finite and positive.")


def add_metric_positions(
    rows: pd.DataFrame,
    source_x: pd.Series,
    source_y: pd.Series,
    pitch: Pitch,
    source_pitch: Pitch,
    *,
    prefix: str = "",
) -> None:
    """Populate raw and metric positions in place, flagging incomplete and invalid pairs."""
    x = pd.to_numeric(source_x, errors="coerce").astype(float)
    y = pd.to_numeric(source_y, errors="coerce").astype(float)
    present = x.notna() & y.notna()
    valid = x.between(0, source_pitch.length) & y.between(0, source_pitch.width)
    malformed = (source_x.notna() & x.isna()) | (source_y.notna() & y.isna())
    invalid = (~x.between(0, source_pitch.length) & x.notna()) | (
        ~y.between(0, source_pitch.width) & y.notna()
    )
    rows[f"{prefix}source_x"] = x.where(np.isfinite(x))
    rows[f"{prefix}source_y"] = y.where(np.isfinite(y))
    rows[f"{prefix}x_m"] = (x * pitch.length / source_pitch.length).where(valid)
    rows[f"{prefix}y_m"] = (y * pitch.width / source_pitch.width).where(valid)
    rows[f"{prefix}position_status"] = pd.Categorical(
        np.select(
            [malformed | invalid, present],
            ["invalid", "valid"],
            default="missing",
        ),
        categories=["valid", "missing", "invalid"],
    )


def filter_rows(
    rows: pd.DataFrame,
    *,
    team_id: str | None = None,
    player_id: str | None = None,
    period: int | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
) -> pd.DataFrame:
    """Filter by actor (events) or tracked player, with a half-open time interval."""
    if start_s is not None and end_s is not None and start_s > end_s:
        raise ValueError("start_s must be less than or equal to end_s.")
    mask = pd.Series(True, index=rows.index)
    for column, value in (("team_id", team_id), ("player_id", player_id), ("period", period)):
        if value is not None:
            mask &= rows[column].eq(value).fillna(False)
    if start_s is not None:
        mask &= rows["timestamp_s"].ge(start_s)
    if end_s is not None:
        mask &= rows["timestamp_s"].lt(end_s)
    return rows.loc[mask].copy()


def with_attacking_coordinates(
    rows: pd.DataFrame,
    directions: Mapping[tuple[str, str, int, str], int],
    *,
    pitch: Pitch = Pitch(),
    reference_team_id: str | None = None,
) -> pd.DataFrame:
    """Add attacking coordinates from explicit source/match/period/team directions."""
    if not rows["coordinate_frame"].eq("fixed_pitch").all():
        raise ValueError("Attack-direction conversion expects fixed-pitch coordinates.")
    if any(direction not in (-1, 1) for direction in directions.values()):
        raise ValueError("Directions must be +1 (toward max x) or -1 (toward zero x).")
    if reference_team_id is None and "entity_type" in rows:
        raise ValueError("Supply one reference team to keep all tracking entities in the same view.")

    result = rows.copy()
    teams = rows["team_id"] if reference_team_id is None else [reference_team_id] * len(rows)
    direction = pd.Series(
        [directions.get(key) for key in zip(rows["source"], rows["match_id"], rows["period"], teams)],
        index=rows.index,
        dtype="Int8",
    )
    for prefix in ("", "end_"):
        if f"{prefix}x_m" not in rows:
            continue
        x, y = rows[f"{prefix}x_m"], rows[f"{prefix}y_m"]
        result[f"{prefix}attack_x_m"] = x.mask(direction.eq(-1), pitch.length - x).where(direction.notna())
        result[f"{prefix}attack_y_m"] = y.mask(direction.eq(-1), pitch.width - y).where(direction.notna())
    result["attack_direction"] = direction
    return result


def align_events_to_tracking(
    events: pd.DataFrame, tracking: pd.DataFrame, *, tolerance_s: float = 0.05
) -> pd.DataFrame:
    """Attach event-start frame IDs by clock, without matching across streams or periods."""
    if not np.isfinite(tolerance_s) or tolerance_s < 0:
        raise ValueError("Alignment tolerance must be finite and non-negative.")
    keys = ["source", "match_id", "period", "clock"]
    frames = tracking[keys + ["frame_id", "timestamp_s"]].drop_duplicates()
    if frames.duplicated(keys + ["frame_id"]).any():
        raise ValueError("Each frame must have one timestamp within its source, match and period.")
    groups = frames.sort_values(["timestamp_s", "frame_id"]).groupby(keys, observed=True)
    result = events.reset_index(drop=True).copy()
    result["tracking_frame_id"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    result["tracking_timestamp_s"] = np.nan
    result["alignment_error_s"] = np.nan
    for key, group in result.groupby(keys, observed=True):
        if key not in groups.groups:
            continue
        candidates = groups.get_group(key)
        times = candidates["timestamp_s"].to_numpy(dtype=float)
        timestamps = group["timestamp_s"].to_numpy(dtype=float)
        insertion = np.searchsorted(times, timestamps)
        before = np.clip(insertion - 1, 0, len(times) - 1)
        after = np.clip(insertion, 0, len(times) - 1)
        nearest = np.where(timestamps - times[before] <= times[after] - timestamps + 1e-9, before, after)
        by_id = pd.Series(np.arange(len(candidates)), index=candidates["frame_id"])
        exact = group["frame_id"].map(by_id)
        exact_positions = exact.fillna(0).to_numpy(dtype=int)
        exact_ok = exact.notna().to_numpy() & (np.abs(times[exact_positions] - timestamps) <= tolerance_s + 1e-9)
        selected = np.where(exact_ok, exact_positions, nearest)
        errors = times[selected] - timestamps
        within = np.abs(errors) <= tolerance_s + 1e-9
        matched = group.index[within]
        result.loc[matched, "tracking_frame_id"] = candidates["frame_id"].to_numpy()[selected[within]]
        result.loc[matched, "tracking_timestamp_s"] = times[selected[within]]
        result.loc[matched, "alignment_error_s"] = errors[within]
    return result
