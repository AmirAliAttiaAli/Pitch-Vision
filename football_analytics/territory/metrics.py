"""Possession by zone, event-based field tilt and player occupancy."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.territory"

from ..tactical_data.preprocessing import Pitch, with_attacking_coordinates

PERIOD = ["source", "match_id", "clock", "period"]
THIRDS = ("defensive", "middle", "attacking")


@dataclass(frozen=True)
class Zones:
    """Named longitudinal bands separated by fractions of pitch length."""

    names: tuple[str, ...] = THIRDS
    cuts: tuple[float, ...] = (1 / 3, 2 / 3)

    def __post_init__(self) -> None:
        if (len(self.names) != len(self.cuts) + 1 or len(set(self.names)) != len(self.names)
                or not np.all(np.diff((0, *self.cuts, 1)) > 0)):
            raise ValueError("Zones need unique names and strictly increasing cuts between zero and one.")

    def classify(self, x_m: pd.Series, pitch: Pitch = Pitch()) -> pd.Series:
        """Assign each in-bounds x coordinate to its band, using right-side boundary ties."""
        values = x_m.to_numpy(dtype=float, na_value=np.nan)
        bands = np.searchsorted(np.asarray(self.cuts) * pitch.length, values, side="right")
        labels = pd.Series(np.asarray(self.names)[bands], index=x_m.index, dtype="string")
        return labels.where(x_m.between(0, pitch.length).fillna(False))


def valid_positions(rows: pd.DataFrame, pitch: Pitch) -> pd.Series:
    """Accept in-bounds metric coordinates unless observability is explicitly false."""
    valid = (rows["x_m"].between(0, pitch.length) & rows["y_m"].between(0, pitch.width)).fillna(False)
    if "visible" in rows:
        valid &= rows["visible"].astype("boolean").fillna(True)
    if "position_status" in rows:
        valid &= rows["position_status"].eq("valid").fillna(False)
    return valid


def possession_by_zone(
    tracking: pd.DataFrame,
    directions: Mapping[tuple[str, str, int, str], int],
    *,
    pitch: Pitch = Pitch(),
    zones: Zones = Zones(),
    max_gap_s: float = 0.12,
) -> pd.DataFrame:
    """Allocate each trustworthy inter-frame interval using the observed ball and possession team."""
    if not np.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("max_gap_s must be finite and positive.")
    ball = tracking.loc[tracking["entity_type"].eq("ball")].copy()
    ball["team_id"] = ball["possession_team_id"].astype("string")
    ball = ball.sort_values(PERIOD + ["timestamp_s"])
    timestamps = ball["timestamp_s"].to_numpy(dtype=float, na_value=np.nan)
    if ball[PERIOD].isna().any().any() or not (np.isfinite(timestamps) & (timestamps >= 0)).all():
        raise ValueError("Ball observations require valid period keys and timestamps.")
    if ball.duplicated(PERIOD + ["timestamp_s"]).any():
        raise ValueError("Each ball timestamp may appear only once in a period.")
    duration = ball.groupby(PERIOD, observed=True)["timestamp_s"].shift(-1) - ball["timestamp_s"]
    ball["duration_s"] = duration.where(duration.gt(0) & duration.le(max_gap_s + 1e-9))
    oriented = with_attacking_coordinates(ball.drop(columns="entity_type"), directions, pitch=pitch)
    ball["zone"] = zones.classify(oriented["attack_x_m"], pitch).where(valid_positions(ball, pitch))
    keys = PERIOD + ["team_id"]
    eligible = ball.loc[ball["duration_s"].notna() & ball["team_id"].notna()]
    totals = eligible.groupby(keys, observed=True)["duration_s"].sum().rename("labelled_seconds")
    counts = eligible.groupby(keys + ["zone"], observed=True)["duration_s"].sum()
    summary = totals.reset_index().merge(pd.DataFrame({"zone": zones.names}), how="cross")
    summary = summary.join(counts.rename("zone_seconds"), on=keys + ["zone"])
    summary["zone_seconds"] = summary["zone_seconds"].fillna(0.0)
    summary["classified_seconds"] = summary.groupby(keys, observed=True)["zone_seconds"].transform("sum")
    summary["possession_pct"] = 100 * summary["zone_seconds"] / summary["classified_seconds"].replace(0, np.nan)
    return summary


def field_tilt(
    events: pd.DataFrame, *, pitch: Pitch = Pitch(),
    event_types: tuple[str, ...] = ("pass", "carry", "dribble", "shot"),
) -> pd.DataFrame:
    """Return each team's share of match events starting in its attacking third."""
    keys = ["source", "match_id", "team_id"]
    events = events.loc[events["team_id"].notna()].copy()
    totals = events[keys].drop_duplicates().set_index(keys)
    qualifies = events["event_type"].str.lower().isin(event_types)
    qualifies &= events["attack_x_m"].between(2 * pitch.length / 3, pitch.length).fillna(False)
    counts = events.loc[qualifies].groupby(keys, observed=True).size()
    totals["attacking_third_events"] = counts.reindex(totals.index, fill_value=0)
    combined = totals.groupby(level=["source", "match_id"])["attacking_third_events"].transform("sum")
    totals["combined_attacking_third_events"] = combined
    totals["field_tilt_pct"] = 100 * totals["attacking_third_events"] / combined.replace(0, np.nan)
    return totals.reset_index()


def spatial_occupancy(
    tracking: pd.DataFrame, *, pitch: Pitch = Pitch(), bins: tuple[int, int] = (6, 4),
    by_player: bool = False,
) -> pd.DataFrame:
    """Count valid player observations in each fixed-pitch grid cell."""
    nx, ny = bins
    if not all(isinstance(n, int) and n > 0 for n in bins):
        raise ValueError("Each bin count must be a positive integer.")
    if not tracking["coordinate_frame"].eq("fixed_pitch").fillna(False).all():
        raise ValueError("Occupancy requires a fixed pitch frame.")
    players = tracking.loc[tracking["entity_type"].eq("player") & valid_positions(tracking, pitch)].copy()
    keys = PERIOD + ["team_id"] + (["player_id"] if by_player else [])
    players["x_bin"] = np.minimum((players["x_m"] / pitch.length * nx).astype(int), nx - 1)
    players["y_bin"] = np.minimum((players["y_m"] / pitch.width * ny).astype(int), ny - 1)
    counts = players.groupby(keys + ["x_bin", "y_bin"], observed=True).size().rename("observations")
    result = counts.reset_index()
    total = result.groupby(keys, observed=True)["observations"].transform("sum")
    result["occupancy_pct"] = 100 * result["observations"] / total
    return result
