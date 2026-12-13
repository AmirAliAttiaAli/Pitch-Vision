"""Frame-level team geometry and fixed-window summaries."""

from collections.abc import Mapping
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist

if __name__ == "__main__" and not __package__:
    # Make the project package available when running this file directly.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from football_analytics.tactical_data.preprocessing import Pitch

FRAME = ["source", "match_id", "clock", "period", "frame_id"]
METRICS = [
    "centroid_x_m", "centroid_y_m", "width_m", "depth_m", "stretch_index_m",
    "mean_pair_distance_m", "occupied_area_m2", "defensive_line_height_m",
]
DEFENDER_ROLES = {
    "defender", "centre back", "center back", "left center back", "right center back",
    "left centre back", "right centre back", "central defender", "full back", "fullback",
    "left back", "right back", "wing back", "wingback", "left wing back", "right wing back",
    "cb", "lb", "rb", "lwb", "rwb",
}


def _hull(points: np.ndarray) -> tuple[tuple[tuple[float, float], ...], float]:
    """Return the convex-boundary vertices and its area, including degenerate shapes."""
    distinct = np.unique(points, axis=0)
    if len(distinct) >= 3:
        try:
            hull = ConvexHull(distinct)
        except QhullError:
            pass  # Coincident or collinear points enclose zero area.
        else:
            return tuple(map(tuple, distinct[hull.vertices].tolist())), float(hull.volume)
    return (), 0.0


def _defensive_line(
    players: pd.DataFrame, direction: int | None, goalkeeper_known: bool, fallback_count: int,
    pitch: Pitch,
) -> tuple[str | None, tuple[str, ...], float, float]:
    """Prefer observed defender roles and otherwise estimate the deepest outfield unit."""
    if direction is None:
        return None, (), np.nan, np.nan
    own_goal_x = 0.0 if direction == 1 else pitch.length
    named = players.loc[players["role"].isin(DEFENDER_ROLES)]
    if len(named) >= 2:
        line, method = named, "role_labels"
    elif goalkeeper_known and len(players) >= fallback_count:
        line = players.assign(distance_to_goal=(players["x_m"] - own_goal_x).abs())
        line = line.sort_values(["distance_to_goal", "player_id"]).head(fallback_count)
        method = "deepest_outfield"
    else:
        return None, (), np.nan, np.nan
    line_x = float(line["x_m"].min() if direction == 1 else line["x_m"].max())
    return method, tuple(line["player_id"]), line_x, abs(line_x - own_goal_x)


def calculate_frame_shapes(
    tracking: pd.DataFrame,
    *,
    pitch: Pitch = Pitch(),
    directions: Mapping[tuple[str, str, int, str], int] | None = None,
    goalkeeper_ids: Mapping[tuple[str, str, str], str] | None = None,
    expected_outfield: int = 10,
    min_outfield: int = 7,
    fallback_defenders: int = 4,
    min_confidence: float = 0.0,
    min_calibration_confidence: float = 0.0,
) -> pd.DataFrame:
    """Calculate team shape for each observed frame, with coverage and plot metadata."""
    if not 2 <= min_outfield <= expected_outfield or fallback_defenders < 2:
        raise ValueError("Require 2 <= min_outfield <= expected_outfield and at least two fallback defenders.")
    if not all(0 <= value <= 1 for value in (min_confidence, min_calibration_confidence)):
        raise ValueError("Confidence thresholds must lie between zero and one.")
    directions = {} if directions is None else directions
    goalkeeper_ids = {} if goalkeeper_ids is None else goalkeeper_ids
    if any(direction not in (-1, 1) for direction in directions.values()):
        raise ValueError("Directions must be +1 (toward max x) or -1 (toward zero x).")

    required = FRAME + ["timestamp_s", "entity_type", "coordinate_frame", "team_id",
                        "player_id", "x_m", "y_m"]
    missing = set(required).difference(tracking.columns)
    if missing:
        raise ValueError(f"Missing tracking columns: {sorted(missing)}")
    if not tracking["coordinate_frame"].eq("fixed_pitch").fillna(False).all():
        raise ValueError("Shape calculations require fixed-pitch coordinates in metres.")

    players = tracking.loc[
        tracking["entity_type"].eq("player") & tracking["team_id"].notna() & tracking["player_id"].notna()
    ].copy()
    identity = FRAME + ["team_id"]
    players[["team_id", "player_id"]] = players[["team_id", "player_id"]].astype("string")
    if players.duplicated(identity + ["player_id"]).any():
        raise ValueError("Each player may appear only once per team and frame.")
    timestamps = players["timestamp_s"].to_numpy(dtype=float, na_value=np.nan)
    if players[FRAME].isna().any().any() or not (np.isfinite(timestamps) & (timestamps >= 0)).all():
        raise ValueError("Player frames require valid keys and finite non-negative timestamps.")
    if players[FRAME + ["timestamp_s"]].drop_duplicates().duplicated(FRAME).any():
        raise ValueError("Each frame must have one timestamp.")
    roles = players.get("role", pd.Series("", index=players.index, dtype="string"))
    players["role"] = (roles.astype("string").fillna("").str.lower()
                       .str.replace("_", " ", regex=False).str.replace("-", " ", regex=False).str.strip())
    players = players.loc[players["role"].ne("referee")].copy()
    players["valid_position"] = (
        players["x_m"].between(0, pitch.length) & players["y_m"].between(0, pitch.width)
    ).fillna(False)
    if "visible" in players:
        players["valid_position"] &= players["visible"].fillna(True)
    for column, minimum in (("confidence", min_confidence),
                            ("calibration_confidence", min_calibration_confidence)):
        if column in players:
            scores = pd.to_numeric(players[column], errors="coerce")
            players["valid_position"] &= players[column].isna() | scores.between(minimum, 1).fillna(False)

    results = []
    for key, observed in players.groupby(identity, sort=False, observed=True):
        source, match, _, period, _, team = key
        keeper_id = goalkeeper_ids.get((source, match, team))
        is_keeper = observed["role"].isin(["goalkeeper", "gk", "keeper"])
        if keeper_id is not None:
            is_keeper |= observed["player_id"].eq(keeper_id)
        goalkeeper_known = keeper_id is not None or bool(is_keeper.any())
        outfield = observed.loc[~is_keeper & observed["valid_position"]]
        count = len(outfield)
        row = dict(zip(identity, key))
        row.update(
            timestamp_s=observed["timestamp_s"].iloc[0],
            usable_outfield=count,
            expected_outfield=expected_outfield,
            coverage=min(count / expected_outfield, 1.0),
            goalkeeper_known=goalkeeper_known,
            shape_available=count >= min_outfield,
            defensive_line_method=None,
            defensive_line_x_m=np.nan,
            defender_ids=(),
            hull_vertices=(),
            player_positions=tuple(outfield[["player_id", "x_m", "y_m"]].itertuples(index=False, name=None)),
            **dict.fromkeys(METRICS, np.nan),
        )
        if row["shape_available"]:
            points = outfield[["x_m", "y_m"]].to_numpy(dtype=float)
            centroid = points.mean(axis=0)
            length, width = np.ptp(points, axis=0)
            hull, area = _hull(points)
            direction = directions.get((source, match, period, team))
            method, defenders, line_x, height = _defensive_line(
                outfield, direction, goalkeeper_known, fallback_defenders, pitch
            )
            row.update(
                centroid_x_m=centroid[0], centroid_y_m=centroid[1],
                width_m=width, depth_m=length,
                stretch_index_m=np.linalg.norm(points - centroid, axis=1).mean(),
                mean_pair_distance_m=pdist(points).mean(),
                occupied_area_m2=area,
                hull_vertices=hull,
                defensive_line_height_m=height,
                defensive_line_x_m=line_x,
                defensive_line_method=method,
                defender_ids=defenders,
            )
        results.append(row)
    fields = identity + ["timestamp_s", "usable_outfield", "expected_outfield", "coverage",
                         "goalkeeper_known", "shape_available", "defensive_line_method",
                         "defensive_line_x_m", "defender_ids", "hull_vertices", "player_positions"]
    return pd.DataFrame(results, columns=fields + METRICS)


def summarize_shape_windows(frames: pd.DataFrame, *, window_s: float = 10.0) -> pd.DataFrame:
    """Average valid frame metrics in non-overlapping, period-separated time windows."""
    if not np.isfinite(window_s) or window_s <= 0:
        raise ValueError("Window size must be finite and positive.")
    # Correct a one-ULP rounding error at a decimal window boundary.
    timestamps = frames["timestamp_s"].to_numpy(dtype=float)
    window_number = np.floor(np.nextafter(timestamps / window_s, np.inf))
    rows = frames.assign(window_start_s=window_number * window_s)
    keys = ["source", "match_id", "clock", "period", "team_id", "window_start_s"]
    groups = rows.groupby(keys, observed=True, sort=True)
    summary = groups.agg(
        frames_present=("frame_id", "size"),
        frames_with_shape=("shape_available", "sum"),
        frames_with_defensive_line=("defensive_line_height_m", "count"),
        mean_player_coverage=("coverage", "mean"),
    )
    summary["shape_frame_fraction"] = summary["frames_with_shape"] / summary["frames_present"]
    summary["defensive_line_frame_fraction"] = summary["frames_with_defensive_line"] / summary["frames_present"]
    summary["window_end_s"] = summary.index.get_level_values("window_start_s") + window_s
    return summary.join(groups[METRICS].mean()).reset_index()
