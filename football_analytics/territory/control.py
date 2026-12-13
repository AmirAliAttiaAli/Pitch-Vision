"""Compute nearest-player Voronoi regions clipped to the visible pitch."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.territory"

from .metrics import PERIOD, valid_positions
from ..tactical_data.preprocessing import Pitch


@dataclass(frozen=True)
class ControlRegion:
    """One Voronoi polygon and its nearest observed player or coincident players."""

    player_ids: tuple[str, ...]
    team_id: str | None
    site: tuple[float, float]
    vertices: tuple[tuple[float, float], ...]
    area_m2: float


def _clip(polygon: np.ndarray, normal: np.ndarray, midpoint: np.ndarray) -> np.ndarray:
    """Keep the side of a perpendicular bisector closer to the reference site."""
    values = (polygon - midpoint) @ normal
    vertices = []
    for i, current in enumerate(polygon):
        previous = polygon[i - 1]
        start, end = values[i - 1], values[i]
        if (start <= 0) != (end <= 0):
            vertices.append(previous + start / (start - end) * (current - previous))
        if end <= 0:
            vertices.append(current)
    return np.asarray(vertices, dtype=float).reshape(-1, 2)


def _area(vertices: np.ndarray) -> float:
    """Calculate polygon area using the shoelace formula."""
    if len(vertices) < 3:
        return 0.0
    x, y = (vertices - vertices[0]).T
    return float(abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2)


def pitch_control(
    tracking_frame: pd.DataFrame,
    *,
    visible_bounds: tuple[float, float, float, float],
    pitch: Pitch = Pitch(),
    min_players_per_team: int = 1,
) -> tuple[list[ControlRegion], pd.DataFrame]:
    """Return clipped regions and control shares for one frame and visible rectangle."""
    xmin, ymin, xmax, ymax = visible_bounds
    if not (0 <= xmin < xmax <= pitch.length and 0 <= ymin < ymax <= pitch.width):
        raise ValueError("Visible bounds must form a non-empty rectangle inside the pitch.")
    if not isinstance(min_players_per_team, int) or min_players_per_team < 1:
        raise ValueError("min_players_per_team must be a positive integer.")
    if len(tracking_frame[PERIOD + ["frame_id"]].drop_duplicates()) != 1:
        raise ValueError("Pitch control expects exactly one tracking frame.")
    if not tracking_frame["coordinate_frame"].eq("fixed_pitch").fillna(False).all():
        raise ValueError("Pitch control requires a fixed pitch frame.")
    players = tracking_frame.loc[
        tracking_frame["entity_type"].eq("player") & valid_positions(tracking_frame, pitch)
        & tracking_frame["team_id"].notna() & tracking_frame["player_id"].notna()
    ].copy()
    if players.duplicated(["team_id", "player_id"]).any():
        raise ValueError("Each player may appear only once in a frame.")
    counts = players.groupby("team_id", observed=True).size()
    if len(counts) != 2 or (counts < min_players_per_team).any():
        raise ValueError("The frame needs enough usable positions from both teams.")

    rectangle = np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]])
    site_groups = list(players.groupby(["x_m", "y_m"], sort=False))
    sites = np.asarray([site for site, _ in site_groups], dtype=float)
    regions = []
    for index, (site, occupants) in enumerate(site_groups):
        polygon = rectangle.copy()
        for other in np.delete(sites, index, axis=0):
            point = sites[index]
            difference = other - point
            polygon = _clip(polygon, difference, (other + point) / 2)
            if not len(polygon):
                break
        teams = occupants["team_id"].astype(str).unique()
        regions.append(ControlRegion(
            tuple(occupants["player_id"].astype(str)), teams[0] if len(teams) == 1 else None,
            tuple(map(float, site)), tuple(map(tuple, polygon.tolist())), _area(polygon),
        ))
    visible_area = _area(rectangle)
    areas: dict[str | None, float] = dict.fromkeys(counts.index.astype(str), 0.0)
    for region in regions:
        areas[region.team_id] = areas.get(region.team_id, 0.0) + region.area_m2
    totals = pd.DataFrame(areas.items(), columns=["team_id", "area_m2"])
    totals["control_pct"] = 100 * totals["area_m2"] / visible_area
    totals["visible_area_m2"] = visible_area
    totals["usable_players"] = totals["team_id"].map(counts.rename(index=str)).astype("Int64")
    return regions, totals
