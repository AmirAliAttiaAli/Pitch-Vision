"""Draw fixed-pitch occupancy and nearest-player control maps."""

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
import numpy as np
import pandas as pd

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.territory"

from .control import ControlRegion
from .metrics import PERIOD
from ..tactical_data.preprocessing import Pitch


def _draw_pitch(ax: Axes, pitch: Pitch) -> None:
    ax.set(xlim=(0, pitch.length), ylim=(pitch.width, 0), aspect="equal",
           xlabel="Pitch length (m)", ylabel="Pitch width (m)")
    for x in (pitch.length / 3, 2 * pitch.length / 3):
        ax.axvline(x, color="#454d51", linestyle=":", alpha=0.7, linewidth=0.9)


def plot_occupancy(
    occupancy: pd.DataFrame, *, pitch: Pitch = Pitch(), bins: tuple[int, int] = (6, 4),
) -> Figure:
    """Plot each team's share of observations per grid cell on a common color scale."""
    if occupancy.empty or "player_id" in occupancy or len(occupancy[PERIOD].drop_duplicates()) != 1:
        raise ValueError("Provide team occupancy for one non-empty match period.")
    nx, ny = bins
    teams = list(occupancy.groupby("team_id", observed=True))
    figure, axes = plt.subplots(1, len(teams), figsize=(5.4 * len(teams), 4.4),
                                squeeze=False, layout="constrained")
    ceiling = occupancy["occupancy_pct"].max()
    for ax, (name, rows) in zip(axes[0], teams):
        grid = np.zeros((ny, nx))
        grid[rows["y_bin"].to_numpy(dtype=int), rows["x_bin"].to_numpy(dtype=int)] = rows["occupancy_pct"]
        image = ax.imshow(grid, extent=(0, pitch.length, pitch.width, 0), cmap="YlGnBu",
                          vmin=0, vmax=ceiling, interpolation="nearest")
        ax.set_title(str(name).title())
        _draw_pitch(ax, pitch)
    figure.colorbar(image, ax=axes.ravel().tolist(), label="Share of team observations (%)", shrink=0.8)
    figure.suptitle("Player occupancy by pitch zone", fontweight="bold")
    return figure


def plot_control(
    regions: list[ControlRegion], totals: pd.DataFrame, *, pitch: Pitch = Pitch(),
) -> Figure:
    """Show the clipped region polygons and team control percentages."""
    figure, ax = plt.subplots(figsize=(8.5, 5.6), layout="constrained")
    ax.set_facecolor("#f7f7f7")
    teams = totals["team_id"].dropna().astype(str).tolist()
    colors = dict(zip(teams, ("#27768c", "#b85236")))
    for region in regions:
        color = colors.get(region.team_id, "#777777")
        if region.vertices:
            ax.add_patch(Polygon(region.vertices, facecolor=color, edgecolor=color, alpha=0.30))
        ax.scatter(*region.site, color=color, edgecolors="white", s=40, zorder=4)
    labels = []
    for row in totals.itertuples(index=False):
        label = "Shared positions" if pd.isna(row.team_id) else str(row.team_id).title()
        labels.append(f"{label} {row.control_pct:.1f}%")
    figure.suptitle("Nearest-player pitch control", fontweight="bold")
    ax.set_title("   ·   ".join(labels), fontsize=11)
    _draw_pitch(ax, pitch)
    return figure

