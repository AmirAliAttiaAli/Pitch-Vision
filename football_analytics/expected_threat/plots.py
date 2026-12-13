"""Plot learned zone values and the most threatening moves in an example match."""

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle
import pandas as pd

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.expected_threat"

from .model import XTModel


def _draw_pitch(ax: Axes, model: XTModel, *, ink: str) -> None:
    pitch = model.grid.pitch
    ax.add_patch(Rectangle((0, 0), pitch.length, pitch.width, fill=False, edgecolor=ink))
    ax.axvline(pitch.length / 2, color=ink, linewidth=0.8)
    ax.add_patch(Circle((pitch.length / 2, pitch.width / 2), min(9.15, pitch.width / 4),
                        fill=False, edgecolor=ink, linewidth=0.8))
    for depth, width in ((16.5, 40.32), (5.5, 18.32)):
        depth, width = min(depth, pitch.length / 2), min(width, pitch.width)
        for x in (0, pitch.length - depth):
            ax.add_patch(Rectangle((x, (pitch.width - width) / 2), depth, width,
                                   fill=False, edgecolor=ink, linewidth=0.8))
    ax.set(xlim=(0, pitch.length), ylim=(pitch.width, 0), aspect="equal",
           xlabel="Pitch length (m) → attacking goal", ylabel="Pitch width (m)")


def plot_xt_grid(model: XTModel) -> Figure:
    """Show the learned probability at each cell on the attacking-oriented pitch."""
    grid = model.grid
    figure, ax = plt.subplots(figsize=(9, 5.6), layout="constrained")
    image = ax.imshow(100 * model.values.reshape(grid.ny, grid.nx),
                      extent=(0, grid.pitch.length, grid.pitch.width, 0),
                      cmap="magma", interpolation="nearest")
    _draw_pitch(ax, model, ink="#d7d3cf")
    ax.set_title(f"Expected threat · {grid.nx} × {grid.ny} cells", fontweight="bold")
    figure.colorbar(image, ax=ax, shrink=0.82, label="Modelled chance of scoring before termination (%)")
    return figure


def plot_top_moves(scored: pd.DataFrame, model: XTModel, *, limit: int = 6) -> Figure:
    """Plot the highest positive-xT passes and carries in one match."""
    if len(scored[["source", "match_id"]].drop_duplicates()) != 1 or limit < 1:
        raise ValueError("Provide actions from one match and a positive move limit.")
    top = scored.loc[scored["xt_added"].gt(0)].nlargest(limit, "xt_added")
    figure, ax = plt.subplots(figsize=(9, 5.6), layout="constrained")
    ax.set_facecolor("#edf4ed")
    _draw_pitch(ax, model, ink="#86998e")
    for number, row in enumerate(top.itertuples(index=False), start=1):
        color = "#206681" if row.event_type == "pass" else "#a04231"
        ax.annotate("", xy=(row.destination_x_m, row.destination_y_m), xytext=(row.start_x_m, row.start_y_m),
                    arrowprops=dict(arrowstyle="->", color=color, linewidth=1.8))
        ax.text(row.start_x_m, row.start_y_m, f"{number}", color=color,
                fontsize=9, fontweight="bold", bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1))
    if top.empty:
        ax.text(0.5, 0.5, "No positive-xT moves", transform=ax.transAxes, ha="center")
    ax.set_title("Highest positive-xT moves · blue passes and red carries", fontweight="bold")
    return figure
