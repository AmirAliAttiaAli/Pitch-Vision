"""Plot one frame of team positions, compactness and defensive shape."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Polygon, Rectangle
import pandas as pd

if __name__ == "__main__" and not __package__:
    # Make the project package available when running this file directly.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from football_analytics.defensive_shape.metrics import FRAME
from football_analytics.tactical_data.preprocessing import Pitch


def plot_frame_shapes(frames: pd.DataFrame, *, pitch: Pitch = Pitch()) -> Figure:
    """Draw all supplied teams for a single frame and return the Matplotlib figure."""
    if len(frames[FRAME].drop_duplicates()) != 1 or frames["team_id"].duplicated().any():
        raise ValueError("Supply one frame with at most one row per team.")

    fig, ax = plt.subplots(figsize=(11, 7), layout="constrained")
    fig.set_facecolor("#f6f8fa")
    ax.set_facecolor("#edf4ed")
    pitch_ink = "#607367"
    ax.add_patch(Rectangle((0, 0), pitch.length, pitch.width, fill=False, color=pitch_ink))
    ax.vlines(pitch.length / 2, 0, pitch.width, color=pitch_ink, linewidth=1)
    ax.add_patch(Circle((pitch.length / 2, pitch.width / 2), min(9.15, pitch.width / 4),
                        fill=False, color=pitch_ink))
    box_depth, box_width = min(16.5, pitch.length / 4), min(40.32, pitch.width)
    for x in (0.0, pitch.length - box_depth):
        ax.add_patch(Rectangle((x, (pitch.width - box_width) / 2), box_depth, box_width,
                               fill=False, color=pitch_ink))
    ax.set(xlim=(-2, pitch.length + 2), ylim=(pitch.width + 2, -2), aspect="equal",
           xlabel="Pitch length (m)", ylabel="Pitch width (m)")
    ax.spines[["top", "right"]].set_visible(False)

    for index, (color, row) in enumerate(zip(plt.rcParams["axes.prop_cycle"](), frames.itertuples(index=False))):
        ink = color["color"]
        label = f"{row.team_id}  ({row.usable_outfield}/{row.expected_outfield} usable)"
        if not row.goalkeeper_known:
            label += " · goalkeeper unlabelled"
        if row.hull_vertices:
            ax.add_patch(Polygon(row.hull_vertices, color=ink, alpha=0.14))
        if row.player_positions:
            ids, x, y = zip(*row.player_positions)
            if index % 2 == 0:
                ax.scatter(x, y, color=ink, edgecolors="white", linewidths=0.8, zorder=3, label=label)
                label_offset, vertical_alignment = 5, "bottom"
            else:
                ax.scatter(x, y, marker="D", facecolors="none", edgecolors=ink, s=74,
                           linewidths=1.3, zorder=3, label=label)
                label_offset, vertical_alignment = -5, "top"
            for player_id, px, py in zip(ids, x, y):
                ax.annotate(player_id, (px, py), xytext=(0, label_offset), textcoords="offset points",
                            ha="center", va=vertical_alignment, color=ink, fontsize=7)
        else:
            ax.scatter([], [], color=ink, label=label)
        if row.shape_available:
            ax.scatter(row.centroid_x_m, row.centroid_y_m, marker="X", color=ink,
                       edgecolors="white", linewidths=0.8, s=110, zorder=4)
        if row.defensive_line_method:
            defenders = [point[2] for point in row.player_positions if point[0] in row.defender_ids]
            line_label = f"{row.team_id} line  {row.defensive_line_height_m:.1f} m"
            if row.defensive_line_method == "deepest_outfield":
                line_label += " (estimated)"
            ax.vlines(row.defensive_line_x_m, min(defenders), max(defenders), colors=ink,
                      linestyles="dashed", linewidth=2.3, label=line_label)
    first = frames.iloc[0]
    fig.suptitle("Team compactness and defensive shape", fontsize=17, fontweight="bold")
    ax.set_title(f"Period {first['period']}   •   {first['timestamp_s']:.2f} s on the source clock"
                 "   •   X marks each team centroid", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    return fig
