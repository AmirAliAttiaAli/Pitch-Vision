"""Render a match comparison and period-relative PPDA trends."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pandas as pd

if TYPE_CHECKING:
    from .ppda import PPDAResult


def plot_ppda(result: PPDAResult, *, team_names: Mapping[str, str] | None = None) -> Figure:
    """Plot the match ratios and one time series per team in each period."""
    names = {} if team_names is None else team_names
    periods = list(result.windows.groupby("period", sort=True))
    figure, axes = plt.subplots(
        1, 1 + len(periods), figsize=(4 + 4.4 * len(periods), 4.5), layout="constrained",
        squeeze=False,
    )
    comparison, *timeline_axes = axes[0]
    color_by_team = dict(zip(result.match["team_id"], ("#27768c", "#b85236")))
    for row in result.match.itertuples(index=False):
        label = names.get(row.team_id, row.team_id)
        value = 0 if pd.isna(row.ppda) else row.ppda
        comparison.bar(label, value, color=color_by_team[row.team_id], width=0.55)
        ratio = "Undefined" if pd.isna(row.ppda) else f"{row.ppda:.2f}"
        comparison.annotate(
            f"{ratio}\n{row.opposition_passes} passes / {row.defensive_actions} actions",
            (label, value), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9,
        )
    comparison.set_title("Match comparison")
    comparison.set_ylabel("Passes per defensive action")
    comparison.set_ylim(0, max(1, result.match["ppda"].fillna(0).max() * 1.28))
    plot_ceiling = max(1, result.windows["ppda"].fillna(0).max() * 1.12)
    for ax, (period, windows) in zip(timeline_axes, periods):
        for team, rows in windows.groupby("team_id", sort=True):
            ax.plot((rows["start_s"] + rows["end_s"]) / 120, rows["ppda"],
                    color=color_by_team[team], marker="o", markersize=4, label=names.get(team, team))
        ax.set(title=f"Period {period}", xlabel="Window midpoint (min from period start)",
               xlim=(0, windows["end_s"].max() / 60), ylim=(0, plot_ceiling))
        ax.legend(loc="upper left", frameon=False, fontsize=8)
    for ax in axes[0]:
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Pressing intensity · PPDA", fontweight="bold")
    return figure
