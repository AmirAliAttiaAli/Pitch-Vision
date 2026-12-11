"""Show the held-out probability calibration and a per-match shot map."""

from collections.abc import Mapping

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.expected_goals"

from ..tactical_data.preprocessing import Pitch


def plot_calibration(goals: np.ndarray, predictions: Mapping[str, np.ndarray]) -> Figure:
    """Compare predicted probabilities with observed goal frequency on held-out matches."""
    figure, ax = plt.subplots(figsize=(6.5, 5.5), layout="constrained")
    names = {"logistic_regression": "Logistic regression", "xgboost": "XGBoost"}
    upper = 0.2
    for name, probability in predictions.items():
        fraction, average = calibration_curve(goals, probability, n_bins=6, strategy="quantile")
        ax.plot(average, fraction, marker="o", label=names.get(name, name))
        upper = max(upper, float(average.max()), float(fraction.max()))
    upper = min(1, np.ceil((upper + 0.015) * 10) / 10)
    ax.plot([0, upper], [0, upper], "--", color="#777", label="Perfect calibration")
    ax.set(xlim=(0, upper), ylim=(0, upper), aspect="equal", xlabel="Mean predicted xG",
           ylabel="Observed fraction of shots scored", title="Calibration on held-out matches")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    return figure


def plot_shot_map(
    shots: pd.DataFrame, *, pitch: Pitch = Pitch(), goal_width_m: float = 7.32,
    team_names: Mapping[str, str] | None = None,
) -> Figure:
    """Plot one match in each shooter's attacking orientation."""
    valid = shots.dropna(subset=["xg"])
    if valid.empty or len(valid[["source", "match_id"]].drop_duplicates()) != 1:
        raise ValueError("Provide scored shots for exactly one match.")
    names = {} if team_names is None else team_names
    teams = list(valid.groupby("team_id", observed=True, dropna=False))
    figure, axes = plt.subplots(1, len(teams), figsize=(5.8 * len(teams), 4.6),
                                squeeze=False, layout="constrained")
    visible_x = min(pitch.length / 2, valid["shot_x_m"].min())
    goal_posts = [(pitch.width - goal_width_m) / 2, (pitch.width + goal_width_m) / 2]
    for ax, (team, rows) in zip(axes[0], teams):
        ax.set_facecolor("#edf4ed")
        for depth, width in ((16.5, goal_width_m + 33), (5.5, goal_width_m + 11)):
            depth, width = min(depth, pitch.length), min(width, pitch.width)
            ax.add_patch(Rectangle((pitch.length - depth, (pitch.width - width) / 2), depth, width,
                                   fill=False, edgecolor="#85978c", linewidth=0.8))
        ax.axvline(pitch.length, color="#567264", linewidth=1)
        ax.plot([pitch.length, pitch.length], goal_posts, color="#253744", linewidth=4)
        x, y, xg = rows["shot_x_m"], rows["shot_y_m"], rows["xg"]
        goal = rows["goal"].eq(1).fillna(False)
        ax.scatter(x, y, s=27 + 350 * xg, color="#31788e", alpha=0.60, label="Shot")
        if goal.any():
            ax.scatter(x[goal], y[goal], s=27 + 350 * xg[goal], facecolors="none",
                       edgecolors="#7c2622", linewidths=1.7, label="Goal")
        ax.set(xlim=(visible_x - 2, pitch.length + 1), ylim=(pitch.width, 0), aspect="equal",
               xlabel="Pitch length (m) →", ylabel="Pitch width (m)",
               title=f"{names.get(str(team), str(team))} · {xg.sum():.2f} xG")
        ax.legend(frameon=False, loc="upper left")
    figure.suptitle("Non-penalty shots · marker size increases with predicted xG", fontweight="bold")
    return figure
