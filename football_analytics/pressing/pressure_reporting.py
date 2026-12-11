"""Summarize, visualize and evaluate the rule-based pressure episodes."""

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.pressing"

from ..tactical_data.preprocessing import Pitch
from ..territory.metrics import PERIOD

TEAM_PERIOD = PERIOD + ["pressing_team_id"]
OUTCOMES = ["recovery", "backward_pass", "no_outcome", "unobserved"]


def summarize_pressure(events: pd.DataFrame) -> pd.DataFrame:
    """Count episodes, triggers and observable outcomes for each pressing team and period."""
    grouped = events.groupby(TEAM_PERIOD, observed=True)
    result = grouped.agg(
        pressure_events=("start_s", "size"),
        backward_pass_triggers=("backward_pass_trigger", "sum"),
        touchline_pass_triggers=("touchline_pass_trigger", "sum"),
        mean_duration_s=("duration_s", "mean"),
    )
    outcomes = (events.groupby(TEAM_PERIOD + ["outcome"], observed=True).size()
                .unstack("outcome").reindex(columns=OUTCOMES).fillna(0).astype(int))
    result = result.join(outcomes)
    observed = (result["pressure_events"] - result["unobserved"]).replace(0, np.nan)
    result["recovery_pct_observed"] = 100 * result["recovery"] / observed
    result["backward_pass_pct_observed"] = 100 * result["backward_pass"] / observed
    return result.reset_index()


def pressure_zones(
    events: pd.DataFrame, *, pitch: Pitch = Pitch(), bins: tuple[int, int] = (6, 4),
) -> pd.DataFrame:
    """Count episode start locations in fixed-pitch grid cells."""
    nx, ny = bins
    if not all(isinstance(value, int) and value > 0 for value in bins):
        raise ValueError("Pressure zone counts need positive integer bin counts.")
    rows = events.copy()
    rows["x_bin"] = np.minimum((rows["x_m"] / pitch.length * nx).astype(int), nx - 1)
    rows["y_bin"] = np.minimum((rows["y_m"] / pitch.width * ny).astype(int), ny - 1)
    return rows.groupby(TEAM_PERIOD + ["x_bin", "y_bin"], observed=True).size().reset_index(name="pressure_events")


def plot_pressure_zones(
    zones: pd.DataFrame, *, pitch: Pitch = Pitch(), bins: tuple[int, int] = (6, 4),
) -> Figure:
    """Plot pressure-event counts with shared color limits for one match period."""
    if zones.empty or len(zones[PERIOD].drop_duplicates()) != 1:
        raise ValueError("Select pressure zones for one non-empty match period.")
    nx, ny = bins
    teams = list(zones.groupby("pressing_team_id", observed=True))
    figure, axes = plt.subplots(1, len(teams), figsize=(5.8 * len(teams), 4.4),
                                squeeze=False, layout="constrained")
    for ax, (team, rows) in zip(axes[0], teams):
        grid = np.zeros((ny, nx))
        grid[rows["y_bin"].astype(int), rows["x_bin"].astype(int)] = rows["pressure_events"]
        image = ax.imshow(grid, extent=(0, pitch.length, pitch.width, 0), cmap="YlGnBu",
                          vmin=0, vmax=zones["pressure_events"].max(), interpolation="nearest")
        ax.axvline(pitch.length / 2, color="#555", linewidth=0.9, linestyle=":")
        ax.set(title=f"Pressing team · {team}", xlabel="Pitch length (m)", ylabel="Pitch width (m)")
    figure.colorbar(image, ax=list(axes[0]), label="Estimated pressure episodes", shrink=0.8)
    figure.suptitle("Pressure episode start locations", fontweight="bold")
    return figure


def evaluate_pressure(
    estimated: pd.DataFrame, annotated: pd.DataFrame, *, min_iou: float = 0.3,
) -> dict[str, int | float | None]:
    """Match hand-labelled intervals one-to-one by pressing team, defender and overlap."""
    if not 0 < min_iou <= 1:
        raise ValueError("min_iou must be in (0, 1].")
    keys = TEAM_PERIOD + ["defender_id"]
    for rows in (estimated, annotated):
        times = rows[["start_s", "end_s"]].to_numpy(dtype=float)
        if rows[keys].isna().any().any() or not np.isfinite(times).all() or not (times[:, 1] > times[:, 0]).all():
            raise ValueError("Evaluation requires complete identities and finite positive intervals.")
    labelled = dict(iter(annotated.groupby(keys, observed=True)))
    matched = 0
    for key, group in estimated.groupby(keys, observed=True):
        if key not in labelled:
            continue
        pred = group[["start_s", "end_s"]].to_numpy(dtype=float)
        truth = labelled[key][["start_s", "end_s"]].to_numpy(dtype=float)
        overlap = np.maximum(
            0, np.minimum(pred[:, None, 1], truth[:, 1]) - np.maximum(pred[:, None, 0], truth[:, 0])
        )
        union = (pred[:, 1] - pred[:, 0])[:, None] + (truth[:, 1] - truth[:, 0]) - overlap
        iou = overlap / union
        eligible = iou >= min_iou
        weights = np.where(eligible, min(len(pred), len(truth)) + 1 + iou, 0)
        row, column = linear_sum_assignment(weights, maximize=True)
        matched += int(eligible[row, column].sum())
    return dict(
        true_positives=matched, false_positives=len(estimated) - matched, false_negatives=len(annotated) - matched,
        precision=matched / len(estimated) if len(estimated) else None,
        recall=matched / len(annotated) if len(annotated) else None,
        f1=2 * matched / (len(estimated) + len(annotated)) if len(estimated) + len(annotated) else None,
    )
