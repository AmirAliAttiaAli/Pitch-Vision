"""Plot rolling tactical trends on separate, period-relative axes."""

from collections.abc import Mapping

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

LABELS = {
    "xg": "xG in window",
    "net_xt": "Net xT in window",
    "ppda": "PPDA",
    "field_tilt_pct": "Field tilt (%)",
    "stretch_index_m": "Stretch index (m)",
    "defensive_line_height_m": "Defensive line (m)",
    "control_pct": "Pitch control (%)",
    "pressure_episodes": "Pressure episodes",
}


def plot_trends(
    rolling: pd.DataFrame, metrics: tuple[str, ...],
    *, team_names: Mapping[str, str] | None = None,
) -> Figure:
    """Render rolling metrics without connecting across halves or missing windows."""
    valid = rolling.loc[rolling["metric"].isin(metrics)]
    if valid.empty or rolling["window_s"].nunique() != 1:
        raise ValueError("Provide rolling results for the selected metrics and one window length.")
    metrics = tuple(metric for metric in dict.fromkeys(metrics) if metric in valid["metric"].values)
    team_names = {} if team_names is None else team_names
    periods = list(rolling.groupby("period", sort=True))
    names = sorted(valid["team_id"].astype(str).unique())
    figure, axes = plt.subplots(len(metrics), len(periods), figsize=(5.9 * len(periods), 2.5 * len(metrics)),
                                squeeze=False, sharey="row", layout="constrained")
    for column, (period, windows) in enumerate(periods):
        origin = windows["period_start_s"].iloc[0]
        step = windows["step_s"].iloc[0]
        # Use integer schedule positions so floating point timestamps cannot break joins.
        positions = np.rint((windows["end_s"] - origin - windows["window_s"]) / step).astype(int)
        windows = windows.assign(position=positions)
        schedule = np.arange(positions.max() + 1)
        ends = windows["window_s"].iloc[0] + schedule * step
        for row_num, metric in enumerate(metrics):
            ax = axes[row_num, column]
            data = windows.loc[windows["metric"].eq(metric)]
            for team in names:
                values = data.loc[data["team_id"].astype(str).eq(team)].set_index("position")["value"]
                ax.plot(ends / 60, values.reindex(schedule), label=team_names.get(team, team), linewidth=1.8)
            if row_num == 0:
                ax.set_title(f"Period {period}")
            if row_num == len(metrics) - 1:
                ax.set_xlabel("Minutes from period start")
            if column == 0:
                ax.set_ylabel(LABELS.get(metric, metric))
            ax.grid(alpha=0.25)
    axes[0, 0].legend(frameon=False)
    figure.suptitle(f"Tactical trends · trailing {rolling['window_s'].iloc[0] / 60:g}-minute windows",
                    fontweight="bold")
    return figure
