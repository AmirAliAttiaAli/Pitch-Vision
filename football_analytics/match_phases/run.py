"""Export a Task 8 event-only example from one StatsBomb match."""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.match_phases"

from ..expected_goals.model import predict_xg
from ..expected_threat.model import load_xt, score_xt
from ..pressing.ppda import calculate_ppda
from ..tactical_data.loaders import load_statsbomb_events
from .adapters import event_metrics
from .aggregation import aggregate_match, detect_changes


def _team_names(events: Path, index: Path | None) -> dict[str, str]:
    if index is None:
        return {}
    matches = json.loads(index.read_text(encoding="utf-8"))
    match = next((row for row in matches if str(row["match_id"]) == events.stem), None)
    if match is None:
        return {}
    return {str(match[side][f"{side}_id"]): match[side][f"{side}_name"]
            for side in ("home_team", "away_team")}


def main() -> None:
    """Combine event metrics, trained xG/xT models and a period-relative clock."""
    repo_root = Path(__file__).resolve().parents[2]
    sample_dir = repo_root / ".venv/task6-data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "events", nargs="?", type=Path,
        help="StatsBomb match JSON (default: .venv/task6-data/3788765.json in the repository)",
    )
    parser.add_argument("--xg-model", type=Path, default=repo_root / "Model/xg/xg.joblib")
    parser.add_argument("--xt-model", type=Path, default=repo_root / "Model/xt/xt.npz")
    parser.add_argument("--match-index", type=Path, help="Optional StatsBomb match list for team names.")
    parser.add_argument(
        "--report-dir", type=Path, default=repo_root / "artifacts/match_phases",
        help="report output directory (default: artifacts/match_phases in the repository)",
    )
    args = parser.parse_args()
    if args.events is None:
        args.events = sample_dir / "3788765.json"
        sample_index = sample_dir / "matches.json"
        if args.match_index is None and sample_index.is_file():
            args.match_index = sample_index
    if not args.events.is_file():
        parser.error(f"Match file not found at {args.events}. Pass a StatsBomb match JSON as the events argument.")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .plots import plot_trends

    xg = joblib.load(args.xg_model)
    xt = load_xt(args.xt_model)
    if xg.pitch != xt.grid.pitch:
        parser.error("The xG and xT models use different pitch dimensions.")
    events = load_statsbomb_events(args.events, pitch=xg.pitch)
    events = events.loc[events["period"].isin((1, 2, 3, 4))].copy()
    period_ends = events.groupby("period")["timestamp_s"].max()
    bounds = {int(period): (0.0, float(np.nextafter(end, np.inf))) for period, end in period_ends.items()}
    ppda = calculate_ppda(events, pitch=xg.pitch, periods=tuple(bounds))
    inputs = event_metrics(events, ppda_counted=ppda.counted_events, scored_xg=predict_xg(events, xg),
                           scored_xt=score_xt(events, xt), pitch=xg.pitch)
    results = aggregate_match(inputs, bounds)
    changes = detect_changes(results.intervals, thresholds={"ppda": 5, "field_tilt_pct": 20,
                                                            "xg": 0.25, "net_xt": 0.15})
    args.report_dir.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("match", results.match), ("periods", results.periods), ("fixed_windows", results.intervals),
        ("rolling", results.rolling), ("possession_phases", results.possession_phases), ("changes", changes),
    ):
        table.to_csv(args.report_dir / f"{name}.csv", index=False)
    chart_metrics = ("ppda", "field_tilt_pct", "xg", "net_xt")
    if results.rolling["metric"].isin(chart_metrics).any():
        figure = plot_trends(results.rolling, chart_metrics, team_names=_team_names(args.events, args.match_index))
        try:
            figure.savefig(args.report_dir / "tactical_timeline.png", dpi=145)
        finally:
            plt.close(figure)
    print(results.match.loc[results.match["metric"].isin(["ppda", "field_tilt_pct", "xg", "net_xt"]),
                            ["team_id", "metric", "value"]].round(3).to_string(index=False))
    print(f"Saved temporal reports in {args.report_dir}.")


if __name__ == "__main__":
    main()
