"""Fit xT on StatsBomb JSON and export a reusable grid and held-out reports."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.expected_threat"

from ..tactical_data.loaders import load_statsbomb_events
from .evaluation import evaluate_xt, possession_targets, split_matches
from .model import ACTION_TYPES, Grid, aggregate_xt, fit_xt, save_xt, score_xt


def main() -> None:
    """Train from numeric StatsBomb event files in a local directory."""
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "events_dir", nargs="?", type=Path, default=repo_root / ".venv/task6-data",
        help="StatsBomb event JSON directory (default: .venv/task6-data in the repository)",
    )
    parser.add_argument(
        "--model-dir", type=Path, default=repo_root / "artifacts/xt/model",
        help="model output directory (default: artifacts/xt/model in the repository)",
    )
    parser.add_argument(
        "--report-dir", type=Path, default=repo_root / "artifacts/xt/reports",
        help="report output directory (default: artifacts/xt/reports in the repository)",
    )
    parser.add_argument("--columns", type=int, default=16)
    parser.add_argument("--rows", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    paths = sorted(
        path for path in args.events_dir.glob("*.json") if path.stem.isdecimal() and path.is_file()
    )
    if not paths:
        parser.error(
            f"No event JSON files found in {args.events_dir}. "
            "Pass a directory containing files named by numeric StatsBomb match ID."
        )

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .plots import plot_top_moves, plot_xt_grid

    grid = Grid(args.columns, args.rows)
    feeds = []
    for path in paths:
        events = load_statsbomb_events(path, pitch=grid.pitch)
        feeds.append(events.loc[events["event_type"].isin(ACTION_TYPES)].copy())
    train, test = split_matches(pd.concat(feeds, ignore_index=True), seed=args.seed)
    model = fit_xt(train, grid)
    train_scored, test_scored = score_xt(train, model), score_xt(test, model)
    train_labels = possession_targets(train_scored)
    labelled = possession_targets(test_scored)
    metrics = evaluate_xt(labelled, baseline_rate=train_labels["goal_before_terminal"].mean())
    moves = test_scored.loc[test_scored["xt_added"].notna()]
    if moves.empty:
        raise ValueError("The held-out matches contain no scored passes or carries.")
    example_id = str(moves["match_id"].value_counts().idxmax())
    example = moves.loc[moves["match_id"].eq(example_id)]

    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    save_xt(model, args.model_dir / "xt.npz")
    cells = np.arange(grid.size)
    pd.DataFrame(dict(
        cell=cells, x_bin=cells % grid.nx, y_bin=cells // grid.nx, xt=model.values,
        actions=model.action_counts, shot_probability=model.shot_probability,
        goal_given_shot_probability=model.goal_probability, move_probability=model.move_probability,
        move_success_probability=model.transition.sum(axis=1),
    )).to_csv(args.report_dir / "xt_grid.csv", index=False)
    columns = ["source", "match_id", "period", "event_id", "team_id", "player_id", "event_type", "timestamp_s",
               "start_x_m", "start_y_m", "destination_x_m", "destination_y_m", "start_xt", "end_xt", "xt_added"]
    moves[columns].to_csv(args.report_dir / "heldout_moves.csv", index=False)
    aggregate_xt(test_scored, by_period=True).to_csv(args.report_dir / "team_xt.csv", index=False)
    aggregate_xt(test_scored, by_player=True, by_period=True).to_csv(args.report_dir / "player_xt.csv", index=False)
    for figure, filename in (
        (plot_xt_grid(model), "xt_heatmap.png"),
        (plot_top_moves(example, model), "xt_top_moves.png"),
    ):
        try:
            figure.savefig(args.report_dir / filename, dpi=150)
        finally:
            plt.close(figure)
    report = dict(
        grid=dict(columns=grid.nx, rows=grid.ny, pitch_length_m=grid.pitch.length, pitch_width_m=grid.pitch.width),
        seed=args.seed, iterations=model.iterations, training_actions=int(model.action_counts.sum()),
        training_matches=sorted(train["match_id"].unique().tolist()),
        heldout_matches=sorted(test["match_id"].unique().tolist()),
        heldout_scored_moves=len(moves), example_match_id=example_id,
        heldout_metrics=metrics,
    )
    (args.model_dir / "training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved {grid.nx} × {grid.ny} xT grid after {model.iterations} iterations. Scored {len(moves):,} held-out moves.")


if __name__ == "__main__":
    main()
