"""Train xG on StatsBomb match files and export the model and held-out results."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.expected_goals"

from ..tactical_data.preprocessing import Pitch
from ..tactical_data.loaders import load_statsbomb_events
from .model import aggregate_xg, train_xg


def main() -> None:
    """Train from a directory of StatsBomb event JSON files named by match ID."""
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "events_dir", nargs="?", type=Path, default=repo_root / ".venv/task6-data",
        help="StatsBomb event JSON directory (default: .venv/task6-data in the repository)",
    )
    parser.add_argument(
        "--model-dir", type=Path, default=repo_root / "artifacts/xg/model",
        help="model output directory (default: artifacts/xg/model in the repository)",
    )
    parser.add_argument(
        "--report-dir", type=Path, default=repo_root / "artifacts/xg/reports",
        help="report output directory (default: artifacts/xg/reports in the repository)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    files = sorted(
        path for path in args.events_dir.glob("*.json") if path.stem.isdecimal() and path.is_file()
    )
    if not files:
        parser.error(
            f"No event JSON files found in {args.events_dir}. "
            "Pass a directory containing files named by numeric StatsBomb match ID."
        )
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import xgboost
    from .plots import plot_calibration, plot_shot_map

    pitch = Pitch()
    # Filter to shots before combining matches so memory use stays small.
    shot_sets = []
    for path in files:
        feed = load_statsbomb_events(path, pitch=pitch)
        shot_sets.append(feed.loc[feed["event_type"].eq("shot")].copy())
    model, metrics, splits, predictions = train_xg(
        pd.concat(shot_sets, ignore_index=True), pitch=pitch, seed=args.seed,
    )
    scored = splits["test"].assign(xg=predictions[model.name])
    selected_match = scored["match_id"].value_counts().idxmax()
    one_match = scored.loc[scored["match_id"].eq(selected_match)]
    names = {}
    manifest = args.events_dir / "matches.json"
    if manifest.is_file():
        matches = json.loads(manifest.read_text(encoding="utf-8-sig"))
        chosen = next((row for row in matches if str(row["match_id"]) == selected_match), None)
        if chosen is not None:
            names = {str(chosen[f"{side}_team"][f"{side}_team_id"]):
                     chosen[f"{side}_team"][f"{side}_team_name"] for side in ("home", "away")}

    args.report_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.report_dir / "heldout_shots.csv", index=False)
    aggregate_xg(scored).to_csv(args.report_dir / "team_xg.csv", index=False)
    aggregate_xg(scored, by_player=True).to_csv(args.report_dir / "player_xg.csv", index=False)
    for figure, name in (
        (plot_calibration(scored["goal"].to_numpy(dtype=int), predictions), "xg_calibration.png"),
        (plot_shot_map(one_match, pitch=pitch, goal_width_m=model.goal_width_m, team_names=names), "xg_shot_map.png"),
    ):
        try:
            figure.savefig(args.report_dir / name, dpi=150)
        finally:
            plt.close(figure)

    model_path = args.model_dir / "xg.joblib"
    joblib.dump(model, model_path, compress=3)
    report = {
        "selected_model": model.name, "selection_metric": "validation_log_loss", "seed": args.seed,
        "shot_map_match_id": selected_match, "shot_map_teams": names,
        "pitch_length_m": pitch.length, "pitch_width_m": pitch.width, "goal_width_m": model.goal_width_m,
        "splits": {name: {"matches": sorted(data["match_id"].unique().tolist()), "shots": len(data),
                          "goals": int(data["goal"].sum())} for name, data in splits.items()},
        "model_comparison": metrics.to_dict(orient="records"),
        "versions": {"scikit_learn": sklearn.__version__, "xgboost": xgboost.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__, "joblib": joblib.__version__},
    }
    (args.model_dir / "training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(metrics.round(4).to_string(index=False))
    print(f"Selected {model.name}. Saved {model_path} and reports in {args.report_dir}.")


if __name__ == "__main__":
    main()
