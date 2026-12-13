"""Replay saved-model evaluation on the original held-out StatsBomb matches."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.integration"

from ..expected_goals.model import predict_xg
from ..expected_threat.evaluation import evaluate_xt, possession_targets
from ..expected_threat.model import load_xt, score_xt
from ..pressing.pressure_reporting import evaluate_pressure
from ..tactical_data.loaders import load_statsbomb_events
from .schema import read_table


def _match_ids(*groups: list[str]) -> set[str]:
    """Require complete, pairwise-disjoint recorded match splits."""
    claimed = set()
    for group in groups:
        ids = set(group)
        if not ids or len(ids) != len(group) or claimed.intersection(ids):
            raise ValueError("Model metadata must identify nonempty, disjoint match splits.")
        claimed.update(ids)
    return set(groups[-1])


def evaluate_saved_models(event_dir: Path, xg_dir: Path, xt_dir: Path) -> dict:
    """Load trusted model files and score their documented untouched partitions."""
    xg_meta = json.loads((xg_dir / "training_report.json").read_text(encoding="utf-8"))
    xt_meta = json.loads((xt_dir / "training_report.json").read_text(encoding="utf-8"))
    xg = joblib.load(xg_dir / "xg.joblib")
    xt = load_xt(xt_dir / "xt.npz")
    if xg.pitch != xt.grid.pitch:
        raise ValueError("Model pitch dimensions must agree.")
    xg_ids = _match_ids(*(xg_meta["splits"][key]["matches"] for key in ("train", "validation", "test")))
    xt_ids = _match_ids(xt_meta["training_matches"], xt_meta["heldout_matches"])
    events = pd.concat([load_statsbomb_events(event_dir / f"{match}.json", pitch=xg.pitch)
                        for match in sorted(xg_ids | xt_ids)], ignore_index=True)
    shots = predict_xg(events.loc[events["match_id"].isin(xg_ids)], xg).dropna(subset=["goal", "xg"])
    target = shots["goal"].to_numpy(dtype=int)
    train = xg_meta["splits"]["train"]
    baseline = np.full(len(shots), train["goals"] / train["shots"])
    if len(shots) != xg_meta["splits"]["test"]["shots"]:
        raise ValueError("xG evaluation shot count differs from the recorded held-out cohort.")
    scored = score_xt(events.loc[events["match_id"].isin(xt_ids)], xt)
    labels = possession_targets(scored)
    xt_metrics = evaluate_xt(labels, baseline_rate=xt_meta["heldout_metrics"]["baseline_rate"])
    if xt_metrics["actions"] != xt_meta["heldout_metrics"]["actions"]:
        raise ValueError("xT evaluation action count differs from the recorded held-out cohort.")
    return {
        "schema_version": 1,
        "xg": {
            "model": xg.name, "heldout_matches": sorted(xg_ids), "shots": len(shots), "goals": int(target.sum()),
            "log_loss": log_loss(target, shots["xg"]), "brier": brier_score_loss(target, shots["xg"]),
            "roc_auc": roc_auc_score(target, shots["xg"]),
            "baseline_log_loss": log_loss(target, baseline), "baseline_brier": brier_score_loss(target, baseline),
        },
        "xt": {"heldout_matches": sorted(xt_ids), "scored_moves": int(scored["xt_added"].notna().sum()), **xt_metrics},
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "events_dir", nargs="?", type=Path, default=repo_root / ".venv/task6-data",
        help="StatsBomb event directory (default: .venv/task6-data in the repository)",
    )
    parser.add_argument("--xg-dir", type=Path, default=repo_root / "Model/xg")
    parser.add_argument("--xt-dir", type=Path, default=repo_root / "Model/xt")
    parser.add_argument("--pressure-estimates", type=Path)
    parser.add_argument("--pressure-labels", type=Path)
    parser.add_argument(
        "--output", type=Path, default=repo_root / "artifacts/integration/heldout_evaluation.json",
        help="evaluation output (default: artifacts/integration/heldout_evaluation.json in the repository)",
    )
    args = parser.parse_args()
    if bool(args.pressure_estimates) != bool(args.pressure_labels):
        parser.error("Supply both pressure estimates and independent annotations.")
    try:
        results = evaluate_saved_models(args.events_dir, args.xg_dir, args.xt_dir)
        if args.pressure_labels:
            results["pressure"] = evaluate_pressure(read_table(args.pressure_estimates),
                                                    read_table(args.pressure_labels))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved held-out evaluation to {args.output}.")


if __name__ == "__main__":
    main()
