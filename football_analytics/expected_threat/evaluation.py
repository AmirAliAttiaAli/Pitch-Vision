"""Validate cell values on unseen matches with possession-sequence outcomes."""

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.expected_threat"

from .model import MATCH


def split_matches(events: pd.DataFrame, *, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep every event in a match on the same side of an 80/20 train/test split."""
    groups = pd.MultiIndex.from_frame(events[MATCH]).factorize()[0]
    if len(np.unique(groups)) < 5:
        raise ValueError("Use at least five matches for held-out xT evaluation.")
    train, test = next(GroupShuffleSplit(test_size=0.2, n_splits=1, random_state=seed)
                       .split(events, groups=groups))
    return events.iloc[train], events.iloc[test]


def possession_targets(scored: pd.DataFrame) -> pd.DataFrame:
    """Label whether the first terminal action after each action start is a non-penalty goal."""
    keys = MATCH + ["period", "possession_id", "team_id"]
    if missing := set(keys + ["timestamp_s"]).difference(scored.columns):
        raise ValueError(f"Missing xT evaluation fields: {sorted(missing)}")
    rows = scored.dropna(subset=keys + ["timestamp_s"]).reset_index(drop=True)
    ordering = keys + (["event_index"] if "event_index" in rows and rows["event_index"].notna().all()
                       else ["timestamp_s"])
    rows = rows.sort_values(ordering, kind="stable", ignore_index=True)
    labels = np.full(len(rows), np.nan)
    for _, segment in rows.groupby(keys, sort=False, observed=True):
        terminal = 0.0
        for row in reversed(list(segment.itertuples())):
            if row.event_type == "shot":
                terminal = float(row.goal) if pd.notna(row.goal) else np.nan
            elif not row.successful_move:
                terminal = 0.0
            labels[row.Index] = terminal
    rows["goal_before_terminal"] = labels
    return rows.loc[rows["event_type"].ne("penalty")].dropna(
        subset=["start_xt", "goal_before_terminal"]
    ).reset_index(drop=True)


def evaluate_xt(labelled: pd.DataFrame, *, baseline_rate: float) -> dict:
    """Evaluate probabilities against terminal outcomes and a training-rate baseline."""
    target = labelled["goal_before_terminal"].to_numpy(dtype=int)
    if not len(target) or not np.isfinite(baseline_rate) or not 0 <= baseline_rate <= 1:
        raise ValueError("Evaluation needs labelled actions and a valid training baseline probability.")
    predictions = labelled["start_xt"].to_numpy(dtype=float)
    baseline = np.full(len(target), baseline_rate)
    return dict(
        actions=len(target), positive_labels=int(target.sum()), goal_rate=float(target.mean()),
        mean_xt=float(predictions.mean()), baseline_rate=float(baseline_rate),
        brier=brier_score_loss(target, predictions), baseline_brier=brier_score_loss(target, baseline),
        log_loss=log_loss(target, predictions, labels=[0, 1]), baseline_log_loss=log_loss(target, baseline, labels=[0, 1]),
        roc_auc=roc_auc_score(target, predictions) if len(np.unique(target)) == 2 else None,
    )
