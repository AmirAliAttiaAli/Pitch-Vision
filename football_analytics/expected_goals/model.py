"""Build shot features, compare classifiers and estimate expected goals."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.expected_goals"

from ..tactical_data.preprocessing import Pitch

NUMERIC = ["distance_m", "angle_rad"]
CATEGORICAL = ["body_part", "shot_type"]
ID_COLUMNS = ["source", "match_id", "event_id", "team_id", "player_id"]
NON_GOAL_OUTCOMES = {"blocked", "off t", "post", "saved", "saved off target", "saved to post", "wayward"}


@dataclass(frozen=True)
class XGModel:
    """Keep the fitted preprocessing and classifier with its pitch assumptions."""

    name: str
    pipeline: Pipeline
    pitch: Pitch
    goal_width_m: float


def shot_geometry(
    x: pd.Series, y: pd.Series, *, pitch: Pitch = Pitch(), goal_width_m: float = 7.32,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate goal-centre distance and the angle between the two goalposts."""
    if not np.isfinite(goal_width_m) or not 0 < goal_width_m <= pitch.width:
        raise ValueError("Goal width must be positive and no wider than the pitch.")
    x = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    y = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    valid = (x >= 0) & (x <= pitch.length) & (y >= 0) & (y <= pitch.width)
    depth = np.where(valid, pitch.length - x, np.nan)
    offset = np.where(valid, y - pitch.width / 2, np.nan)
    cross = goal_width_m * depth
    dot = depth**2 + offset**2 - (goal_width_m / 2)**2
    angle = np.arctan2(cross, dot)
    at_post = (depth == 0) & np.isclose(abs(offset), goal_width_m / 2, atol=1e-10, rtol=0)
    return np.hypot(depth, offset), np.where(at_post, np.nan, angle)


def prepare_shots(
    events: pd.DataFrame, *, pitch: Pitch = Pitch(), goal_width_m: float = 7.32,
) -> pd.DataFrame:
    """Extract regular non-penalty shots and build features from information at the shot."""
    required = {"source", "match_id", "event_id", "period", "event_type"}
    if missing := required.difference(events.columns):
        raise ValueError(f"Missing xG event columns: {sorted(missing)}")
    shots = events.loc[events["event_type"].astype("string").str.casefold().eq("shot")
                       & events["period"].isin([1, 2, 3, 4])].copy()
    for column in ("subtype", "shot_body_part", "outcome"):
        if column not in shots:
            shots[column] = pd.NA
        shots[column] = shots[column].astype("string").str.strip().str.casefold().replace("", pd.NA)
    shots = shots.loc[~shots["subtype"].eq("penalty").fillna(False)].copy()
    for column in ("team_id", "player_id"):
        if column not in shots:
            shots[column] = pd.NA
    if shots[["source", "match_id", "event_id"]].isna().any().any() or shots.duplicated(ID_COLUMNS[:3]).any():
        raise ValueError("xG requires unique shot IDs within each source and match.")

    if {"attack_x_m", "attack_y_m"}.issubset(shots.columns):
        x, y = shots["attack_x_m"], shots["attack_y_m"]
    elif ({"x_m", "y_m", "coordinate_frame"}.issubset(shots.columns)
          and shots["source"].eq("statsbomb").fillna(False).all()
          and shots["coordinate_frame"].eq("provider_relative").fillna(False).all()):
        x, y = shots["x_m"], shots["y_m"]
    elif shots.empty:
        x = y = pd.Series(dtype=float, index=shots.index)
    else:
        raise ValueError("Supply actor-oriented attack_x_m and attack_y_m for this shot feed.")

    distance, angle = shot_geometry(x, y, pitch=pitch, goal_width_m=goal_width_m)
    shots["shot_x_m"], shots["shot_y_m"] = x, y
    shots["distance_m"], shots["angle_rad"] = distance, angle
    shots["body_part"] = shots["shot_body_part"].fillna("unknown").astype(str)
    shots["shot_type"] = shots["subtype"].fillna("unknown").astype(str)
    known = shots["outcome"].isin(NON_GOAL_OUTCOMES | {"goal"})
    shots["goal"] = shots["outcome"].eq("goal").where(known).astype("Int8")
    return shots[ID_COLUMNS + ["shot_x_m", "shot_y_m", *NUMERIC, *CATEGORICAL, "goal"]].reset_index(drop=True)


def split_by_match(shots: pd.DataFrame, *, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Create disjoint train, validation and test sets with a nominal 60/20/20 split."""
    group = pd.MultiIndex.from_frame(shots[["source", "match_id"]]).factorize()[0]
    if len(np.unique(group)) < 5:
        raise ValueError("xG needs at least five distinct matches.")
    develop, test = next(GroupShuffleSplit(test_size=0.2, n_splits=1, random_state=seed)
                         .split(shots, groups=group))
    train, validation = next(GroupShuffleSplit(test_size=0.25, n_splits=1, random_state=seed)
                             .split(shots.iloc[develop], groups=group[develop]))
    result = {"train": shots.iloc[develop[train]], "validation": shots.iloc[develop[validation]],
              "test": shots.iloc[test]}
    if any(data["goal"].nunique() != 2 for data in result.values()):
        raise ValueError("Both outcomes are needed in each match split. Use more labelled matches or another seed.")
    return result


def _pipeline(classifier: object) -> Pipeline:
    """Fit scaling and categorical encoding alongside the classifier."""
    features = ColumnTransformer([
        ("geometry", StandardScaler(), NUMERIC),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("features", features), ("classifier", classifier)])


def _score(data: pd.DataFrame, pipeline: Pipeline) -> tuple[np.ndarray, dict[str, float]]:
    probabilities = pipeline.predict_proba(data)[:, 1]
    actual = data["goal"].to_numpy(dtype=int)
    return probabilities, dict(
        log_loss=log_loss(actual, probabilities),
        brier=brier_score_loss(actual, probabilities),
        roc_auc=roc_auc_score(actual, probabilities),
    )


def train_xg(
    events: pd.DataFrame, *, pitch: Pitch = Pitch(), goal_width_m: float = 7.32, seed: int = 42,
) -> tuple[XGModel, pd.DataFrame, dict[str, pd.DataFrame], dict[str, np.ndarray]]:
    """Select on validation log loss, then score the untouched match test set."""
    from xgboost import XGBClassifier

    shots = prepare_shots(events, pitch=pitch, goal_width_m=goal_width_m)
    eligible = shots.dropna(subset=NUMERIC + ["goal"])
    splits = split_by_match(eligible, seed=seed)
    candidates = {
        "logistic_regression": _pipeline(LogisticRegression(max_iter=1000)),
        "xgboost": _pipeline(XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", n_estimators=100,
            max_depth=3, learning_rate=0.04, min_child_weight=5,
            subsample=0.85, colsample_bytree=0.9, random_state=seed, n_jobs=2,
        )),
    }
    scores = []
    for name, pipeline in candidates.items():
        pipeline.fit(splits["train"], splits["train"]["goal"].to_numpy(dtype=int))
        _, metrics = _score(splits["validation"], pipeline)
        scores.append(dict(model=name, split="validation", **metrics))
    selected = min(scores, key=lambda row: row["log_loss"])["model"]
    predictions = {}
    for name, pipeline in candidates.items():
        predictions[name], metrics = _score(splits["test"], pipeline)
        scores.append(dict(model=name, split="test", **metrics))
    model = XGModel(selected, candidates[selected], pitch, goal_width_m)
    return model, pd.DataFrame(scores), splits, predictions


def predict_xg(events: pd.DataFrame, model: XGModel) -> pd.DataFrame:
    """Return per-shot xG, retaining eligible shot rows with missing geometry as null."""
    shots = prepare_shots(events, pitch=model.pitch, goal_width_m=model.goal_width_m)
    valid = shots[NUMERIC].notna().all(axis=1)
    shots["xg"] = np.nan
    if valid.any():
        shots.loc[valid, "xg"] = model.pipeline.predict_proba(shots.loc[valid])[:, 1]
    return shots


def aggregate_xg(scored: pd.DataFrame, *, by_player: bool = False) -> pd.DataFrame:
    """Sum match xG for each team or player and keep counts of scoreable shots."""
    keys = ["source", "match_id", "team_id"] + (["player_id"] if by_player else [])
    groups = scored.groupby(keys, observed=True, dropna=not by_player)
    return groups.agg(
        shots=("event_id", "size"), scored_shots=("xg", "count"),
        total_xg=("xg", lambda values: values.sum(min_count=1)),
        goals=("goal", lambda values: values.sum(min_count=1)),
    ).reset_index()
