"""Simple inference script for Member 6 (Performance Forecasting + Injury Risk).

Usage:
    python predictive_models/predict.py "Mohamed Salah"
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "datasets" / "predictive" / "processed"
PERF_MODEL_PATH = ROOT / "predictive_models" / "performance" / "xgb_goal_contrib.json"
MINS_MODEL_PATH = ROOT / "predictive_models" / "performance" / "xgb_minutes.json"
INJ_MODEL_PATH = ROOT / "predictive_models" / "injury_risk" / "xgb_injury_30d.json"

# Training-set class ratio used to rescale balanced XGBoost odds back to real-world probability
TRAIN_POS_WEIGHT = (1.0 - 0.0951) / 0.0951


def _align_features(row_df: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    pos = str(row_df["position"].iloc[0]) if "position" in row_df else "Unknown"
    X = row_df.copy()
    for col in feature_names:
        if col.startswith("pos_"):
            X[col] = 1.0 if col == f"pos_{pos}" else 0.0
        elif col not in X.columns:
            X[col] = 0.0
    return X[feature_names].astype(float)


def _rescale_prob(raw_prob: float) -> float:
    p = float(np.clip(raw_prob, 1e-6, 1 - 1e-6))
    return (p / TRAIN_POS_WEIGHT) / ((p / TRAIN_POS_WEIGHT) + (1.0 - p))


def predict_player(player_name: str) -> dict:
    perf_df = pd.read_parquet(PROC_DIR / "performance_features.parquet")
    inj_df = pd.read_parquet(PROC_DIR / "injury_risk_features.parquet")

    query = player_name.strip().lower()
    p_rows = perf_df[perf_df["clean_name"].str.contains(query, na=False)].sort_values("date")
    if p_rows.empty:
        raise ValueError(f"Player '{player_name}' not found in processed dataset.")

    latest_perf = p_rows.iloc[[-1]]
    pid = int(latest_perf["player_id"].iloc[0])
    full_name = str(latest_perf["player_name"].iloc[0])

    # 1. Performance forecasting (goal contributions & minutes)
    goal_model = xgb.XGBRegressor()
    goal_model.load_model(PERF_MODEL_PATH)
    X_perf = _align_features(latest_perf, goal_model.get_booster().feature_names)
    pred_gc = float(np.clip(goal_model.predict(X_perf)[0], 0.0, None))

    mins_model = xgb.XGBRegressor()
    mins_model.load_model(MINS_MODEL_PATH)
    pred_mins = float(np.clip(mins_model.predict(X_perf)[0], 0.0, 120.0))

    # 2. Injury-risk prediction + SHAP explanation
    i_rows = inj_df[inj_df["player_id"] == pid].sort_values("date")
    if i_rows.empty:
        latest_inj = latest_perf.copy()
        latest_inj["prior_injuries_count"] = 0
        latest_inj["prior_days_missed_total"] = 0.0
        latest_inj["days_since_last_injury"] = 365.0
    else:
        latest_inj = i_rows.iloc[[-1]]

    inj_model = xgb.XGBClassifier()
    inj_model.load_model(INJ_MODEL_PATH)
    inj_feats = inj_model.get_booster().feature_names
    X_inj = _align_features(latest_inj, inj_feats)

    raw_p = float(inj_model.predict_proba(X_inj)[0, 1])
    risk_prob = _rescale_prob(raw_p)
    risk_level = "High" if risk_prob >= 0.16 else ("Medium" if risk_prob >= 0.11 else "Low")

    explainer = shap.TreeExplainer(inj_model)
    sv = explainer.shap_values(X_inj)[0]
    top_idx = np.argsort(np.abs(sv))[::-1][:3]
    top_factors = [
        {"feature": inj_feats[i], "value": round(float(X_inj.iloc[0, i]), 2), "shap_impact": round(float(sv[i]), 4)}
        for i in top_idx
    ]

    return {
        "player_id": pid,
        "player_name": full_name,
        "position": str(latest_perf["position"].iloc[0]),
        "as_of_date": str(pd.to_datetime(latest_perf["date"].iloc[0]).date()),
        "performance_forecast": {
            "predicted_goal_contributions": round(pred_gc, 3),
            "predicted_minutes": round(pred_mins, 1),
        },
        "injury_risk_30d": {
            "probability": round(risk_prob, 4),
            "risk_level": risk_level,
            "top_shap_factors": top_factors,
        },
        "limitations": (
            "Experimental workload-based estimate using public match and injury logs; "
            "not a clinical diagnosis or medical advice."
        ),
    }


if __name__ == "__main__":
    name = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Mohamed Salah"
    print(json.dumps(predict_player(name), indent=2, ensure_ascii=False))
