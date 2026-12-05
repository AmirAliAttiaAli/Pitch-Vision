"""Integration & contract tests for FootballIQ Predictive ML (Member 6)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from predictive_models.predict import predict_player


def test_required_artifacts_exist():
    expected = [
        ROOT / "predictive_models" / "performance" / "xgb_goal_contrib.json",
        ROOT / "predictive_models" / "performance" / "xgb_minutes.json",
        ROOT / "predictive_models" / "injury_risk" / "xgb_injury_30d.json",
        ROOT / "datasets" / "predictive" / "processed" / "performance_features.parquet",
        ROOT / "datasets" / "predictive" / "processed" / "injury_risk_features.parquet",
        ROOT / "predictive_models" / "DATASET_CARD.md",
        ROOT / "predictive_models" / "README.md",
    ]
    for path in expected:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty: {path}"

    figs = list((ROOT / "experiments" / "docs" / "predictive_figures").glob("*.png"))
    assert len(figs) == 10, f"Expected 10 PNG figures, found {len(figs)}"
    print(f"[PASS] All required artifacts & {len(figs)} PNG figures exist.")


def validate_contract(res: dict):
    # Must serialize to JSON without numpy type errors (critical for FastAPI)
    encoded = json.dumps(res)
    assert len(encoded) > 50

    for key in ["player_id", "player_name", "position", "as_of_date", "performance_forecast", "injury_risk_30d", "limitations"]:
        assert key in res, f"Missing key: {key}"

    pf = res["performance_forecast"]
    assert isinstance(pf["predicted_goal_contributions"], float) and pf["predicted_goal_contributions"] >= 0
    assert isinstance(pf["predicted_minutes"], float) and 0 <= pf["predicted_minutes"] <= 120

    ir = res["injury_risk_30d"]
    assert isinstance(ir["probability"], float) and 0.0 <= ir["probability"] <= 1.0
    assert ir["risk_level"] in {"Low", "Medium", "High"}
    assert len(ir["top_shap_factors"]) == 3
    for f in ir["top_shap_factors"]:
        assert {"feature", "value", "shap_impact"} <= set(f.keys())


def test_predictions_and_edge_cases():
    for name in ["Mohamed Salah", "Erling Haaland", "Kylian Mbappé"]:
        res = predict_player(name)
        validate_contract(res)
        print(
            f"[PASS] {res['player_name']}: gc={res['performance_forecast']['predicted_goal_contributions']}, "
            f"mins={res['performance_forecast']['predicted_minutes']}, "
            f"risk={res['injury_risk_30d']['probability']} ({res['injury_risk_30d']['risk_level']})"
        )

    # Unknown player should raise ValueError cleanly (for API 404 handling)
    try:
        predict_player("NonExistentPlayerXYZ_99999")
        raise AssertionError("Expected ValueError for unknown player")
    except ValueError:
        print("[PASS] Unknown player cleanly raises ValueError.")


if __name__ == "__main__":
    test_required_artifacts_exist()
    test_predictions_and_edge_cases()
    print("\nALL INTEGRATION TESTS PASSED!")
