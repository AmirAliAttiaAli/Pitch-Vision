"""Check shot geometry, filtering, match leakage and the serialized xG model."""

from importlib.util import find_spec
import math
from pathlib import Path
import sys
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd

if __name__ == "__main__" and not __package__:
    # Running this file directly puts tests/ on the import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from football_analytics.expected_goals.model import (
    aggregate_xg, predict_xg, prepare_shots, shot_geometry, split_by_match, train_xg,
)


def labelled_shots() -> pd.DataFrame:
    return pd.DataFrame([
        dict(source="statsbomb", match_id=str(match), event_id=str(event), team_id="A", player_id="9",
             event_type="shot", period=1, outcome=("Goal", "Saved", "Blocked")[event],
             x_m=[96, 84, 75][event] + match / 10, y_m=[34, 25, 45][event],
             coordinate_frame="provider_relative", subtype="Open Play", shot_body_part="Right Foot",
             shot_statsbomb_xg=0.33)
        for match in range(12) for event in range(3)
    ])


class TestExpectedGoals(unittest.TestCase):
    def test_goal_geometry(self) -> None:
        distance, angle = shot_geometry(pd.Series([94, 105, 106]), pd.Series([34, 34, 34]))
        self.assertEqual(distance[0], 11)
        self.assertAlmostEqual(angle[0], 2 * math.atan(3.66 / 11))
        self.assertAlmostEqual(angle[1], math.pi)
        self.assertTrue(np.isnan(distance[2]))
        self.assertTrue(np.isnan(angle[2]))

    def test_non_penalty_shots_and_missing_data(self) -> None:
        events = labelled_shots().iloc[:5].copy()
        events["event_id"] = list("abcde")
        events.loc[0, "subtype"] = "Penalty"
        events.loc[1, "period"] = 5
        events.loc[2, ["shot_body_part", "outcome", "x_m"]] = [None, None, np.nan]
        events.loc[4, "outcome"] = "Unrecognised"
        shots = prepare_shots(events)
        self.assertEqual(shots["event_id"].tolist(), ["c", "d", "e"])
        self.assertEqual(shots.iloc[0]["body_part"], "unknown")
        self.assertTrue(pd.isna(shots.iloc[0]["goal"]))
        self.assertTrue(pd.isna(shots.iloc[0]["distance_m"]))
        self.assertEqual(shots.iloc[1]["goal"], 1)
        self.assertTrue(pd.isna(shots.iloc[2]["goal"]))
        self.assertNotIn("shot_statsbomb_xg", shots)

    def test_match_split_reproducible_and_disjoint(self) -> None:
        shots = prepare_shots(labelled_shots())
        splits = split_by_match(shots)
        same = split_by_match(shots)
        selected = {name: set(table["match_id"]) for name, table in splits.items()}
        for name, match_ids in selected.items():
            self.assertEqual(match_ids, set(same[name]["match_id"]))
            self.assertFalse(any(match_ids & other_ids for other, other_ids in selected.items() if other != name))
        self.assertEqual(sum(len(value) for value in splits.values()), len(shots))

    def test_aggregate_counts_unscored_shots(self) -> None:
        shots = prepare_shots(labelled_shots().iloc[:3]).assign(xg=[0.30, 0.15, np.nan])
        for by_player in (False, True):
            totals = aggregate_xg(shots, by_player=by_player).iloc[0]
            self.assertEqual((totals["shots"], totals["scored_shots"], totals["goals"]), (3, 2, 1))
            self.assertAlmostEqual(totals["total_xg"], 0.45)

    @unittest.skipUnless(find_spec("xgboost"), "XGBoost is required to test model comparison")
    def test_compare_serialize_and_score_new_events(self) -> None:
        model, scores, _, predictions = train_xg(labelled_shots())
        validation = scores[scores["split"].eq("validation")]
        self.assertEqual(model.name, validation.sort_values("log_loss").iloc[0]["model"])
        self.assertTrue(all(np.all((probs >= 0) & (probs <= 1)) for probs in predictions.values()))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.joblib"
            joblib.dump(model, path)
            loaded = joblib.load(path)
        shots = labelled_shots().iloc[:2].assign(source="footballiq", attack_x_m=[92, np.nan], attack_y_m=30,
                                                shot_body_part="previously unseen")
        scored = predict_xg(shots, loaded)
        self.assertTrue(0 <= scored.iloc[0]["xg"] <= 1)
        self.assertTrue(pd.isna(scored.iloc[1]["xg"]))
        pd.testing.assert_frame_equal(scored, predict_xg(shots, model))


if __name__ == "__main__":
    unittest.main()
