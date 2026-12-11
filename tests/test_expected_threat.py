"""Check xT transitions, the fixed point, scoring and evaluation boundaries."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

if __name__ == "__main__" and not __package__:
    # Running this file directly puts tests/ on the import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from football_analytics.expected_threat.evaluation import evaluate_xt, possession_targets, split_matches
from football_analytics.expected_threat.model import Grid, aggregate_xt, fit_xt, load_xt, prepare_actions, save_xt, score_xt


def example_actions() -> pd.DataFrame:
    rows = [
        ("pass", "Complete", 25, 80, 10),
        ("shot", "Goal", 80, 105, 10),
        ("pass", "Incomplete", 25, 80, 11),
        ("miscontrol", None, 25, None, 11),
        ("shot", "Saved", 80, 100, 12),
        ("carry", None, 80, 25, 13),
    ]
    events = pd.DataFrame(rows, columns=["event_type", "outcome", "x_m", "end_x_m", "possession_id"])
    return events.assign(
        source="statsbomb", match_id="m", period=1, team_id="A", player_id="1",
        possession_team_id="A", y_m=34, end_y_m=34, coordinate_frame="provider_relative",
        event_id=[str(i) for i in range(len(events))], timestamp_s=np.arange(len(events), dtype=float),
    )


class TestExpectedThreat(unittest.TestCase):
    def test_grid_boundaries_missing_and_custom_size(self) -> None:
        grid = Grid(2, 2)
        cells = grid.locate(pd.Series([0, 52.5, 105, 105.01, np.nan]), pd.Series([0, 34, 68, 40, 0]))
        self.assertEqual(cells.tolist(), [0, 3, 3, -1, -1])
        with self.assertRaises(ValueError):
            Grid(0, 2)

    def test_entire_fixed_point_including_turnovers(self) -> None:
        model = fit_xt(example_actions(), Grid(2, 1))
        np.testing.assert_allclose(model.shot_probability, [0, 2 / 3])
        np.testing.assert_allclose(model.goal_probability, [0, 0.5])
        np.testing.assert_allclose(model.move_probability, [2 / 3, 1 / 3])
        np.testing.assert_allclose(model.transition, [[0, .5], [1, 0]])
        np.testing.assert_allclose(model.values, [0.125, 0.375], atol=1e-9)
        with self.assertRaisesRegex(RuntimeError, "converge"):
            fit_xt(example_actions(), Grid(2, 1), max_iterations=1)

    def test_score_aggregation_and_saved_grid(self) -> None:
        events = example_actions()
        model = fit_xt(events, Grid(2, 1))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.npz"
            save_xt(model, path)
            loaded = load_xt(path)
        np.testing.assert_allclose(loaded.transition, model.transition)
        scored = score_xt(events, loaded)
        self.assertAlmostEqual(scored.iloc[0]["xt_added"], .25)
        self.assertAlmostEqual(scored.iloc[-1]["xt_added"], -.25)
        self.assertTrue(pd.isna(scored.iloc[2]["xt_added"]))
        aggregate = aggregate_xt(scored, by_player=True, by_period=True).iloc[0]
        self.assertEqual(aggregate["scored_moves"], 2)
        self.assertAlmostEqual(aggregate["net_xt"], 0)
        self.assertAlmostEqual(aggregate["positive_xt"], .25)

    def test_orientation_and_invalid_terminal_moves(self) -> None:
        events = example_actions().assign(source="footballiq")
        with self.assertRaisesRegex(ValueError, "actor-oriented"):
            prepare_actions(events, Grid(2, 1))
        normalized = events.rename(columns={
            "x_m": "attack_x_m", "y_m": "attack_y_m",
            "end_x_m": "end_attack_x_m", "end_y_m": "end_attack_y_m",
        })
        normalized.loc[0, "end_attack_x_m"] = 107
        normalized.loc[1, "subtype"] = "Penalty"
        actions = prepare_actions(normalized, Grid(2, 1))
        self.assertFalse(actions.iloc[0]["successful_move"])
        self.assertEqual(actions.iloc[1]["event_type"], "penalty")
        self.assertFalse(actions.iloc[-1]["successful_move"])

    def test_possession_evaluation_never_crosses_terminal_or_teams(self) -> None:
        events = example_actions()
        extra = events.iloc[[1]].assign(event_id="late", possession_id=11, timestamp_s=3.5)
        wrong_team = events.iloc[[1]].assign(event_id="opponent", team_id="B", timestamp_s=0.5)
        scored = score_xt(pd.concat([events, extra, wrong_team], ignore_index=True), fit_xt(events, Grid(2, 1)))
        labels = possession_targets(scored).set_index("event_id")
        self.assertEqual(labels.loc["0", "goal_before_terminal"], 1)
        self.assertEqual(labels.loc["2", "goal_before_terminal"], 0)
        self.assertEqual(labels.loc["3", "goal_before_terminal"], 0)
        self.assertNotIn("opponent", labels.index)
        metrics = evaluate_xt(labels, baseline_rate=0.3)
        self.assertEqual(metrics["actions"], 7)
        self.assertEqual(metrics["positive_labels"], 3)

    def test_holdout_is_by_match(self) -> None:
        events = pd.concat([example_actions().assign(match_id=str(i)) for i in range(10)])
        first, second = split_matches(events)
        self.assertEqual(len(second["match_id"].unique()), 2)
        self.assertFalse(set(first["match_id"]) & set(second["match_id"]))


if __name__ == "__main__":
    unittest.main()
