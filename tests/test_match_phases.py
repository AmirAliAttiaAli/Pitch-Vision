"""Verify clock boundaries, ratios, coverage and upstream tactical adapters."""

from pathlib import Path
import sys
import unittest

import matplotlib
import numpy as np
import pandas as pd

if __name__ == "__main__" and not __package__:
    # Running this file directly puts tests/ on the import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from football_analytics.match_phases.adapters import event_metrics, pressure_metrics, tracking_metrics
from football_analytics.match_phases.aggregation import aggregate_match, detect_changes, metric_rows

matplotlib.use("Agg")

KEY = dict(source="footballiq", match_id="m1", clock="period_elapsed")


def row_data(**values) -> pd.DataFrame:
    return pd.DataFrame(dict(**KEY, **values))


class TestMatchPhases(unittest.TestCase):
    def test_pooled_ratios_and_half_boundaries(self) -> None:
        feed = row_data(period=[1, 1, 2], timestamp_s=[3, 300, 3], team_id="home")
        rows = metric_rows(feed, "ppda", pd.Series([15, 3, 6]), denominator=pd.Series([5, 1, 0]))
        result = aggregate_match(rows, {1: (0, 600), 2: (0, 600)})
        self.assertEqual(result.match.iloc[0]["value"], 4)
        self.assertEqual(result.periods["period"].tolist(), [1, 2])
        self.assertTrue(pd.isna(result.periods.loc[result.periods["period"].eq(2), "value"].iloc[0]))
        intervals = result.intervals.query("window_s == 300 and period == 1")
        self.assertEqual(intervals["numerator"].tolist(), [15, 3])
        self.assertEqual(result.match.iloc[0]["match_id"], "m1")

    def test_overlap_weighted_and_rolling_do_not_cross_periods(self) -> None:
        feed = row_data(period=[1, 1, 2], team_id="home", timestamp_s=[3., 6., 0.], end_s=[5., 10., 10.],
                        phase=["in_possession", "out_of_possession", "unknown"])
        rows = metric_rows(feed, "stretch_index_m", pd.Series([10, 20, 40]), denominator=1.0)
        result = aggregate_match(rows, {1: (0, 10), 2: (0, 10)}, interval_sizes=(4,), rolling_s=4, step_s=2)
        self.assertAlmostEqual(result.periods.iloc[0]["value"], 100 / 6)
        self.assertEqual(result.periods.iloc[0]["coverage_pct"], 60)
        roll = result.rolling.query("period == 1 and end_s == 8").iloc[0]
        self.assertAlmostEqual(roll["value"], 50 / 3)
        self.assertEqual(roll["covered_s"], 3)
        self.assertEqual(result.rolling.query("period == 2").iloc[0]["value"], 40)
        self.assertEqual(result.possession_phases.set_index("phase").loc["out_of_possession", "value"], 20)

    def test_tracking_skips_cuts_replays_gaps_and_detects_phases(self) -> None:
        source = row_data(
            period=1, frame_id=list(range(7)), timestamp_s=[0, .1, .2, .3, .4, .7, .8],
            coordinate_frame="fixed_pitch", scene_cut=[False, False, True, False, False, False, False],
            is_replay=[False, False, False, False, True, False, False],
        )
        tracking = pd.concat([
            source.assign(entity_type="ball", x_m=80, y_m=30,
                          possession_team_id=["home", "home", "away", "away", None, "away", "away"]),
            source.assign(entity_type="player", team_id="home", x_m=30, y_m=25),
            source.assign(entity_type="player", team_id="away", x_m=70, y_m=27),
        ], ignore_index=True)
        shapes = source.assign(team_id="home", stretch_index_m=[10, 100, 20, 100, 100, 30, 100], coverage=.8)
        rows = tracking_metrics(tracking, {("footballiq", "m1", 1, "home"): 1,
                                           ("footballiq", "m1", 1, "away"): -1}, shape_frames=shapes)
        result = aggregate_match(rows, {1: (0, 1)})
        home = result.match.query("team_id == 'home'").set_index("metric")
        self.assertAlmostEqual(home.loc["tracking_seconds", "value"], .3)
        self.assertAlmostEqual(home.loc["stretch_index_m", "value"], 20)
        self.assertAlmostEqual(home.loc["attacking_third_seconds", "value"], .1)
        in_pos = result.possession_phases.query(
            "team_id == 'home' and metric == 'stretch_index_m' and phase == 'in_possession'")
        self.assertEqual(in_pos.iloc[0]["value"], 10)

    def test_event_ledger_joins_scores_and_omits_replays(self) -> None:
        feed = row_data(period=[1, 1, 2, 2], timestamp_s=[1., 2., 1., 2.], event_id=["a", "b", "c", "d"],
                        team_id=["home", "away", "home", "away"], possession_team_id=["home", "away", "home", "away"],
                        event_type=["shot", "pass", "carry", "pass"], attack_x_m=[80, 80, 80, 80],
                        replay=[False, False, False, True])
        ledger = pd.DataFrame({"event_id": ["b", "a", "d"], "pressing_team_id": "home",
                               "count_as": ["opposition_passes", "defensive_actions", "opposition_passes"]})
        xg = feed.loc[[0], ["source", "match_id", "event_id"]].assign(xg=.3)
        xt = feed.loc[[1, 2, 3], ["source", "match_id", "event_id"]].assign(xt_added=[.04, -.02, .9])
        rows = event_metrics(feed, ppda_counted=ledger, scored_xg=xg, scored_xt=xt)
        result = aggregate_match(rows, {1: (0, 5), 2: (0, 5)})
        home = result.match.query("team_id == 'home'").set_index("metric")
        self.assertEqual(home.loc["ppda", "value"], 1)
        self.assertEqual(home.loc["xg", "value"], .3)
        self.assertEqual(home.loc["net_xt", "value"], -.02)
        self.assertAlmostEqual(home.loc["field_tilt_pct", "value"], 200 / 3)

    def test_pressure_counts_and_observed_recovery_denominator(self) -> None:
        episodes = row_data(period=1, pressing_team_id="home", start_s=[2, 4, 6], end_s=[3, 5, 7],
                            outcome=["recovery", "backward_pass", "unobserved"])
        result = aggregate_match(pressure_metrics(episodes), {1: (0, 10)})
        by_metric = result.match.set_index("metric")
        self.assertEqual(by_metric.loc["pressure_episodes", "value"], 3)
        self.assertEqual(by_metric.loc["pressure_recovery_pct", "value"], 50)

    def test_change_rule_requires_adjacent_full_covered_windows(self) -> None:
        feed = row_data(period=1, team_id="home", timestamp_s=[0, 10, 22, 40], end_s=[10, 20, 24, 50])
        rows = metric_rows(feed, "width_m", pd.Series([10, 18, 32, 40]), denominator=1.0)
        result = aggregate_match(rows, {1: (0, 50)}, interval_sizes=(10,))
        changes = detect_changes(result.intervals, thresholds={"width_m": 5}, min_observations=1)
        self.assertEqual(changes["change"].tolist(), [8])
        self.assertEqual(changes["start_s"].tolist(), [10])
        with self.assertRaisesRegex(ValueError, "cannot overlap"):
            aggregate_match(pd.concat([rows, rows.iloc[:1]]), {1: (0, 50)})

    def test_unknown_observation_is_not_a_zero(self) -> None:
        feed = row_data(period=[1], team_id="home", timestamp_s=[1.0])
        rows = metric_rows(feed, "xg", pd.Series([np.nan]))
        self.assertTrue(aggregate_match(rows, {1: (0, 500)}).match.empty)

    def test_plot_leaves_a_gap_when_every_metric_is_missing(self) -> None:
        import matplotlib.pyplot as plt
        from football_analytics.match_phases.plots import plot_trends

        feed = row_data(period=1, team_id="home", timestamp_s=[63, 185])
        rows = metric_rows(feed, "xg", 1.0)
        result = aggregate_match(rows, {1: (60, 240)}, rolling_s=60, step_s=60)
        figure = plot_trends(result.rolling, ("xg",), team_names={"home": "Home"})
        try:
            line = figure.axes[0].lines[0]
            np.testing.assert_array_equal(line.get_xdata(), [1, 2, 3])
            np.testing.assert_array_equal(line.get_ydata(), [1, np.nan, 1])
            self.assertEqual(line.get_label(), "Home")
            figure.canvas.draw()
        finally:
            plt.close(figure)


if __name__ == "__main__":
    unittest.main()
