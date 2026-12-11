"""Hand-labelled regression cases for rule-based pressing detection."""

from pathlib import Path
import sys
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

if __name__ == "__main__" and not __package__:
    # Running this file directly puts tests/ on the import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from football_analytics.pressing.pressure import PressureConfig, detect_pressure
from football_analytics.pressing.pressure_reporting import (
    evaluate_pressure, plot_pressure_zones, pressure_zones, summarize_pressure,
)

KEY = dict(source="test", match_id="m1", clock="period_elapsed", period=1)
DIRECTIONS = {("test", "m1", 1, "away"): -1}


def tracking_example(*, recovery: bool = True) -> pd.DataFrame:
    """One independently labelled close-down from 0.1 to 0.5 s."""
    rows = []
    for frame, x in enumerate([56, 55, 54.7, 54.4, 54.1, 53.8, 54, 54.1]):
        owner = ("home", "d1") if recovery and frame >= 6 else ("away", "c1")
        shared = dict(**KEY, frame_id=frame, timestamp_s=frame / 10, coordinate_frame="fixed_pitch")
        rows.extend([
            dict(**shared, entity_type="player", team_id="away", player_id="c1", x_m=50, y_m=4),
            dict(**shared, entity_type="player", team_id="home", player_id="d1", x_m=x, y_m=4),
            dict(**shared, entity_type="player", team_id="home", player_id="d2", x_m=65, y_m=4),
            dict(**shared, entity_type="ball", x_m=50, y_m=4,
                 possession_team_id=owner[0], possession_player_id=owner[1]),
        ])
    return pd.DataFrame(rows)


def pass_example() -> pd.DataFrame:
    return pd.DataFrame([
        dict(**KEY, event_id="trigger", event_type="pass", outcome="Complete", team_id="away",
             receiver_id="c1", timestamp_s=0.0, end_timestamp_s=0.1, coordinate_frame="fixed_pitch",
             x_m=44, y_m=15, end_x_m=50, end_y_m=4),
        dict(**KEY, event_id="reply", event_type="pass", outcome="completed", team_id="away",
             receiver_id="c2", timestamp_s=0.52, end_timestamp_s=0.58, coordinate_frame="fixed_pitch",
             x_m=50, y_m=4, end_x_m=55, end_y_m=6),
    ])


class TestPressure(unittest.TestCase):
    def test_closing_relative_speed_trigger_and_recovery(self) -> None:
        events = detect_pressure(tracking_example(), pass_example().iloc[:1], directions=DIRECTIONS)
        self.assertEqual(len(events), 1)
        row = events.iloc[0]
        self.assertEqual((row["defender_id"], row["carrier_id"], row["x_m"], row["y_m"]), ("d1", "c1", 50, 4))
        self.assertEqual((row["start_s"], row["end_s"], row["outcome_time_s"]), (0.1, 0.5, 0.6))
        self.assertAlmostEqual(row["min_distance_m"], 3.8)
        self.assertAlmostEqual(row["peak_closing_speed_mps"], 3)
        self.assertAlmostEqual(row["mean_defender_speed_mps"], 3)
        self.assertEqual(row["mean_carrier_speed_mps"], 0)
        self.assertTrue(row["backward_pass_trigger"])
        self.assertTrue(row["touchline_pass_trigger"])
        self.assertEqual(row["trigger_event_id"], "trigger")
        self.assertEqual(row["outcome"], "recovery")
        self.assertEqual(summarize_pressure(events).iloc[0]["recovery_pct_observed"], 100)

    def test_backwards_outcome_and_censored_tracking(self) -> None:
        tracking = tracking_example(recovery=False)
        event = detect_pressure(tracking, pass_example(), directions=DIRECTIONS).iloc[0]
        self.assertEqual(event["outcome"], "backward_pass")
        self.assertEqual(event["outcome_time_s"], 0.58)
        tracking.loc[tracking["frame_id"].eq(6), "scene_cut"] = True
        event = detect_pressure(tracking, pass_example(), directions=DIRECTIONS).iloc[0]
        self.assertEqual(event["outcome"], "unobserved")

    def test_contact_needs_closing_duration_and_valid_tracking(self) -> None:
        tracking = tracking_example()
        self.assertTrue(detect_pressure(tracking, config=PressureConfig(min_duration_s=0.5)).empty)
        for disrupted in (
            tracking.assign(scene_cut=tracking["frame_id"].eq(3)),
            tracking.loc[tracking["frame_id"].ne(3)],
            tracking.loc[~(tracking["frame_id"].eq(3) & tracking["entity_type"].eq("ball"))],
        ):
            self.assertTrue(detect_pressure(disrupted).empty)
        with self.assertRaisesRegex(ValueError, "coordinates in metres"):
            detect_pressure(tracking.assign(coordinate_frame="pixel_fallback"))

    def test_equal_velocity_does_not_close_the_gap(self) -> None:
        tracking = tracking_example()
        is_carrier = tracking["entity_type"].eq("ball") | tracking["player_id"].eq("c1")
        is_defender = tracking["player_id"].eq("d1")
        tracking.loc[is_carrier, "x_m"] = 45 + tracking.loc[is_carrier, "frame_id"] * 0.2
        tracking.loc[is_defender, "x_m"] = 49 + tracking.loc[is_defender, "frame_id"] * 0.2
        self.assertTrue(detect_pressure(tracking).empty)
        tracking.loc[is_defender, "x_m"] = 49
        self.assertTrue(detect_pressure(tracking).empty)

    def test_heatmap_and_one_to_one_annotation_evaluation(self) -> None:
        estimated = detect_pressure(tracking_example(), directions=DIRECTIONS)
        truth = pd.DataFrame([dict(**KEY, pressing_team_id="home", defender_id="d1", start_s=0.1, end_s=0.5)])
        self.assertEqual(evaluate_pressure(estimated, truth)["f1"], 1)
        duplicate = evaluate_pressure(pd.concat([estimated, estimated], ignore_index=True), truth)
        self.assertEqual((duplicate["true_positives"], duplicate["false_positives"]), (1, 1))
        self.assertEqual(evaluate_pressure(estimated, truth.assign(defender_id="d2"))["true_positives"], 0)
        zones = pressure_zones(estimated)
        self.assertEqual(zones.iloc[0]["pressure_events"], 1)
        figure = plot_pressure_zones(zones)
        self.addCleanup(plt.close, figure)
        figure.canvas.draw()


if __name__ == "__main__":
    unittest.main()
