"""Check team-shape calculations against directly verifiable examples."""

import math
from pathlib import Path
import sys
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

if __name__ == "__main__" and not __package__:
    # Make the project package available when running this file directly.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from football_analytics.defensive_shape.metrics import calculate_frame_shapes, summarize_shape_windows
from football_analytics.defensive_shape.plots import plot_frame_shapes


def tracking_frame(frame_id: int = 1, period: int = 1, time: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame({
        "source": "test", "match_id": "m1", "clock": "period_elapsed", "period": period,
        "frame_id": frame_id, "timestamp_s": time, "entity_type": "player",
        "coordinate_frame": "fixed_pitch", "team_id": "home",
        "player_id": ["a", "b", "c", "d", "keeper", "official"],
        "role": ["centre-back", "right back", "midfielder", "forward", "gk", "referee"],
        "x_m": [10, 10, 14, 14, 1, 3], "y_m": [10, 14, 10, 14, 34, 60],
    })


class TestDefensiveShape(unittest.TestCase):
    def test_square_metrics_and_labelled_defenders(self) -> None:
        frames = calculate_frame_shapes(
            tracking_frame(), min_outfield=4, expected_outfield=4,
            directions={("test", "m1", 1, "home"): 1},
        )
        row = frames.iloc[0]
        self.assertEqual(row["usable_outfield"], 4)
        self.assertEqual(row["coverage"], 1)
        self.assertEqual((row["centroid_x_m"], row["centroid_y_m"]), (12, 12))
        self.assertEqual((row["width_m"], row["depth_m"]), (4, 4))
        self.assertAlmostEqual(row["stretch_index_m"], math.sqrt(8))
        self.assertAlmostEqual(row["mean_pair_distance_m"], (16 + 8 * math.sqrt(2)) / 6)
        self.assertAlmostEqual(row["occupied_area_m2"], 16)
        self.assertEqual(row["defender_ids"], ("a", "b"))
        self.assertEqual(row["defensive_line_method"], "role_labels")
        self.assertEqual(row["defensive_line_height_m"], 10)

    def test_fallback_uses_own_goal_and_explicit_keeper(self) -> None:
        tracking = tracking_frame().query("player_id != 'official'").drop(columns="role")
        tracking["x_m"] = 105 - tracking["x_m"]
        options = dict(min_outfield=4, expected_outfield=4, fallback_defenders=3,
                       directions={("test", "m1", 1, "home"): -1})
        row = calculate_frame_shapes(
            tracking, **options, goalkeeper_ids={("test", "m1", "home"): "keeper"}
        ).iloc[0]
        self.assertEqual(row["defender_ids"], ("a", "b", "c"))
        self.assertEqual(row["defensive_line_method"], "deepest_outfield")
        self.assertEqual(row["defensive_line_x_m"], 95)
        self.assertEqual(row["defensive_line_height_m"], 10)
        self.assertTrue(pd.isna(calculate_frame_shapes(tracking, **options).iloc[0]["defensive_line_x_m"]))
        self.assertTrue(pd.isna(calculate_frame_shapes(tracking_frame(), min_outfield=4)
                               .iloc[0]["defensive_line_height_m"]))

    def test_visibility_quality_and_coverage_gate(self) -> None:
        tracking = tracking_frame().assign(
            visible=pd.array([False, True, None, True, True, True], dtype="boolean"),
            confidence=[0.9, 0.25, None, 0.9, 0.9, 0.9],
            calibration_confidence=[0.9, 0.9, None, 0.4, 0.9, 0.9],
        )
        row = calculate_frame_shapes(
            tracking, min_outfield=2, expected_outfield=4, min_confidence=0.5,
            min_calibration_confidence=0.5
        ).iloc[0]
        self.assertEqual(row["usable_outfield"], 1)
        self.assertEqual(row["coverage"], 0.25)
        self.assertEqual(row["player_positions"], (("c", 14, 10),))
        self.assertFalse(row["shape_available"])
        self.assertTrue(pd.isna(row["centroid_x_m"]))

    def test_collinear_points_and_bad_coordinate_frame(self) -> None:
        tracking = tracking_frame().assign(y_m=10)
        row = calculate_frame_shapes(tracking, min_outfield=4).iloc[0]
        self.assertEqual(row["occupied_area_m2"], 0)
        self.assertEqual(row["width_m"], 0)
        with self.assertRaisesRegex(ValueError, "fixed-pitch"):
            calculate_frame_shapes(tracking.assign(coordinate_frame="pixel"))
        with self.assertRaisesRegex(ValueError, "only once"):
            calculate_frame_shapes(pd.concat([tracking, tracking]))

    def test_windows_average_valid_frames_and_keep_periods_apart(self) -> None:
        missing = tracking_frame(2, time=5).assign(x_m=float("nan"))
        later = tracking_frame(3, time=10)
        second = tracking_frame(1, period=2)
        tracking = pd.concat([tracking_frame(), missing, later, second], ignore_index=True)
        frames = calculate_frame_shapes(tracking, min_outfield=4, expected_outfield=4)
        windows = summarize_shape_windows(frames, window_s=10)
        self.assertEqual(windows["period"].tolist(), [1, 1, 2])
        self.assertEqual(windows["window_start_s"].tolist(), [0, 10, 0])
        self.assertEqual(windows.iloc[0]["frames_present"], 2)
        self.assertEqual(windows.iloc[0]["shape_frame_fraction"], 0.5)
        self.assertEqual(windows.iloc[0]["width_m"], 4)

    def test_pitch_plot_renders_frame_geometry(self) -> None:
        frames = calculate_frame_shapes(
            tracking_frame(), min_outfield=4, directions={("test", "m1", 1, "home"): 1}
        )
        figure = plot_frame_shapes(frames)
        self.addCleanup(plt.close, figure)
        figure.canvas.draw()
        self.assertTrue(any("home line  10.0 m" == text.get_text()
                            for text in figure.axes[0].get_legend().get_texts()))
        other = frames.assign(frame_id=2)
        with self.assertRaisesRegex(ValueError, "one frame"):
            plot_frame_shapes(pd.concat([frames, other]))

    def test_decimal_window_boundary(self) -> None:
        frames = calculate_frame_shapes(tracking_frame(time=0.3), min_outfield=4)
        self.assertAlmostEqual(summarize_shape_windows(frames, window_s=0.1).iloc[0]["window_start_s"], 0.3)

    def test_empty_tracking_keeps_frame_and_window_columns(self) -> None:
        frames = calculate_frame_shapes(tracking_frame().iloc[:0])
        windows = summarize_shape_windows(frames)
        self.assertTrue(windows.empty)
        self.assertIn("stretch_index_m", windows)
        self.assertIn("shape_frame_fraction", windows)


if __name__ == "__main__":
    unittest.main()
