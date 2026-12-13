"""Validate the territorial baselines against directly calculable examples."""

from pathlib import Path
import sys
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __name__ == "__main__" and not __package__:
    # Make the project package available when running this file directly.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from football_analytics.territory.control import pitch_control
from football_analytics.territory.metrics import Zones, field_tilt, possession_by_zone, spatial_occupancy
from football_analytics.territory.plots import plot_control, plot_occupancy

META = dict(source="test", match_id="m1", clock="period_elapsed", coordinate_frame="fixed_pitch")
DIRECTIONS = {("test", "m1", 1, "home"): 1, ("test", "m1", 1, "away"): -1}


def control_frame() -> pd.DataFrame:
    return pd.DataFrame(dict(
        **META, period=1, frame_id=1, entity_type="player", team_id=["home", "away"],
        player_id=["h1", "a1"], x_m=[20, 80], y_m=[34, 34],
    ))


class TestTerritory(unittest.TestCase):
    def test_zone_boundaries(self) -> None:
        positions = pd.Series([0, 35, 70, 105, -1, float("nan")])
        self.assertEqual(Zones().classify(positions).fillna("unknown").tolist(),
                         ["defensive", "middle", "attacking", "attacking", "unknown", "unknown"])
        self.assertEqual(Zones(("low", "high"), (0.5,)).classify(pd.Series([52.5])).iloc[0], "high")
        with self.assertRaises(ValueError):
            Zones(("a", "b", "c"), (0.7, 0.3))

    def test_possession_duration_skips_gaps_and_respects_directions(self) -> None:
        ball = pd.DataFrame(dict(
            **META, entity_type="ball", period=[1, 1, 1, 1, 1, 2],
            timestamp_s=[0, 0.04, 0.08, 1, 1.04, 1.08],
            possession_team_id=["home", "away", "away", "home", "home", "home"],
            x_m=[80, 30, 20, np.nan, 10, 10], y_m=20,
        ))
        result = possession_by_zone(ball, DIRECTIONS).set_index(["team_id", "zone"])
        self.assertAlmostEqual(result.loc[("home", "attacking"), "zone_seconds"], 0.04)
        self.assertAlmostEqual(result.loc[("away", "attacking"), "zone_seconds"], 0.04)
        self.assertAlmostEqual(result.loc[("home", "attacking"), "labelled_seconds"], 0.08)
        self.assertEqual(result.loc[("home", "attacking"), "possession_pct"], 100)
        self.assertFalse(result.loc["home"]["zone_seconds"].gt(0).loc["defensive"])
        self.assertTrue(possession_by_zone(ball.assign(possession_team_id=None), DIRECTIONS).empty)

    def test_field_tilt_counts_starts_and_produces_undefined_when_empty(self) -> None:
        events = pd.DataFrame(dict(
            **META, team_id=["home", "home", "home", "away", "away"],
            event_type=["pass", "shot", "pressure", "carry", "pass"],
            attack_x_m=[70, 92, 80, 98, 60],
        ))
        result = field_tilt(events).set_index("team_id")
        self.assertEqual(result.loc["home", "attacking_third_events"], 2)
        self.assertAlmostEqual(result.loc["away", "field_tilt_pct"], 100 / 3)
        self.assertTrue(field_tilt(events.assign(attack_x_m=0))["field_tilt_pct"].isna().all())

    def test_occupancy_grid_and_player_totals(self) -> None:
        tracking = pd.concat([control_frame(), control_frame().assign(frame_id=2, x_m=[105, 80],
                                                                    y_m=[68, 34])])
        for by_player in (False, True):
            result = spatial_occupancy(tracking, bins=(3, 2), by_player=by_player)
            home = result.loc[result["team_id"].eq("home")]
            self.assertEqual(home[["x_bin", "y_bin"]].values.tolist(), [[0, 1], [2, 1]])
            self.assertEqual(home["occupancy_pct"].tolist(), [50, 50])
            self.assertEqual("player_id" in home, by_player)

    def test_voronoi_clipping_and_visible_denominator(self) -> None:
        regions, totals = pitch_control(control_frame(), visible_bounds=(30, 10, 90, 30))
        areas = totals.set_index("team_id")["area_m2"]
        self.assertAlmostEqual(areas["home"], 400)
        self.assertAlmostEqual(areas["away"], 800)
        self.assertAlmostEqual(totals["control_pct"].sum(), 100)
        self.assertTrue(all(30 <= x <= 90 and 10 <= y <= 30 for r in regions for x, y in r.vertices))

    def test_tied_sites_are_unassigned_and_visibility_is_required(self) -> None:
        frame = control_frame().assign(x_m=50)
        regions, totals = pitch_control(frame, visible_bounds=(0, 0, 105, 68))
        self.assertEqual(len(regions), 1)
        self.assertIsNone(regions[0].team_id)
        self.assertEqual(totals.loc[totals["team_id"].isna(), "control_pct"].iloc[0], 100)
        self.assertTrue(totals.loc[totals["team_id"].notna(), "control_pct"].eq(0).all())
        with self.assertRaisesRegex(ValueError, "both teams"):
            pitch_control(frame.assign(visible=[True, False]), visible_bounds=(0, 0, 105, 68))

    def test_maps_render(self) -> None:
        frame = control_frame()
        regions, totals = pitch_control(frame, visible_bounds=(0, 0, 105, 68))
        for figure in (plot_control(regions, totals), plot_occupancy(spatial_occupancy(frame))):
            self.addCleanup(plt.close, figure)
            figure.canvas.draw()
            self.assertTrue(figure.axes)


if __name__ == "__main__":
    unittest.main()
