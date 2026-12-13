"""Check PPDA classification, spatial filters, and aggregation by direct counts."""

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

from football_analytics.pressing.plots import plot_ppda
from football_analytics.pressing.ppda import calculate_ppda


def example_events() -> pd.DataFrame:
    rows = [
        # team, period, seconds, event kind, subtype, outcome, actor-oriented x
        ("away", 1, 1, "pass", None, "Complete", 63),
        ("away", 1, 2, "pass", None, "Complete", 63.01),
        ("away", 1, 3, "pass", None, "Incomplete", 20),
        ("away", 1, 4, "pass", None, "Completed", 20),
        ("home", 1, 5, "duel", "Tackle", "Lost In Play", 42),
        ("home", 1, 6, "duel", "Aerial Lost", None, 80),
        ("home", 1, 7, "pressure", None, None, 95),
        ("home", 1, 8, "foul committed", None, None, 41.99),
        ("home", 1, 10, "pass", "Interception", "Complete", 50),
        ("away", 1, 11, "pass", None, "Complete", 10),
        ("home", 2, 1, "dribbled past", None, None, 60),
        ("away", 2, 2, "interception", None, "Won", 65),
        ("away", 2, 3, "pass", None, "Complete", 15),
        ("home", 2, 4, "pass", None, "Complete", None),
        ("away", 5, 1, "pass", None, "Complete", 20),
    ]
    return pd.DataFrame(rows, columns=[
        "team_id", "period", "timestamp_s", "event_type", "subtype", "outcome", "x_m"
    ]).assign(source="statsbomb", match_id="m1", clock="period_elapsed",
              coordinate_frame="provider_relative", event_id=[str(i) for i in range(len(rows))])


class TestPPDA(unittest.TestCase):
    def test_match_and_period_totals_from_manual_counts(self) -> None:
        result = calculate_ppda(example_events(), window_s=10)
        match = result.match.set_index("team_id")
        self.assertEqual(match.loc["home", ["opposition_passes", "defensive_actions"]].tolist(), [4, 3])
        self.assertAlmostEqual(match.loc["home", "ppda"], 4 / 3)
        self.assertEqual(match.loc["away", ["opposition_passes", "defensive_actions", "ppda"]].tolist(),
                         [1, 1, 1])
        periods = result.periods.set_index(["period", "team_id"])
        self.assertEqual(periods.loc[(1, "home"), "ppda"], 1.5)
        self.assertEqual(periods.loc[(2, "home"), "ppda"], 1)
        self.assertTrue(pd.isna(periods.loc[(1, "away"), "ppda"]))
        interception_pass = result.counted_events.query("event_id == '8'")
        self.assertEqual(set(interception_pass["count_as"]), {"opposition_passes", "defensive_actions"})

    def test_window_boundaries_and_empty_windows(self) -> None:
        events = example_events()
        events.loc[9, "timestamp_s"] = 31
        result = calculate_ppda(events, window_s=10).windows.set_index(["period", "window_index", "team_id"])
        self.assertEqual(result.loc[(1, 1, "home"), "defensive_actions"], 1)
        self.assertEqual(result.loc[(1, 2, "home"), "opposition_passes"], 0)
        self.assertTrue(pd.isna(result.loc[(1, 2, "home"), "ppda"]))
        self.assertEqual(result.loc[(1, 3, "home"), "opposition_passes"], 1)
        self.assertEqual(result.loc[(2, 0, "home"), "opposition_passes"], 1)

    def test_custom_zone_and_normalized_input(self) -> None:
        events = example_events().rename(columns={"x_m": "attack_x_m"}).assign(source="footballiq")
        match = calculate_ppda(events, zone_start=0.5).match.set_index("team_id")
        self.assertEqual(match.loc["home", "opposition_passes"], 3)
        self.assertEqual(match.loc["home", "defensive_actions"], 1)
        with self.assertRaisesRegex(ValueError, "period-relative"):
            calculate_ppda(events.assign(clock="match_elapsed"))
        with self.assertRaisesRegex(ValueError, "unique event IDs"):
            calculate_ppda(pd.concat([events, events.iloc[:1]]))

    def test_zero_passes_and_no_defensive_actions(self) -> None:
        events = example_events().assign(event_type="pressure")
        self.assertTrue(calculate_ppda(events).match["ppda"].isna().all())
        events.loc[0, ["event_type", "x_m"]] = ["tackle", 60]
        self.assertEqual(calculate_ppda(events).match.set_index("team_id").loc["away", "ppda"], 0)

    def test_match_and_period_plot_renders(self) -> None:
        figure = plot_ppda(calculate_ppda(example_events(), window_s=10))
        self.addCleanup(plt.close, figure)
        figure.canvas.draw()
        self.assertEqual(len(figure.axes), 3)


if __name__ == "__main__":
    unittest.main()
