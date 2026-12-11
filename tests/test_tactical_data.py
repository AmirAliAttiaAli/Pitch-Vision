"""Regression tests for the Member 5 data handoff."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

if __name__ == "__main__" and not __package__:
    # Running this file directly puts tests/ on the import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from football_analytics.tactical_data.loaders import (
    load_metrica_events,
    load_metrica_tracking,
    load_statsbomb_events,
)
from football_analytics.tactical_data.preprocessing import (
    Pitch,
    align_events_to_tracking,
    filter_rows,
    with_attacking_coordinates,
)


class TestTacticalData(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def write(self, name: str, contents: str) -> Path:
        path = self.directory / name
        path.write_text(contents, encoding="utf-8")
        return path

    def metrica_tracking(self) -> pd.DataFrame:
        home = self.write("home.csv", (
            ",,,Home,,,\n,,,1,,,\nPeriod,Frame,Time [s],Player1,,Ball,\n"
            "1,1,0.04,0.2,0.25,0.5,0.5\n"
            "1,1,0.04,0.2,0.25,0.5,0.5\n"
            "1,3,0.12,NaN,0.25,0.7,0.6\n"
            "2,4,0.16,1.2,0.25,NaN,NaN\n"
        ))
        away = self.write("away.csv", (
            ",,,Away,,,\n,,,2,,,\nPeriod,Frame,Time [s],Player2,,Ball,\n"
            "1,1,0.04,0.8,0.75,0.5,0.5\n"
            "1,3,0.12,0.7,0.65,0.7,0.6\n"
            "2,4,0.16,0.6,0.55,NaN,NaN\n"
        ))
        return load_metrica_tracking(home, away, match_id="sample")

    def metrica_events(self) -> pd.DataFrame:
        path = self.write("metrica.csv", (
            "Team,Type,Subtype,Period,Start Frame,Start Time [s],End Frame,End Time [s],"
            "From,To,Start X,Start Y,End X,End Y\n"
            "Home,PASS,,1,1,0.04,3,0.12,Player1,Player2,0.5,0.5,0.6,0.8\n"
            "Home,PASS,,1,1,0.04,3,0.12,Player1,Player2,0.5,0.5,0.6,0.8\n"
            "Away,PASS,,1,2,0.08,3,0.12,Player2,,0.5,0.5,1.05,0.8\n"
            "Away,SET PIECE,,2,1,0.04,0,0,Player2,,NaN,NaN,NaN,NaN\n"
        ))
        return load_metrica_events(path, match_id="sample")

    def test_tracking_conversion_visibility_and_deduplication(self) -> None:
        tracking = self.metrica_tracking()
        self.assertEqual(len(tracking), 9)
        self.assertEqual(tracking["entity_type"].eq("ball").sum(), 3)
        home = filter_rows(tracking, team_id="home", player_id="Player1")
        self.assertEqual(home["position_status"].tolist(), ["valid", "missing", "invalid"])
        self.assertEqual(home.iloc[0]["x_m"], 21.0)
        self.assertEqual(home.iloc[0]["y_m"], 17.0)
        self.assertTrue(home.iloc[1:]["x_m"].isna().all())
        self.assertTrue(home["visible"].isna().all())

    def test_metrica_event_cleaning(self) -> None:
        events = self.metrica_events()
        self.assertEqual(len(events), 3)
        self.assertEqual(events.iloc[0]["x_m"], 52.5)
        self.assertEqual(events.iloc[0]["receiver_id"], "Player2")
        self.assertEqual(events.iloc[1]["end_source_x"], 1.05)
        self.assertEqual(events.iloc[1]["end_position_status"], "invalid")
        self.assertTrue(pd.isna(events.iloc[1]["end_x_m"]))
        self.assertTrue(pd.isna(events.iloc[2]["end_timestamp_s"]))

    def test_alignment_respects_frame_clock_tolerance_and_match(self) -> None:
        events, tracking = self.metrica_events(), self.metrica_tracking()
        result = align_events_to_tracking(events, tracking, tolerance_s=0.04)
        self.assertEqual(result.iloc[:2]["tracking_frame_id"].tolist(), [1, 1])
        self.assertAlmostEqual(result.iloc[1]["alignment_error_s"], -0.04)
        self.assertTrue(pd.isna(result.iloc[2]["tracking_frame_id"]))
        self.assertTrue(align_events_to_tracking(events, tracking, tolerance_s=0)
                        .iloc[1:]["tracking_frame_id"].isna().all())
        for column in ("match_id", "source", "clock"):
            other = events.assign(**{column: "different"})
            self.assertTrue(align_events_to_tracking(other, tracking)["tracking_frame_id"].isna().all())
        exact = events.iloc[[1]].assign(frame_id=3)
        self.assertEqual(align_events_to_tracking(exact, tracking).iloc[0]["tracking_frame_id"], 3)

    def test_direction_uses_one_reference_and_keeps_original_positions(self) -> None:
        tracking = self.metrica_tracking()
        directions = {("metrica", "sample", 1, "home"): -1}
        result = with_attacking_coordinates(tracking, directions, reference_team_id="home")
        home = filter_rows(result, player_id="Player1", period=1)
        self.assertEqual(home.iloc[0]["x_m"], 21)
        self.assertEqual(home.iloc[0]["attack_x_m"], 84)
        self.assertEqual(home.iloc[0]["attack_y_m"], 51)
        self.assertEqual(filter_rows(result, player_id="Player2").iloc[0]["attack_x_m"], 21)
        self.assertTrue(filter_rows(result, period=2)["attack_x_m"].isna().all())
        with self.assertRaises(ValueError):
            with_attacking_coordinates(tracking, directions)

    def test_statsbomb_fields_period_clock_and_filtering(self) -> None:
        first = {
            "id": "shot-1", "index": 1, "period": 2, "timestamp": "00:00:01.250",
            "duration": 0.5, "type": {"name": "Shot"}, "team": {"id": 12},
            "player": {"id": 42}, "location": [60, 40], "under_pressure": True,
            "confidence": 0.75, "visible": False,
            "shot": {"end_location": [120, 41, 1.2], "outcome": {"name": "Goal"},
                     "body_part": {"name": "Head"}},
        }
        second = {"id": "pass-2", "period": 2, "timestamp": "00:00:02.000",
                  "type": {"name": "Pass"}, "team": {"id": 12},
                  "pass": {"recipient": {"id": 43}}}
        path = self.write("123.json", json.dumps([first, second, first]))
        events = load_statsbomb_events(path, pitch=Pitch(100, 60))
        self.assertEqual(len(events), 2)
        filtered = filter_rows(events, team_id="12", player_id="42", period=2, start_s=1.25, end_s=2)
        row = filtered.iloc[0]
        self.assertEqual((row["match_id"], row["clock"]), ("123", "period_elapsed"))
        self.assertEqual((row["x_m"], row["y_m"], row["end_x_m"]), (50, 30, 100))
        self.assertEqual((row["outcome"], row["shot_body_part"]), ("Goal", "Head"))
        self.assertEqual(row["end_timestamp_s"], 1.75)
        self.assertFalse(row["visible"])
        self.assertEqual(row["confidence"], 0.75)
        self.assertEqual((events.iloc[1]["receiver_id"], events.iloc[1]["outcome"]), ("43", "Complete"))
        self.assertEqual(events.iloc[1]["position_status"], "missing")

    def test_conflicting_duplicate_ids_are_detected(self) -> None:
        event = {"id": "e", "period": 1, "timestamp": "00:00:01.000", "type": {"name": "Pass"}}
        path = self.write("bad.json", json.dumps([event, {**event, "location": [30, 40]}]))
        with self.assertRaisesRegex(ValueError, "same event ID"):
            load_statsbomb_events(path)


if __name__ == "__main__":
    unittest.main()
