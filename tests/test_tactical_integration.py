"""Validate the tactical engine with manually specified coordinates and event counts."""

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

if __name__ == "__main__" and not __package__:
    # Running this file directly puts tests/ on the import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from football_analytics.integration import AnalysisInput, analyze_match
from football_analytics.integration.evaluation import _match_ids
from football_analytics.integration.member4 import read_member4_clip
from football_analytics.integration.run import export_result
from football_analytics.integration.schema import read_input, read_table, write_table
from football_analytics.pressing.pressure_reporting import evaluate_pressure

KEY = dict(source="test", match_id="001", period=1, clock="period_elapsed")
DIRECTIONS = {("test", "001", 1, "home"): 1, ("test", "001", 1, "away"): -1}


def calibrated_input() -> AnalysisInput:
    """Eight frames with known positions, possession, PPDA inputs and a close-down."""
    positions = []
    for frame, defender_x in enumerate([56, 55, 54.7, 54.4, 54.1, 53.8, 54, 54.1]):
        owner, carrier = ("away", "c1") if frame < 6 else ("home", "d1")
        timing = dict(KEY, frame_id=frame, timestamp_s=frame / 10, coordinate_frame="fixed_pitch",
                      full_pitch_visible=True, scene_cut=False, is_replay=False)
        positions.append(dict(timing, entity_type="ball", x_m=50., y_m=4., possession_team_id=owner,
                              possession_player_id=carrier))
        players = [("home", "d1", defender_x, 4), ("away", "c1", 50, 4)]
        for team, x in (("home", 60), ("away", 80)):
            players.extend((team, f"{team}{i}", x, y) for i, y in enumerate([12, 20, 28, 36, 52, 64]))
        positions.extend(dict(timing, entity_type="player", team_id=team, player_id=player, x_m=x, y_m=y)
                         for team, player, x, y in players)
    event_specs = [("pass", "away", 70, 0.1), ("pass", "away", 75, 0.2), ("tackle", "home", 50, 0.6)]
    events = pd.DataFrame([
        dict(KEY, event_id=f"event-{idx}", event_type=kind, team_id=team, possession_team_id="away",
             player_id=team, coordinate_frame="fixed_pitch", subtype=None,
             outcome="completed" if kind == "pass" else None, timestamp_s=time, x_m=x, y_m=20)
        for idx, (kind, team, x, time) in enumerate(event_specs)
    ])
    return AnalysisInput("test", "001", "clip", {1: (0, 0.8)}, tracking=pd.DataFrame(positions), events=events,
                         directions=DIRECTIONS, capabilities=frozenset({"complete_ppda_feed"}))


class TestTacticalIntegration(unittest.TestCase):
    def test_calibrated_path_matches_manual_shape_ppda_and_annotated_pressure(self):
        result = analyze_match(calibrated_input())
        home = result.phases.match.query("team_id == 'home'").set_index("metric")
        self.assertAlmostEqual(home.loc["width_m", "value"], 60)
        self.assertAlmostEqual(home.loc["tracking_seconds", "value"], .7)
        self.assertEqual(home.loc["ppda", "value"], 2)
        self.assertEqual(home.loc["pressure_episodes", "value"], 1)
        truth = pd.DataFrame([dict(KEY, pressing_team_id="home", defender_id="d1", start_s=0.1, end_s=0.5)])
        self.assertEqual(evaluate_pressure(result.tables["pressure_episodes"], truth)["f1"], 1)
        self.assertEqual(result.report["match"]["scope"], "clip")
        control = result.tables["pitch_control_frames"]
        for value in control.groupby("frame_id")["control_pct"].sum():
            self.assertAlmostEqual(value, 100)

    def test_missing_players_limited_visibility_and_bad_positions(self):
        data = calibrated_input()
        modified = data.tracking.copy()
        modified["full_pitch_visible"] = False
        modified.loc[modified["player_id"].eq("home5"), "x_m"] = 250
        result = analyze_match(replace(data, tracking=modified))
        self.assertNotIn("pitch_control_frames", result.tables)
        home = result.tables["defensive_shape_frames"].query("team_id == 'home'")
        self.assertTrue(home["usable_outfield"].eq(6).all())
        self.assertTrue(home["width_m"].isna().all())
        shifted = data.tracking.copy()
        shifted.loc[shifted["player_id"].eq("home5"), "y_m"] -= 4
        result = analyze_match(replace(data, tracking=shifted))
        home = result.phases.match.query("team_id == 'home' and metric == 'width_m'").iloc[0]
        self.assertAlmostEqual(home.value, 56)

    def test_cut_and_replay_break_pressure_and_tracking_intervals(self):
        data = calibrated_input()
        for flag in ("scene_cut", "is_replay"):
            with self.subTest(flag=flag):
                tracking = data.tracking.copy()
                tracking.loc[tracking["frame_id"].eq(3), flag] = True
                result = analyze_match(replace(data, tracking=tracking))
                self.assertTrue(result.tables["pressure_episodes"].empty)
                coverage = result.phases.match.query("team_id == 'home' and metric == 'tracking_seconds'")
                self.assertAlmostEqual(coverage.iloc[0].value, .6 if flag == "scene_cut" else .5)

    def test_json_manifest_and_output_round_trip(self):
        self._check_round_trip("json")

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "optional PyArrow dependency")
    def test_parquet_manifest_and_output_round_trip(self):
        self._check_round_trip("parquet")

    def _check_round_trip(self, table_format):
        data = calibrated_input()
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            tracking, events = f"tracking.{table_format}", f"events.{table_format}"
            write_table(data.tracking, directory / tracking)
            write_table(data.events, directory / events)
            manifest = directory / "input.json"
            manifest.write_text(json.dumps({
                "schema_version": 1, "source": data.source, "match_id": data.match_id, "scope": data.scope,
                "period_bounds": {"1": [0, .8]}, "tracking": tracking, "events": events,
                "capabilities": ["complete_ppda_feed"],
                "directions": [{"period": 1, "team_id": team, "direction": direction}
                               for (_, _, _, team), direction in DIRECTIONS.items()],
            }), encoding="utf-8")
            result = analyze_match(read_input(manifest))
            export_result(result, directory / "out", table_format=table_format)
            restored = read_table(directory / "out" / f"match.{table_format}")
            self.assertEqual(restored.query("team_id == 'home' and metric == 'ppda'").iloc[0].value, 2)
            self.assertEqual(restored["match_id"].unique().tolist(), ["001"])
            report = json.loads((directory / "out/tactical_report.json").read_text(encoding="utf-8"))
            claim = next(claim for team in report["teams"] if team["team_id"] == "home"
                         for claim in team["claims"] if claim.get("metric") == "ppda")
            self.assertEqual(claim["evidence"][0]["denominator"], 1)

    def test_uncalibrated_member4_handoff_uses_candidates_only(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            frame = {"match_id": "001", "frame_id": 0, "timestamp": 0., "fps": 30,
                     "players": {"17": {"track_id": 17, "team_id": 0, "role": "referee"}},
                     "ball": {"center_px": [55, 12]}}
            event = {"event_id": "pass", "event_type": "pass", "match_id": "001", "start_frame": 0, "end_frame": 1,
                     "start_time": 0., "end_time": 1 / 30, "actor_track_id": 17, "receiver_track_id": 18,
                     "team_id": 0, "outcome": "completed", "coordinate_mode": "pixel_fallback",
                     "start_pos": [15, 20], "end_pos": [25, 35]}
            (directory / "tracking_records.jsonl").write_text(json.dumps(frame), encoding="utf-8")
            (directory / "pass_events.json").write_text(json.dumps([event]), encoding="utf-8")
            data, audit = read_member4_clip(directory, period=1, duration_s=1.)
            result = analyze_match(data)
        self.assertEqual(audit["frames_with_metric_players"], 0)
        self.assertEqual(audit["detection_rows_by_role"], {"referee": 1})
        self.assertIsNone(data.tracking)
        self.assertTrue(pd.isna(result.tables["events"].iloc[0].x_m))
        self.assertEqual(result.diagnostics["available_metrics"], ["event_feed_observations", "pass_candidates"])

    def test_rejects_clock_mismatch_and_overlapping_model_splits(self):
        data = calibrated_input()
        with self.assertRaisesRegex(ValueError, "period_elapsed"):
            analyze_match(replace(data, tracking=data.tracking.assign(clock="video_elapsed")))
        with self.assertRaisesRegex(ValueError, "disjoint match splits"):
            _match_ids(["train"], ["train"])

    def test_empty_event_feed_still_produces_clip_diagnostics(self):
        data = calibrated_input()
        result = analyze_match(replace(data, tracking=None, events=data.events.iloc[:0], capabilities=frozenset()))
        self.assertIsNone(result.report)
        self.assertEqual(result.diagnostics["available_metrics"], [])
        self.assertIn("No usable events were supplied in the selected scope.", result.diagnostics["notes"])


if __name__ == "__main__":
    unittest.main()
