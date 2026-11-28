"""
Comprehensive Unit & Integration Tests for Member 4 (Pitch-Vision).

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from football_analytics.adapters import frame_state_to_tracking_record
from football_analytics.evaluation.event_evaluator import (
    evaluate_offside_events,
    evaluate_pass_events,
    format_evaluation_markdown,
)
from football_analytics.offside.offside_estimator import OffsideConfig, OffsideEstimator
from football_analytics.passing.pass_detector import PassDetector, PassDetectorConfig
from football_analytics.passing.passing_network import PassingNetworkBuilder
from football_analytics.passing.temporal_model import (
    TemporalPassFeatureExtractor,
    TemporalPassScorer,
)
from football_analytics.schemas import (
    BallTrackState,
    FrameTrackingRecord,
    PlayerTrackState,
    PossessionSnapshot,
    load_tracking_jsonl,
    save_tracking_jsonl,
)
from run_event_detection_pipeline import run_member4_analytics


def _make_metric_frame(
    frame_id: int,
    fps: float,
    players_xy: Dict[int, Tuple[int, float, float]],  # track_id -> (team_id, pitch_x, pitch_y)
    ball_xy: Optional[Tuple[float, float]],
    poss_player: Optional[int] = None,
    cal_conf: float = 0.90,
    scene_cut: bool = False,
) -> FrameTrackingRecord:
    players: Dict[int, PlayerTrackState] = {}
    for tid, (team_id, x, y) in players_xy.items():
        px_x, px_y = x * 12.0, y * 10.0
        players[tid] = PlayerTrackState(
            track_id=tid,
            team_id=team_id,
            role="referee" if team_id == -1 else "player",
            bbox=(px_x - 15, px_y - 60, px_x + 15, px_y),
            confidence=0.92,
            foot_px=(px_x, px_y),
            pitch_x=x,
            pitch_y=y,
            calibration_confidence=cal_conf,
        )

    ball = None
    if ball_xy is not None:
        bx, by = ball_xy
        ball = BallTrackState(
            bbox=(bx * 12 - 5, by * 10 - 5, bx * 12 + 5, by * 10 + 5),
            confidence=0.88,
            center_px=(bx * 12.0, by * 10.0),
            pitch_x=bx,
            pitch_y=by,
            calibration_confidence=cal_conf,
        )

    poss = None
    if poss_player is not None and poss_player in players_xy:
        team_id = players_xy[poss_player][0]
        poss = PossessionSnapshot(
            player_id=poss_player,
            team_id=team_id,
            team_name=f"Team {'A' if team_id == 0 else 'B'}",
            distance_px=12.0,
            confidence=0.91,
        )

    return FrameTrackingRecord(
        match_id="synthetic_match_01",
        frame_id=frame_id,
        timestamp=frame_id / fps,
        fps=fps,
        players=players,
        ball=ball,
        possession=poss,
        calibration_confidence=cal_conf,
        scene_cut=scene_cut,
        frame_width=1280,
        frame_height=720,
    )


def _build_synthetic_match_sequence(fps: float = 25.0) -> List[FrameTrackingRecord]:
    """
    Build a realistic 160-frame calibrated match sequence containing:
    1. Pass 1 (frames 10 -> 25): Team A #10 -> #8 (short pass, 12m, completed)
    2. Pass 2 (frames 35 -> 60): Team A #8 -> #9 (long progressive pass, 34m, completed; #9 is clearly OFFSIDE at release)
    3. Pass 3 (frames 70 -> 88): Team A #9 -> Team B #4 (interception by defender)
    4. Pass 4 (frames 98 -> 115): Team B #4 -> #6 (medium pass, 18m, completed; #6 is clearly ONSIDE)
    5. Pass 5 (frames 125 -> 142): Team A #10 -> #11 (ambiguous offside margin ~0.15m within uncertainty)
    """
    records: List[FrameTrackingRecord] = []

    base_players = {
        # Team A (attacking +x)
        10: (0, 42.0, 34.0),
        8: (0, 54.0, 32.0),
        9: (0, 88.0, 36.0),
        11: (0, 84.15, 22.0),
        # Team B (defending +x goal, attacking -x)
        1: (1, 100.0, 34.0),  # GK (deepest defender)
        4: (1, 84.0, 35.0),   # second-last defender at x=84.0
        6: (1, 66.0, 28.0),
        # Referee (excluded from offside & possession)
        99: (-1, 60.0, 40.0),
    }

    for f in range(195):
        players = dict(base_players)
        ball_xy = (42.0, 34.0)
        poss = None

        if f <= 10:
            ball_xy = (42.0, 34.0)
            poss = 10
        elif 10 < f < 25:
            t = (f - 10) / 15.0
            ball_xy = (42.0 + 12.0 * t, 34.0 - 2.0 * t)
            poss = None
        elif 25 <= f <= 35:
            ball_xy = (54.0, 32.0)
            poss = 8
        elif 35 < f < 60:
            t = (f - 35) / 25.0
            ball_xy = (54.0 + 34.0 * t, 32.0 + 4.0 * t)
            poss = None
        elif 60 <= f <= 70:
            ball_xy = (88.0, 36.0)
            poss = 9
        elif 70 < f < 88:
            t = (f - 70) / 18.0
            ball_xy = (88.0 - 4.0 * t, 36.0 - 1.0 * t)
            poss = None
        elif 88 <= f <= 98:
            ball_xy = (84.0, 35.0)
            poss = 4
        elif 98 < f < 115:
            t = (f - 98) / 17.0
            ball_xy = (84.0 - 18.0 * t, 35.0 - 7.0 * t)
            poss = None
        elif 115 <= f <= 120:
            ball_xy = (66.0, 28.0)
            poss = 6
        elif 121 <= f <= 125:
            # Reset cleanly to #10 via scene cut at frame 121
            ball_xy = (42.0, 34.0)
            poss = 10
        elif 125 < f < 170:
            t = (f - 125) / 45.0
            ball_xy = (42.0 + 42.15 * t, 34.0 - 12.0 * t)
            poss = None
        else:
            ball_xy = (84.15, 22.0)
            poss = 11

        records.append(
            _make_metric_frame(
                frame_id=f,
                fps=fps,
                players_xy=players,
                ball_xy=ball_xy,
                poss_player=poss,
                cal_conf=0.90,
                scene_cut=(f == 121),
            )
        )

    return records


class TestMember4Pipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.records = _build_synthetic_match_sequence(fps=25.0)

    def test_pass_detection_and_classification(self) -> None:
        scorer = TemporalPassScorer()
        detector = PassDetector(PassDetectorConfig(), temporal_scorer=scorer)
        events = detector.detect_passes(self.records)

        # Expect 5 passes (scene cut at frame 121 suppresses fake 6 -> 10 transition)
        self.assertEqual(len(events), 5)

        # Pass 1: 10 -> 8, short, completed
        self.assertEqual(events[0].actor_track_id, 10)
        self.assertEqual(events[0].receiver_track_id, 8)
        self.assertEqual(events[0].outcome, "completed")
        self.assertEqual(events[0].pass_length_class, "short")
        self.assertIsNotNone(events[0].temporal_model_score)

        # Pass 2: 8 -> 9, long, progressive, completed
        self.assertEqual(events[1].actor_track_id, 8)
        self.assertEqual(events[1].receiver_track_id, 9)
        self.assertEqual(events[1].pass_length_class, "long")
        self.assertTrue(events[1].is_progressive)

        # Pass 3: 9 -> 4, interception
        self.assertEqual(events[2].outcome, "interception")

        # Pass 4: 4 -> 6, Team B medium progressive pass
        self.assertEqual(events[3].team_id, 1)
        self.assertEqual(events[3].pass_length_class, "medium")
        self.assertTrue(events[3].is_progressive)

    def test_temporal_feature_extractor_shape(self) -> None:
        extractor = TemporalPassFeatureExtractor()
        feats = extractor.extract_window(self.records, 10, 25, sender_id=10, receiver_id=8)
        self.assertEqual(feats.shape, (32, 10))
        self.assertFalse(np.isnan(feats).any())

    def test_passing_network_and_centrality(self) -> None:
        detector = PassDetector()
        events = detector.detect_passes(self.records)
        builder = PassingNetworkBuilder()
        nets = builder.build_all_teams(events, records=self.records)

        team_a = nets[0]
        self.assertEqual(team_a.summary["total_completed_passes"], 3)
        self.assertIn(10, team_a.nodes)
        self.assertIn(8, team_a.nodes)
        self.assertGreater(team_a.nodes[8].betweenness_centrality, 0.0)
        self.assertGreater(team_a.summary["network_density"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            png = builder.plot_network(team_a, Path(tmp) / "net_a.png")
            self.assertTrue(png.exists() and png.stat().st_size > 5000)

    def test_offside_geometry_decisions_and_uncertainty(self) -> None:
        detector = PassDetector()
        events = detector.detect_passes(self.records)
        estimator = OffsideEstimator(OffsideConfig())
        offside_events = estimator.evaluate_passes(self.records, events)

        by_target = {e.target_track_id: e for e in offside_events}
        # #9 at x=88.0 vs second-last defender #4 at x=84.0 -> +4.0m -> clearly OFFSIDE
        self.assertIn(9, by_target)
        self.assertEqual(by_target[9].decision, "offside")
        self.assertAlmostEqual(by_target[9].margin_m or 0.0, 4.0, places=1)
        self.assertEqual(by_target[9].second_last_defender_id, 4)

        # #11 at x=84.15 vs second-last defender #4 at x=84.0 -> +0.15m < uncertainty -> AMBIGUOUS
        self.assertIn(11, by_target)
        self.assertEqual(by_target[11].decision, "ambiguous_uncertain")
        self.assertIn("within_uncertainty_bound", by_target[11].uncertainty_flags)

        # #8 at x=54.0 vs second-last defender #4 at x=84.0 -> -30m -> clearly ONSIDE
        self.assertIn(8, by_target)
        self.assertEqual(by_target[8].decision, "onside")

    def test_event_evaluator_prf_metrics(self) -> None:
        detector = PassDetector()
        pred_passes = detector.detect_passes(self.records)
        gt_passes = [e.to_dict() for e in pred_passes]
        pass_eval = evaluate_pass_events(pred_passes, gt_passes, time_tolerance_sec=0.5)
        self.assertEqual(pass_eval["overall"]["f1"], 1.0)

        estimator = OffsideEstimator()
        pred_off = estimator.evaluate_passes(self.records, pred_passes)
        gt_off = [e.to_dict() for e in pred_off]
        off_eval = evaluate_offside_events(pred_off, gt_off)
        self.assertEqual(off_eval.decisive_metrics.f1, 1.0)
        self.assertGreaterEqual(off_eval.ambiguous_predicted, 1)

        md = format_evaluation_markdown(pass_eval, off_eval)
        self.assertIn("Pass Spotting", md)
        self.assertIn("Experimental Offside Estimation", md)

    def test_member1_adapter_and_end_to_end_runner(self) -> None:
        @dataclass
        class MockBBox:
            x1: float
            y1: float
            x2: float
            y2: float

            @property
            def center(self) -> Tuple[float, float]:
                return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

            @property
            def bottom_center(self) -> Tuple[float, float]:
                return ((self.x1 + self.x2) / 2, self.y2)

        @dataclass
        class MockObj:
            id: int
            bbox: MockBBox
            conf: float = 0.9

        @dataclass
        class MockFrameState:
            players: Dict[int, MockObj]
            ball: Optional[MockObj]

        @dataclass
        class MockPossessionInfo:
            player_id: int
            distance: float
            team_id: int
            team_name: str
            confidence: float

        fs = MockFrameState(
            players={7: MockObj(7, MockBBox(100, 100, 140, 200))},
            ball=MockObj(0, MockBBox(118, 195, 128, 205)),
        )
        poss = MockPossessionInfo(player_id=7, distance=8.0, team_id=0, team_name="Team A", confidence=0.95)
        rec = frame_state_to_tracking_record(
            frame=None,
            frame_state=fs,
            clusterer=None,
            possession_info=poss,
            match_id="adapter_test",
            frame_id=5,
            fps=25.0,
        )
        self.assertEqual(rec.possession.player_id, 7)
        self.assertEqual(rec.players[7].team_id, 0)

        # Full end-to-end JSONL roundtrip & runner verification
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            jsonl_path = tmp_path / "tracking.jsonl"
            save_tracking_jsonl(self.records, jsonl_path)
            loaded = load_tracking_jsonl(jsonl_path)
            self.assertEqual(len(loaded), len(self.records))

            out_dir = tmp_path / "out"
            summary = run_member4_analytics(loaded, out_dir)
            self.assertEqual(summary["passes_detected"], 5)
            self.assertTrue((out_dir / "pass_events.json").exists())
            self.assertTrue((out_dir / "offside_events.json").exists())
            self.assertTrue((out_dir / "passing_networks.json").exists())
            self.assertTrue((out_dir / "passing_network_team_0.png").exists())


if __name__ == "__main__":
    unittest.main()
