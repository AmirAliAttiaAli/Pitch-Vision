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
try:
    import numpy as np
except ModuleNotFoundError:
    np = None

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None

from football_analytics.schemas import (
    BallTrackState,
    FrameTrackingRecord,
    PlayerTrackState,
    PossessionSnapshot,
    load_tracking_jsonl,
    save_tracking_jsonl,
)
if np is not None:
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


@unittest.skipIf(np is None, "NumPy and video/plot dependencies are required for the full suite")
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




@unittest.skipIf(np is None, "NumPy and video/plot dependencies are required for the full suite")
class TestMember4V2Additions(unittest.TestCase):
    def test_exact_member1_frame_state_with_referee_and_goalkeeper(self) -> None:
        @dataclass
        class MockBBox:
            x1: int
            y1: int
            x2: int
            y2: int

            @property
            def center(self) -> Tuple[int, int]:
                return (int((self.x1 + self.x2) / 2), int((self.y1 + self.y2) / 2))

            @property
            def bottom_center(self) -> Tuple[int, int]:
                return (int((self.x1 + self.x2) / 2), self.y2)

        @dataclass
        class MockDet:
            id: int
            class_id: int
            class_name: str
            confidence: float
            bbox: MockBBox

        @dataclass
        class MockFrameState:
            frame_index: int
            players: Dict[int, MockDet]
            referees: Dict[int, MockDet]
            ball: Optional[MockDet]

        fs = MockFrameState(
            frame_index=12,
            players={
                1: MockDet(1, 3, "goalkeeper", 0.91, MockBBox(50, 100, 90, 200)),
                10: MockDet(10, 1, "player", 0.94, MockBBox(300, 120, 340, 220)),
            },
            referees={
                99: MockDet(99, 2, "referee", 0.88, MockBBox(500, 150, 540, 250)),
            },
            ball=MockDet(0, 0, "ball", 0.85, MockBBox(318, 215, 326, 223)),
        )
        rec = frame_state_to_tracking_record(
            frame=None,
            frame_state=fs,
            clusterer=None,
            possession_info=None,
            match_id="m1_exact",
            fps=25.0,
        )
        self.assertEqual(rec.frame_id, 12)
        self.assertIn(99, rec.players)
        self.assertEqual(rec.players[99].role, "referee")
        self.assertEqual(rec.players[99].team_id, -1)
        self.assertEqual(rec.players[1].role, "goalkeeper")

    def test_temporal_training_dataset_builder(self) -> None:
        from football_analytics.passing.train_temporal_model import build_training_dataset

        records = _build_synthetic_match_sequence(fps=25.0)
        events = PassDetector().detect_passes(records)
        gt = [e.to_dict() for e in events]
        X, y = build_training_dataset(records, gt, negatives_per_positive=1)
        self.assertGreaterEqual(len(X), len(gt))
        self.assertEqual(X.shape[1:], (32, 10))
        self.assertIn(1, y)

    def test_metrica_loader(self) -> None:
        from football_analytics.evaluation.metrica_loader import (
            load_metrica_pass_ground_truth,
            load_metrica_tracking,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            home_csv = tdir / "home.csv"
            away_csv = tdir / "away.csv"
            ev_csv = tdir / "events.csv"

            home_csv.write_text(
                ",,,Home,,Home,,\n"
                ",,,10,,8,,\n"
                "Period,Frame,Time [s],Player10,,Player8,,Ball,\n"
                "1,0,0.00,0.40,0.50,0.55,0.50,0.40,0.50\n"
                "1,1,0.04,0.40,0.50,0.55,0.50,0.45,0.50\n"
                "1,2,0.08,0.40,0.50,0.55,0.50,0.55,0.50\n",
                encoding="utf-8",
            )
            away_csv.write_text(
                ",,,Away,,\n"
                ",,,4,,\n"
                "Period,Frame,Time [s],Player4,,Ball,\n"
                "1,0,0.00,0.75,0.50,0.40,0.50\n"
                "1,1,0.04,0.75,0.50,0.45,0.50\n"
                "1,2,0.08,0.75,0.50,0.55,0.50\n",
                encoding="utf-8",
            )
            ev_csv.write_text(
                "Team,Type,Subtype,Period,Start Frame,Start Time [s],End Frame,End Time [s],From,To\n"
                "Home,PASS,,1,0,0.00,2,0.08,Player10,Player8\n",
                encoding="utf-8",
            )

            recs = load_metrica_tracking(home_csv, away_csv)
            gt = load_metrica_pass_ground_truth(ev_csv)
            self.assertEqual(len(recs), 3)
            self.assertEqual(len(gt), 1)
            self.assertEqual(gt[0]["actor_track_id"], 10)
            self.assertEqual(gt[0]["receiver_track_id"], 8)

    @unittest.skipIf(cv2 is None, "OpenCV required for video overlay test")
    def test_video_overlay(self) -> None:
        from football_analytics.video_overlay import render_annotated_event_video

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Mini synthetic video overlay test
            vid_in = tdir / "mini.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(str(vid_in), fourcc, 25.0, (640, 360))
            for _ in range(15):
                vw.write(np.zeros((360, 640, 3), dtype=np.uint8))
            vw.release()

            seq = _build_synthetic_match_sequence(fps=25.0)[:15]
            out_vid = render_annotated_event_video(
                video_path=vid_in,
                records=seq,
                pass_events=[],
                offside_events=[],
                output_video_path=tdir / "mini_out.mp4",
                process_step=1,
            )
            self.assertTrue(out_vid.exists() and out_vid.stat().st_size > 1000)


class TestMember4Contracts(unittest.TestCase):
    """Contract and evaluation regressions runnable without vision/ML libraries."""

    def test_jsonl_roundtrip(self):
        record = FrameTrackingRecord(
            match_id="contract", frame_id=3, timestamp=0.12,
            players={7: PlayerTrackState(track_id=7, team_id=0, foot_px=(5, 6))},
            ball=BallTrackState(center_px=(5, 6)), scene_cut=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            save_tracking_jsonl([record], path)
            self.assertEqual(load_tracking_jsonl(path)[0].to_dict(), record.to_dict())

    def test_nonfinite_coordinates_are_not_metric(self):
        player = PlayerTrackState(track_id=1, team_id=0, pitch_x=float("nan"), pitch_y=2, foot_px=(8, 9))
        ball = BallTrackState(pitch_x=float("inf"), pitch_y=2, center_px=(8, 9))
        self.assertFalse(player.has_metric_coords)
        self.assertFalse(ball.has_metric_coords)
        self.assertEqual(player.position(), (8, 9))
        self.assertEqual(ball.position(), (8, 9))

    def test_evaluation_maximizes_one_to_one_matches(self):
        from football_analytics.evaluation.event_evaluator import evaluate_pass_events
        # Greedy closest-time matching loses the second valid match here.
        predicted = [{"start_time": t, "team_id": 0} for t in (0.1, -0.2)]
        truth = [{"start_time": t, "team_id": 0} for t in (0.0, 0.9)]
        result = evaluate_pass_events(predicted, truth, time_tolerance_sec=1.0)
        self.assertEqual(result["overall"]["tp"], 2)
        self.assertEqual(result["overall"]["fp"], 0)

    def test_evaluation_never_matches_different_matches(self):
        from football_analytics.evaluation.event_evaluator import evaluate_pass_events
        result = evaluate_pass_events(
            [{"match_id": "a", "team_id": 0, "start_time": 1}],
            [{"match_id": "b", "team_id": 0, "start_time": 1}],
        )
        self.assertEqual(result["overall"]["tp"], 0)

    def test_offside_evaluation_matches_receiver_identity(self):
        from football_analytics.evaluation.event_evaluator import evaluate_offside_events
        result = evaluate_offside_events(
            [{"timestamp": 1, "target_track_id": 9, "decision": "offside"}],
            [{"timestamp": 1, "target_track_id": 8, "decision": "offside"}],
        )
        self.assertEqual((result.decisive_metrics.tp, result.decisive_metrics.fp, result.decisive_metrics.fn), (0, 1, 1))

    def test_offside_only_report(self):
        from football_analytics.evaluation.event_evaluator import evaluate_offside_events, format_evaluation_markdown, save_evaluation_json
        result = evaluate_offside_events([], [])
        report = format_evaluation_markdown(None, result)
        self.assertIn("Experimental Offside Estimation", report)
        self.assertNotIn("Pass Spotting", report)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evaluation.json"
            save_evaluation_json(None, result, path)
            import json
            self.assertIsNone(json.loads(path.read_text())["pass_evaluation"])

    def test_metrica_rejects_nonfinite_values(self):
        from football_analytics.evaluation.metrica_loader import _safe_float
        for value in ("nan", "inf", "-inf", "", "bad"):
            self.assertIsNone(_safe_float(value))
        self.assertEqual(_safe_float("0.25"), 0.25)

    def test_offside_evaluation_normalizes_decision_case(self):
        from football_analytics.evaluation.event_evaluator import evaluate_offside_events
        result = evaluate_offside_events(
            [{"timestamp": 1.0, "target_track_id": 9, "decision": "offside"}],
            [{"timestamp": 1.0, "target_track_id": 9, "decision": "OFFSIDE"}],
        )
        self.assertEqual(result.decisive_metrics.tp, 1)
        self.assertEqual(result.decisive_metrics.fp, 0)
        self.assertEqual(result.decisive_metrics.fn, 0)

    def test_markdown_report_includes_outcome_breakdown(self):
        from football_analytics.evaluation.event_evaluator import evaluate_pass_events, format_evaluation_markdown
        pred = [{"start_time": 1.0, "team_id": 0, "outcome": "completed", "pass_length_class": "short"}]
        report = format_evaluation_markdown(evaluate_pass_events(pred, pred))
        self.assertIn("Outcome: completed", report)

    def test_metrica_tracking_and_away_event_ids_align(self):
        from football_analytics.evaluation.metrica_loader import load_metrica_tracking, load_metrica_pass_ground_truth
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home, away, events = (root / name for name in ("home.csv", "away.csv", "events.csv"))
            header = ",,,Home,,\n,,,4,,\nPeriod,Frame,Time [s],Player4,,Ball,\n"
            home.write_text(header + "1,1,0.04,0.1,0.5,0.7,0.5\n")
            away.write_text(header.replace("Home", "Away") + "1,1,0.04,0.7,0.5,0.7,0.5\n")
            events.write_text("Team,Type,Start Frame,Start Time [s],End Frame,End Time [s],From,To\nAway,PASS,1,0.04,2,0.08,Player4,Player5\n")
            record = load_metrica_tracking(home, away)[0]
            event = load_metrica_pass_ground_truth(events)[0]
            self.assertEqual(event["actor_track_id"], 104)
            self.assertIn(event["actor_track_id"], record.players)
            self.assertEqual(record.possession.player_id, 104)


@unittest.skipIf(np is None, "NumPy required for analytics regression tests")
class TestMember4ReviewRegressions(unittest.TestCase):
    def test_adapter_keeps_goalkeeper_role_with_unknown_team(self):
        from types import SimpleNamespace
        from football_analytics.adapters import _infer_role, _project_point_homography
        self.assertEqual(_infer_role(SimpleNamespace(class_id=3, class_name="goalkeeper"), -1), "goalkeeper")
        self.assertEqual(_infer_role(SimpleNamespace(class_id=1, class_name="player"), -1), "player")
        self.assertEqual(_project_point_homography((2, 3), np.full((3, 3), np.nan)), (None, None))

    def test_sparse_sampling_preserves_pass(self):
        records = _build_synthetic_match_sequence()
        events = PassDetector().detect_passes([records[i] for i in (0, 10, 25)])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].receiver_track_id, 8)

    def test_missing_checkpoint_does_not_silently_fallback(self):
        with self.assertRaises(FileNotFoundError):
            TemporalPassScorer(checkpoint_path=Path("missing-review-checkpoint.pt"))

    def test_unsorted_tracking_rejected(self):
        records = _build_synthetic_match_sequence()[:3]
        with self.assertRaises(ValueError):
            PassDetector().detect_passes(list(reversed(records)))

    def test_pixel_offside_is_uncertain(self):
        records = _build_synthetic_match_sequence()
        for record in records:
            for player in record.players.values():
                player.pitch_x = player.pitch_y = None
            if record.ball:
                record.ball.pitch_x = record.ball.pitch_y = None
        event = OffsideEstimator().evaluate_single_release(records, 35, 8, 9, 0)
        self.assertEqual(event.decision, "ambiguous_uncertain")

    def test_zero_calibration_is_not_replaced_by_default(self):
        record = _build_synthetic_match_sequence()[35]
        record.calibration_confidence = None
        record.players[9].calibration_confidence = 0.0
        event = OffsideEstimator().evaluate_single_release([record], 0, 8, 9, 0)
        self.assertEqual(event.decision, "ambiguous_uncertain")
        self.assertIn("low_calibration_confidence", event.uncertainty_flags)

    def test_team_votes_cached_once_per_frame(self):
        from run_event_detection_pipeline import _FrameTeamClassifier
        class Clusterer:
            calls = 0
            def predict_team(self, crop, track_id=None):
                self.calls += 1
                return (0, 0.9, (255, 0, 0))
        clusterer = Clusterer()
        wrapper = _FrameTeamClassifier(clusterer)
        wrapper.predict_team(None, track_id=7)
        wrapper.predict_team(None, track_id=7)
        self.assertEqual(clusterer.calls, 1)
        wrapper.predictions.clear()
        wrapper.predict_team(None, track_id=7)
        self.assertEqual(clusterer.calls, 2)

    def test_training_rejects_labels_outside_partition(self):
        from football_analytics.passing.train_temporal_model import build_training_dataset
        records = _build_synthetic_match_sequence()[:30]
        X, y = build_training_dataset(records, [{"start_time": 10, "end_time": 11}])
        self.assertEqual(len(y), 0)

    def test_backward_ball_path_does_not_skip_release_geometry(self):
        from football_analytics.schemas import PassEvent
        record = _build_synthetic_match_sequence()[35]
        event = PassEvent(event_id="backward", match_id=record.match_id, start_frame=record.frame_id,
                          actor_track_id=8, receiver_track_id=9, team_id=0, receiver_team_id=0,
                          start_pos=(54, 32), end_pos=(50, 32), coordinate_mode="metric_pitch")
        checks = OffsideEstimator().evaluate_passes([record], [event])
        self.assertEqual(len(checks), 1)
        self.assertEqual(checks[0].decision, "offside")

    def test_mixed_calibration_network_uses_pixel_units_consistently(self):
        records = _build_synthetic_match_sequence()
        events = PassDetector().detect_passes(records)
        # One event is uncalibrated; reconstruct its endpoints from pixel tracking.
        event = events[1]
        event.coordinate_mode = "pixel_fallback"
        event.distance_m = None
        event.start_pos = records[event.start_frame].ball.center_px
        event.end_pos = records[event.end_frame].ball.center_px
        net = PassingNetworkBuilder().build_for_team(events, 0, records)
        self.assertEqual(net.coordinate_mode, "pixel_fallback")
        self.assertEqual(net.summary["distance_unit"], "pixels")
        self.assertGreater(net.nodes[8].avg_x, 500)

    def test_missing_endpoint_position_does_not_fabricate_pass(self):
        records = [
            FrameTrackingRecord(
                match_id="missing_pos", frame_id=0, timestamp=0.0, fps=25.0,
                players={}, ball=None,
                possession=PossessionSnapshot(player_id=10, team_id=0, team_name="Team A", distance_px=5.0, confidence=0.9),
            ),
            FrameTrackingRecord(
                match_id="missing_pos", frame_id=5, timestamp=0.2, fps=25.0,
                players={}, ball=None, possession=None,
            ),
            FrameTrackingRecord(
                match_id="missing_pos", frame_id=10, timestamp=0.4, fps=25.0,
                players={8: PlayerTrackState(track_id=8, team_id=0, foot_px=(600.0, 300.0))},
                ball=BallTrackState(center_px=(600.0, 300.0)),
                possession=PossessionSnapshot(player_id=8, team_id=0, team_name="Team A", distance_px=5.0, confidence=0.9),
            ),
        ]
        self.assertEqual(PassDetector().detect_passes(records), [])

    def test_offside_halfway_line_clamps_metric_line_and_margin(self):
        rec = _make_metric_frame(
            frame_id=10,
            fps=25.0,
            players_xy={
                10: (0, 44.0, 34.0),  # passer in own half
                9: (0, 50.0, 34.0),   # attacker in own half, ahead of defenders
                1: (1, 48.0, 34.0),   # high-line defender 1
                4: (1, 47.0, 30.0),   # high-line defender 2
            },
            ball_xy=(44.0, 34.0),
            poss_player=10,
            cal_conf=0.95,
        )
        ev = OffsideEstimator().evaluate_single_release([rec], 0, 10, 9, 0)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.offside_line_x, 52.5)
        self.assertLess(ev.margin_m, 0.0)
        self.assertEqual(ev.decision, "onside")

    def test_offside_fewer_than_two_defenders_keeps_metric_mode(self):
        rec = _make_metric_frame(
            frame_id=10,
            fps=25.0,
            players_xy={
                10: (0, 44.0, 34.0),
                9: (0, 88.0, 34.0),
                1: (1, 100.0, 34.0),  # only 1 defender visible
            },
            ball_xy=(44.0, 34.0),
            poss_player=10,
            cal_conf=0.92,
        )
        ev = OffsideEstimator().evaluate_single_release([rec], 0, 10, 9, 0)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.decision, "ambiguous_uncertain")
        self.assertEqual(ev.coordinate_mode, "metric_pitch")
        self.assertIn("fewer_than_two_defenders_visible", ev.uncertainty_flags)
        self.assertNotIn("uncalibrated_pixel_fallback", ev.uncertainty_flags)

    def test_training_dataset_handles_nullable_json_fields(self):
        from football_analytics.passing.train_temporal_model import build_training_dataset
        records = _build_synthetic_match_sequence()[:40]
        gt = [
            {
                "match_id": records[0].match_id,
                "start_time": 0.4,
                "end_time": None,
                "start_frame": None,
                "end_frame": None,
                "actor_track_id": None,
                "receiver_track_id": None,
            }
        ]
        X, y = build_training_dataset(records, gt, negatives_per_positive=1)
        self.assertGreaterEqual(int(np.sum(y == 1)), 1)
        self.assertEqual(X.shape[1:], (32, 10))

    def test_adapter_sanitizes_nonfinite_coords_and_ignores_unknown_possession_team(self):
        from types import SimpleNamespace
        bbox = SimpleNamespace(x1=10, y1=20, x2=30, y2=80, center=(20, 50), bottom_center=(20, 80))
        fs = SimpleNamespace(
            frame_index=1,
            players={7: SimpleNamespace(id=7, class_id=1, class_name="player", confidence=0.9, bbox=bbox)},
            referees={99: SimpleNamespace(id=99, class_id=2, class_name="referee", confidence=0.9, bbox=bbox)},
            ball=SimpleNamespace(id=0, class_id=0, class_name="ball", confidence=0.9, bbox=bbox),
        )
        poss = SimpleNamespace(player_id=99, distance=5.0, team_id=-1, team_name="Unknown", confidence=0.5)
        rec = frame_state_to_tracking_record(
            frame=None,
            frame_state=fs,
            clusterer=None,
            possession_info=poss,
            pitch_coords_by_track={7: (float("nan"), 10.0)},
            ball_pitch_coords=(float("inf"), 10.0),
        )
        self.assertFalse(rec.players[7].has_metric_coords)
        self.assertIsNone(rec.players[7].pitch_x)
        self.assertIsNone(rec.ball.pitch_x)
        self.assertEqual(rec.players[99].role, "referee")

    def test_adapter_trusts_class_name_over_numeric_id_for_checkpoint_mapping(self):
        from types import SimpleNamespace
        bbox = SimpleNamespace(x1=10, y1=20, x2=30, y2=80, center=(20, 50), bottom_center=(20, 80))
        # Matches Model/football_detector_best.pt: {0: ball, 1: goalkeeper, 2: player, 3: referee}
        fs = SimpleNamespace(
            frame_index=1,
            players={
                1: SimpleNamespace(id=1, class_id=1, class_name="goalkeeper", confidence=0.9, bbox=bbox),
                2: SimpleNamespace(id=2, class_id=2, class_name="player", confidence=0.9, bbox=bbox),
                3: SimpleNamespace(id=3, class_id=3, class_name="referee", confidence=0.9, bbox=bbox),
            },
            referees={},
            ball=None,
        )
        class FittedClusterer:
            is_fitted = True
            def crop_torso(self, frame, bbox): return frame
            def predict_team(self, crop, track_id=None): return (0, 0.9, (255, 0, 0))
        rec = frame_state_to_tracking_record(
            frame=np.zeros((100, 100, 3), dtype=np.uint8),
            frame_state=fs,
            clusterer=FittedClusterer(),
        )
        self.assertEqual(rec.players[1].role, "goalkeeper")
        self.assertEqual(rec.players[2].role, "player")
        self.assertEqual(rec.players[2].team_id, 0)
        self.assertEqual(rec.players[3].role, "referee")
        self.assertEqual(rec.players[3].team_id, -1)

    def test_pixel_mode_rejects_teleport_speed_false_positives(self):
        def _px_frame(fid, t, bx, poss_pid, poss_team):
            return FrameTrackingRecord(
                match_id="px_teleport", frame_id=fid, timestamp=t, fps=30.0,
                frame_width=1024, frame_height=576,
                players={
                    1: PlayerTrackState(track_id=1, team_id=0, foot_px=(200.0, 300.0)),
                    2: PlayerTrackState(track_id=2, team_id=0, foot_px=(650.0, 300.0)),
                },
                ball=BallTrackState(center_px=(bx, 300.0)),
                possession=PossessionSnapshot(
                    player_id=poss_pid, team_id=poss_team,
                    team_name="Team A", distance_px=10.0, confidence=0.9,
                ) if poss_pid is not None else None,
            )
        # 450 px jump in 0.10s (4500 px/s) -> must be rejected
        recs = [
            _px_frame(0, 0.00, 200.0, 1, 0),
            _px_frame(1, 0.033, 200.0, 1, 0),
            _px_frame(2, 0.067, 420.0, None, -1),
            _px_frame(3, 0.10, 650.0, 2, 0),
        ]
        self.assertEqual(PassDetector().detect_passes(recs), [])

    def test_pytorch_tcn_and_bilstm_train_save_load_smoke(self):
        from football_analytics.passing.temporal_model import TORCH_AVAILABLE
        if not TORCH_AVAILABLE:
            self.skipTest("PyTorch required for TCN/BiLSTM train-save-load smoke test")
        from football_analytics.passing.train_temporal_model import train_model

        rng = np.random.default_rng(7)
        X_train = rng.normal(0.0, 1.0, size=(12, 32, 10)).astype(np.float32)
        y_train = np.array([0, 1] * 6, dtype=np.int64)
        X_val = rng.normal(0.0, 1.0, size=(6, 32, 10)).astype(np.float32)
        y_val = np.array([0, 1] * 3, dtype=np.int64)
        records = _build_synthetic_match_sequence(fps=25.0)

        with tempfile.TemporaryDirectory() as tmp:
            for arch in ("tcn", "bilstm"):
                out_dir = Path(tmp) / arch
                report = train_model(
                    X_train, y_train, X_val, y_val,
                    arch=arch, epochs=2, batch_size=4, output_dir=out_dir,
                )
                ckpt = Path(report["checkpoint"])
                self.assertTrue(ckpt.is_file())
                scorer = TemporalPassScorer(arch=arch, checkpoint_path=ckpt)
                self.assertIsNotNone(scorer.model)
                score = scorer.score_window(records, 10, 25, sender_id=10, receiver_id=8)
                self.assertGreaterEqual(score, 0.0)
                self.assertLessEqual(score, 1.0)


if __name__ == "__main__":
    unittest.main()
