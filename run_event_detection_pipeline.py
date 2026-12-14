"""
End-to-End Member 4 Event Detection Pipeline for Pitch-Vision.

Wired directly to Member 1's `src/` pipeline (`detector.py`, `team_clusterer.py`,
`possession_tracker.py`, `config.py`):
- Phase 1: Samples torso crops with `use_tracking=False`, fits GMM, then calls `detector.reset_tracker()`.
- Phase 2: Runs ByteTrack tracking every `--process-step` frames (default 3, matching `run_team_possession_pipeline.py`), saves `tracking_records.jsonl`.
- Phase 3: Runs Member 4 analytics (pass spotting, passing networks + 2D plots, experimental offside geometry + diagrams, optional Precision/Recall/F1 evaluation).
- Optional Phase 4 (`--render-video`): Renders an annotated broadcast MP4 with live pass arrows, pass counters, and experimental offside alerts.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from football_analytics.adapters import frame_state_to_tracking_record
from football_analytics.evaluation.event_evaluator import (
    evaluate_offside_events,
    evaluate_pass_events,
    format_evaluation_markdown,
    save_evaluation_json,
)
from football_analytics.offside.offside_estimator import OffsideConfig, OffsideEstimator
from football_analytics.passing.pass_detector import PassDetector, PassDetectorConfig
from football_analytics.passing.passing_network import PassingNetworkBuilder
from football_analytics.passing.temporal_model import TemporalPassScorer
from football_analytics.schemas import (
    FrameTrackingRecord,
    load_tracking_jsonl,
    save_events_json,
    save_tracking_jsonl,
)


class _FrameTeamClassifier:
    """Cache per-frame predictions so referee votes advance once per track/frame."""

    def __init__(self, clusterer):
        self.clusterer = clusterer
        self.predictions = {}

    def __getattr__(self, name):
        return getattr(self.clusterer, name)

    def predict_team(self, torso_bgr, track_id=None):
        if track_id is None:
            return self.clusterer.predict_team(torso_bgr, track_id=track_id)
        if track_id not in self.predictions:
            self.predictions[track_id] = self.clusterer.predict_team(torso_bgr, track_id=track_id)
        return self.predictions[track_id]


def extract_tracking_from_video(
    video_path: Path,
    match_id: str,
    *,
    sample_max_frames: Optional[int] = None,
    sample_step: Optional[int] = None,
    process_step: int = 3,
    dist_threshold: Optional[float] = None,
    max_frames: Optional[int] = None,
    homography_json: Optional[Path] = None,
) -> List[FrameTrackingRecord]:
    """
    Run Member 1's `src/` pipeline on a broadcast match video and convert
    every processed frame into a Member 4 `FrameTrackingRecord`.
    """
    import cv2
    import numpy as np

    from src.config import (
        MODEL_PATH,
        POSSESSION_DIST_THRESHOLD,
        SAMPLE_FRAME_STEP,
        SAMPLE_MAX_FRAMES,
    )
    from src.detector import FootballDetector
    from src.possession_tracker import PossessionTracker
    from src.team_clusterer import TeamClusterer

    s_max = sample_max_frames if sample_max_frames is not None else SAMPLE_MAX_FRAMES
    s_step = sample_step if sample_step is not None else SAMPLE_FRAME_STEP
    d_thresh = dist_threshold if dist_threshold is not None else POSSESSION_DIST_THRESHOLD
    if process_step < 1 or s_step < 1 or s_max < 1 or (max_frames is not None and max_frames < 1):
        raise ValueError("Frame steps and frame limits must be positive.")
    if homography_json is not None and not homography_json.is_file():
        raise FileNotFoundError(f"Homography file not found: {homography_json}")

    homographies: Dict[int, Tuple[np.ndarray, float]] = {}
    if homography_json and homography_json.exists():
        raw_h = json.loads(homography_json.read_text(encoding="utf-8"))
        for k, v in raw_h.items():
            H = np.asarray(v["H"], dtype=np.float64)
            if H.shape != (3, 3) or not np.isfinite(H).all() or np.linalg.matrix_rank(H) < 3:
                raise ValueError(f"Invalid 3x3 homography at frame {k}")
            raw_conf = v.get("calibration_confidence")
            homographies[int(k)] = (
                H,
                float(0.8 if raw_conf is None else raw_conf),
            )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
    fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0) else 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    detector = FootballDetector(model_path=str(MODEL_PATH))
    ball_detector = FootballDetector(model_path=str(MODEL_PATH))
    clusterer = TeamClusterer(n_teams=2)
    frame_classifier = _FrameTeamClassifier(clusterer)
    possession_tracker = PossessionTracker(dist_threshold=d_thresh)

    # Phase 1: Sample torso crops with use_tracking=False (matches run_team_possession_pipeline.py)
    crops = []
    sample_idx = 0
    try:
        while cap.isOpened() and sample_idx < s_max:
            ret, frame = cap.read()
            if not ret:
                break
            if sample_idx % s_step == 0:
                state = detector.process_frame(frame, frame_index=sample_idx, use_tracking=False)
                for p in state.players.values():
                    crop = clusterer.crop_torso(frame, p.bbox)
                    if crop.size > 0:
                        crops.append(crop)
            sample_idx += 1
    finally:
        cap.release()
    if not clusterer.fit_gmm(crops):
        raise RuntimeError("TeamClusterer GMM failed to fit on sampled video frames.")

    # Reset tracker before Phase 2 so ByteTrack IDs start cleanly
    detector.reset_tracker()

    # Phase 2: Full tracking + possession extraction
    cap = cv2.VideoCapture(str(video_path))
    records: List[FrameTrackingRecord] = []
    frame_idx = 0
    t0 = time.time()
    prev_thumb: Optional[np.ndarray] = None
    pending_scene_cut = False
    last_ball_center: Optional[Tuple[float, float]] = None
    last_ball_frame: Optional[int] = None

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if max_frames is not None and frame_idx >= max_frames:
                break

            # Lightweight hard broadcast camera-cut detection across every read frame
            thumb = cv2.resize(frame, (160, 90)).astype(np.float32)
            if prev_thumb is not None:
                mad = float(np.mean(np.abs(thumb - prev_thumb)))
                if mad > 35.0:
                    pending_scene_cut = True
            prev_thumb = thumb

            if frame_idx % max(1, process_step) == 0:
                is_scene_cut = pending_scene_cut
                pending_scene_cut = False
                if is_scene_cut:
                    possession_tracker.reset()
                    last_ball_center = None
                    last_ball_frame = None

                state = detector.process_frame(frame, frame_index=frame_idx, use_tracking=True)
                # ByteTrack drops fast-moving tiny balls when IoU=0; recover ball
                # with a separate untracked pass plus temporal-continuity gating.
                if state.ball is None:
                    ball_state = ball_detector.process_frame(frame, frame_index=frame_idx, use_tracking=False)
                    cand = ball_state.ball
                    if cand is not None:
                        cx, cy = float(cand.bbox.center[0]), float(cand.bbox.center[1])
                        accept = cand.confidence >= 0.45
                        if not accept and last_ball_center is not None and last_ball_frame is not None:
                            dt_b = max((frame_idx - last_ball_frame) / fps, 1.0 / fps)
                            jump_speed = math.hypot(cx - last_ball_center[0], cy - last_ball_center[1]) / dt_b
                            accept = jump_speed <= max(1400.0, 1.4 * float(frame.shape[1])) and cand.confidence >= 0.25
                        elif not accept and last_ball_center is None:
                            accept = cand.confidence >= 0.35
                        if accept:
                            state.ball = cand

                if state.ball is not None:
                    last_ball_center = (float(state.ball.bbox.center[0]), float(state.ball.bbox.center[1]))
                    last_ball_frame = frame_idx

                frame_classifier.predictions.clear()
                poss_info = possession_tracker.get_possession(frame, state, frame_classifier)

                H, cal_conf = homographies.get(frame_idx, (None, None))
                rec = frame_state_to_tracking_record(
                    frame=frame,
                    frame_state=state,
                    clusterer=frame_classifier,
                    possession_info=poss_info,
                    match_id=match_id,
                    frame_id=frame_idx,
                    fps=fps,
                    homography=H,
                    calibration_confidence=cal_conf,
                    scene_cut=is_scene_cut,
                )
                records.append(rec)

            if frame_idx > 0 and frame_idx % 90 == 0:
                print(f"  -> Extracted frame {frame_idx}/{total_frames} ({time.time() - t0:.1f}s)")
            frame_idx += 1
    finally:
        cap.release()
    return records


def run_member4_analytics(
    records: List[FrameTrackingRecord],
    output_dir: Path,
    *,
    temporal_ckpt: Optional[Path] = None,
    temporal_arch: str = "tcn",
    ground_truth_passes: Optional[Path] = None,
    ground_truth_offside: Optional[Path] = None,
    plot_offside_limit: int = 5,
    source_video: Optional[Path] = None,
    render_video: bool = False,
    process_step: int = 3,
    attacking_direction_by_team: Optional[Dict[int, int]] = None,
) -> Dict[str, object]:
    """Execute all Member 4 modules on `records` and persist outputs to `output_dir`."""
    if not records:
        raise ValueError("No tracking records to analyze.")
    for label, path in (("Pass ground truth", ground_truth_passes), ("Offside ground truth", ground_truth_offside)):
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"{label} file not found: {path}")
    if render_video and (source_video is None or not source_video.is_file()):
        raise ValueError("Rendering requires an existing source video.")
    directions = attacking_direction_by_team or {0: 1, 1: -1}
    if set(directions) != {0, 1} or set(directions.values()) != {-1, 1}:
        raise ValueError("Teams 0 and 1 must attack in opposite directions (+1/-1).")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pass spotting (rules + optional temporal TCN/BiLSTM scorer)
    scorer = TemporalPassScorer(arch=temporal_arch, checkpoint_path=temporal_ckpt)
    pass_detector = PassDetector(config=PassDetectorConfig(attacking_direction_by_team=directions), temporal_scorer=scorer)
    pass_events = pass_detector.detect_passes(records)
    save_events_json(pass_events, output_dir / "pass_events.json")

    # 2. Passing networks + centrality + 2D plots
    net_builder = PassingNetworkBuilder()
    networks = net_builder.build_all_teams(pass_events, records=records)
    net_builder.save_networks_json(networks, output_dir / "passing_networks.json")

    team_plot_colors = {0: "#2563eb", 1: "#dc2626"}
    for tid, net in networks.items():
        if net.nodes:
            net_builder.plot_network(
                net,
                output_dir / f"passing_network_team_{tid}.png",
                team_color=team_plot_colors.get(tid, "#0f766e"),
            )

    # 3. Experimental offside geometry with uncertainty bounds
    offside_estimator = OffsideEstimator(config=OffsideConfig(attacking_direction_by_team=directions))
    offside_events = offside_estimator.evaluate_passes(records, pass_events)
    save_events_json(offside_events, output_dir / "offside_events.json")

    rec_by_frame = {r.frame_id: r for r in records}
    for ev in offside_events[: max(0, plot_offside_limit)]:
        if ev.frame_id in rec_by_frame:
            offside_estimator.plot_offside_diagram(
                rec_by_frame[ev.frame_id],
                ev,
                output_dir / f"{ev.event_id}.png",
            )

    # 4. Optional annotated broadcast video output
    annotated_video_out = None
    if render_video and source_video is not None and source_video.exists():
        from football_analytics.video_overlay import render_annotated_event_video
        annotated_video_out = str(
            render_annotated_event_video(
                video_path=source_video,
                records=records,
                pass_events=pass_events,
                offside_events=offside_events,
                output_video_path=output_dir / f"{source_video.stem}_member4_events.mp4",
                process_step=process_step,
            )
        )

    # 5. Optional ground-truth evaluation (Precision / Recall / F1)
    eval_summary = None
    offside_eval_summary = None
    if ground_truth_passes is not None or ground_truth_offside is not None:
        pass_eval = None
        if ground_truth_passes is not None:
            gt_passes = json.loads(ground_truth_passes.read_text(encoding="utf-8"))
            pass_eval = evaluate_pass_events(pass_events, gt_passes)
        offside_eval = None
        if ground_truth_offside and ground_truth_offside.exists():
            gt_off = json.loads(ground_truth_offside.read_text(encoding="utf-8"))
            offside_eval = evaluate_offside_events(offside_events, gt_off)

        save_evaluation_json(pass_eval, offside_eval, output_dir / "evaluation_report.json")
        md = format_evaluation_markdown(pass_eval, offside_eval)
        (output_dir / "evaluation_report.md").write_text(md, encoding="utf-8")
        eval_summary = pass_eval["overall"] if pass_eval is not None else None
        offside_eval_summary = (
            asdict(offside_eval.decisive_metrics) if offside_eval is not None else None
        )

    summary = {
        "frames_processed": len(records),
        "passes_detected": len(pass_events),
        "completed_passes": sum(1 for e in pass_events if e.outcome == "completed"),
        "interceptions": sum(1 for e in pass_events if e.outcome == "interception"),
        "incomplete_passes": sum(1 for e in pass_events if e.outcome == "incomplete"),
        "progressive_passes": sum(1 for e in pass_events if e.is_progressive),
        "offside_checks": len(offside_events),
        "offside_decisions": {
            "offside": sum(1 for e in offside_events if e.decision == "offside"),
            "onside": sum(1 for e in offside_events if e.decision == "onside"),
            "ambiguous_uncertain": sum(1 for e in offside_events if e.decision == "ambiguous_uncertain"),
        },
        "annotated_video": annotated_video_out,
        "evaluation_overall": eval_summary,
        "offside_evaluation_decisive": offside_eval_summary,
        "temporal_scorer": "trained_model" if scorer.model is not None else "kinematic_heuristic",
        "attacking_direction_by_team": directions,
    }
    (output_dir / "event_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Pitch-Vision Member 4 Event Detection Pipeline")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--video", type=Path, help="Path to input broadcast match video")
    src_group.add_argument("--from-jsonl", type=Path, help="Path to pre-extracted tracking JSONL")

    parser.add_argument("--match-id", type=str, default="match_001")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/member4_events"))
    parser.add_argument("--process-step", type=int, default=3, help="Process every Nth video frame (default: 3)")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--homography-json", type=Path, default=None, help="Optional Member 3 homography JSON")
    parser.add_argument("--temporal-ckpt", type=Path, default=None, help="Optional trained TCN/BiLSTM .pt weights")
    parser.add_argument("--temporal-arch", type=str, default="tcn", choices=["tcn", "bilstm"])
    parser.add_argument("--render-video", action="store_true", help="Render annotated broadcast MP4 with pass arrows & offside alerts")
    parser.add_argument("--ground-truth-passes", type=Path, default=None)
    parser.add_argument("--ground-truth-offside", type=Path, default=None)
    parser.add_argument("--team-0-direction", type=int, choices=[-1, 1], default=1,
                        help="Team 0 attack direction on pitch x; team 1 uses the opposite.")
    args = parser.parse_args()

    if args.video is not None:
        records = extract_tracking_from_video(
            video_path=args.video,
            match_id=args.match_id,
            process_step=args.process_step,
            max_frames=args.max_frames,
            homography_json=args.homography_json,
        )
        save_tracking_jsonl(records, args.output_dir / "tracking_records.jsonl")
    else:
        records = load_tracking_jsonl(args.from_jsonl)

    summary = run_member4_analytics(
        records=records,
        output_dir=args.output_dir,
        temporal_ckpt=args.temporal_ckpt,
        temporal_arch=args.temporal_arch,
        ground_truth_passes=args.ground_truth_passes,
        ground_truth_offside=args.ground_truth_offside,
        source_video=args.video,
        render_video=args.render_video,
        process_step=args.process_step,
        attacking_direction_by_team={0: args.team_0_direction, 1: -args.team_0_direction},
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
