"""
End-to-End Member 4 Event Detection Pipeline for Pitch-Vision.

Supports two execution modes:
1. Video mode (`--video path/to/match.mp4`):
   Runs Member 1's `src/` detector + team clusterer + possession tracker,
   saves structured `tracking_records.jsonl`, then runs Member 4 analytics.
2. Offline JSONL mode (`--from-jsonl path/to/tracking_records.jsonl`):
   Consumes previously saved tracking JSONL (with optional Member 3 pitch coords)
   without rerunning YOLO, producing:
   - pass_events.json
   - offside_events.json
   - passing_networks.json
   - passing_network_team_0.png / passing_network_team_1.png
   - offside_check_*.png (for detected offside checks)
   - evaluation_report.json & evaluation_report.md (if --ground-truth-passes is given)
"""

from __future__ import annotations

import argparse
import json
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


def extract_tracking_from_video(
    video_path: Path,
    match_id: str,
    max_frames: Optional[int] = None,
    homography_json: Optional[Path] = None,
) -> List[FrameTrackingRecord]:
    """
    Run Member 1's existing `src/` pipeline on a broadcast match video and convert
    each frame into a `FrameTrackingRecord`.
    """
    import cv2
    import numpy as np

    # Lazy imports of Member 1's Pitch-Vision modules
    from src.config import SAMPLE_FRAME_STEP, SAMPLE_MAX_FRAMES
    from src.detector import FootballDetector
    from src.possession_tracker import PossessionTracker
    from src.team_clusterer import TeamClusterer

    homographies: Dict[int, Tuple[np.ndarray, float]] = {}
    if homography_json and homography_json.exists():
        raw_h = json.loads(homography_json.read_text(encoding="utf-8"))
        for k, v in raw_h.items():
            homographies[int(k)] = (
                np.asarray(v["H"], dtype=np.float64),
                float(v.get("calibration_confidence", 0.8)),
            )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    detector = FootballDetector()
    clusterer = TeamClusterer(n_teams=2)
    possession_tracker = PossessionTracker()

    # Pass 1: Sample torso crops to fit GMM team clusterer
    crops = []
    sample_idx = 0
    while sample_idx < SAMPLE_MAX_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break
        if sample_idx % SAMPLE_FRAME_STEP == 0:
            state = detector.process_frame(frame)
            for p in state.players.values():
                crops.append(clusterer.crop_torso(frame, p.bbox))
        sample_idx += 1

    clusterer.fit_gmm(crops)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Pass 2: Full tracking + possession extraction
    records: List[FrameTrackingRecord] = []
    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if max_frames is not None and frame_id >= max_frames:
            break

        state = detector.process_frame(frame)
        poss_info = possession_tracker.get_possession(frame, state, clusterer)

        H, cal_conf = homographies.get(frame_id, (None, None))
        rec = frame_state_to_tracking_record(
            frame=frame,
            frame_state=state,
            clusterer=clusterer,
            possession_info=poss_info,
            match_id=match_id,
            frame_id=frame_id,
            fps=fps,
            homography=H,
            calibration_confidence=cal_conf,
        )
        records.append(rec)
        frame_id += 1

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
) -> Dict[str, object]:
    """Execute all Member 4 modules on `records` and persist outputs to `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pass spotting (rules + optional temporal TCN/BiLSTM scorer)
    scorer = TemporalPassScorer(arch=temporal_arch, checkpoint_path=temporal_ckpt)
    pass_detector = PassDetector(config=PassDetectorConfig(), temporal_scorer=scorer)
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
    offside_estimator = OffsideEstimator(config=OffsideConfig())
    offside_events = offside_estimator.evaluate_passes(records, pass_events)
    save_events_json(offside_events, output_dir / "offside_events.json")

    rec_by_frame = {r.frame_id: r for r in records}
    for ev in offside_events[:plot_offside_limit]:
        if ev.frame_id in rec_by_frame:
            offside_estimator.plot_offside_diagram(
                rec_by_frame[ev.frame_id],
                ev,
                output_dir / f"{ev.event_id}.png",
            )

    # 4. Optional ground-truth evaluation (Precision / Recall / F1)
    eval_summary = None
    if ground_truth_passes and ground_truth_passes.exists():
        gt_passes = json.loads(ground_truth_passes.read_text(encoding="utf-8"))
        pass_eval = evaluate_pass_events(pass_events, gt_passes)

        offside_eval = None
        if ground_truth_offside and ground_truth_offside.exists():
            gt_off = json.loads(ground_truth_offside.read_text(encoding="utf-8"))
            offside_eval = evaluate_offside_events(offside_events, gt_off)

        save_evaluation_json(pass_eval, offside_eval, output_dir / "evaluation_report.json")
        md = format_evaluation_markdown(pass_eval, offside_eval)
        (output_dir / "evaluation_report.md").write_text(md, encoding="utf-8")
        eval_summary = pass_eval["overall"]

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
        "evaluation_overall": eval_summary,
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
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--homography-json", type=Path, default=None, help="Optional Member 3 homography JSON")
    parser.add_argument("--temporal-ckpt", type=Path, default=None, help="Optional trained TCN/BiLSTM .pt weights")
    parser.add_argument("--temporal-arch", type=str, default="tcn", choices=["tcn", "bilstm"])
    parser.add_argument("--ground-truth-passes", type=Path, default=None)
    parser.add_argument("--ground-truth-offside", type=Path, default=None)
    args = parser.parse_args()

    if args.video is not None:
        records = extract_tracking_from_video(
            video_path=args.video,
            match_id=args.match_id,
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
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
