import argparse
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from src.config import (
    INPUT_VIDEO_PATH,
    OUTPUT_VIDEO_PATH,
    MODEL_PATH,
    SAMPLE_MAX_FRAMES,
    SAMPLE_FRAME_STEP,
    POSSESSION_DIST_THRESHOLD,
)
from src.detector import FootballDetector
from src.team_clusterer import TeamClusterer
from src.possession_tracker import PossessionTracker, PossessionInfo


def draw_broadcast_scoreboard(
    frame: np.ndarray,
    team1_name: str,
    team2_name: str,
    t1_bgr: Tuple[int, int, int],
    t2_bgr: Tuple[int, int, int],
    pct_t1: float,
    pct_t2: float,
    uncontrolled_seconds: float = 0.0,
    poss_info: Optional[PossessionInfo] = None,
) -> None:
    """Draw a broadcast-style possession scoreboard."""
    h, w = frame.shape[:2]
    bar_w = min(820, w - 40)
    bar_h = 45
    x1, y1 = (w - bar_w) // 2, 15
    x2, y2 = x1 + bar_w, y1 + bar_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 80, 80), 1)

    t1_active = poss_info is not None and poss_info.team_id == 0
    cv2.rectangle(frame, (x1 + 8, y1 + 8), (x1 + 26, y2 - 8), t1_bgr, -1)
    t1_text = f"{team1_name.upper()[:12]}: {pct_t1:.1f}%"
    if t1_active:
        cv2.rectangle(frame, (x1 + 30, y1 + 4), (x1 + 255, y2 - 4), t1_bgr, 2)
        t1_text = f"> {t1_text}"
    cv2.putText(frame, t1_text, (x1 + 35, y1 + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    div1_x = x1 + 265
    cv2.line(frame, (div1_x, y1 + 8), (div1_x, y2 - 8), (100, 100, 100), 1)

    t2_start_x = div1_x + 15
    cv2.rectangle(frame, (t2_start_x, y1 + 8), (t2_start_x + 18, y2 - 8), t2_bgr, -1)
    t2_text = f"{team2_name.upper()[:12]}: {pct_t2:.1f}%"
    if poss_info is not None and poss_info.team_id == 1:
        cv2.rectangle(frame, (t2_start_x + 22, y1 + 4),
                      (t2_start_x + 245, y2 - 4), t2_bgr, 2)
        t2_text = f"> {t2_text}"
    cv2.putText(frame, t2_text, (t2_start_x + 26, y1 + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    div2_x = t2_start_x + 255
    cv2.line(frame, (div2_x, y1 + 8), (div2_x, y2 - 8), (100, 100, 100), 1)
    cv2.putText(frame, f"NO CONTROL: {uncontrolled_seconds:.1f}s",
                (div2_x + 15, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.50, (180, 180, 180), 1)


def read_video(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open input video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)

    cap.release()
    if not frames:
        raise ValueError(f"No readable frames found in: {video_path}")

    return frames, fps, width, height


def run_pipeline(
    input_video: Path,
    output_video: Path,
    sample_max_frames: int = SAMPLE_MAX_FRAMES,
    sample_step: int = SAMPLE_FRAME_STEP,
    process_step: int = 3,
    dist_threshold: float = POSSESSION_DIST_THRESHOLD,
) -> None:
    if not input_video.exists():
        raise FileNotFoundError(f"Input video not found: {input_video}")
    if sample_step < 1 or process_step < 1:
        raise ValueError("sample_step and process_step must be >= 1")

    print("=" * 58)
    print("FOOTBALL TEAM CLUSTERING & POSSESSION PIPELINE")
    print("=" * 58)
    print(f"Input video : {input_video}")
    print(f"YOLO model  : {MODEL_PATH}")
    print(f"Process step: every {process_step} frame(s)")
    print(f"Distance threshold: {dist_threshold}px")

    frames, fps, width, height = read_video(input_video)
    print(f"Loaded {len(frames)} frames | {width}x{height} | {fps:.2f} FPS")

    detector = FootballDetector(model_path=str(MODEL_PATH))
    clusterer = TeamClusterer(n_teams=2)
    possession_tracker = PossessionTracker(dist_threshold=dist_threshold)

    # PHASE 1: collect player torso crops for the two-team GMM.
    print("\n--- PHASE 1: Sampling player jerseys ---")
    sampled_crops = []
    sample_limit = min(sample_max_frames, len(frames))

    for frame_idx in range(0, sample_limit, sample_step):
        state = detector.process_frame(
            frames[frame_idx],
            frame_index=frame_idx,
            use_tracking=False,
        )
        for player in state.players.values():
            crop = clusterer.crop_torso(frames[frame_idx], player.bbox)
            if crop is not None and crop.size > 0:
                sampled_crops.append(crop)

    print(f"Collected {len(sampled_crops)} player torso crops.")
    if not clusterer.fit_gmm(sampled_crops):
        raise RuntimeError("Team clustering failed: not enough valid player crops.")

    t1_bgr = tuple(int(v) for v in clusterer.team_colors_bgr[0])
    t2_bgr = tuple(int(v) for v in clusterer.team_colors_bgr[1])

    # PHASE 2: run the current detector/tracker API on sampled frames.
    print("\n--- PHASE 2: YOLO detection, tracking and ball cleaning ---")
    processed_indices = list(range(0, len(frames), process_step))
    processed_frames = [frames[i] for i in processed_indices]

    detector.reset_tracker()
    frame_states = detector.process_frames(
        processed_frames,
        fps=fps,
        frame_stride=process_step,
        use_tracking=True,
    )

    # PHASE 3: team classification, possession and annotation.
    print("\n--- PHASE 3: Team classification and possession ---")
    output_video.parent.mkdir(parents=True, exist_ok=True)
    output_fps = max(1.0, fps / process_step)
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        output_fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {output_video}")

    possession_seconds = {0: 0.0, 1: 0.0}
    uncontrolled_seconds = 0.0
    frame_interval_seconds = process_step / fps
    start_time = time.time()

    try:
        for count, (frame_idx, state) in enumerate(
            zip(processed_indices, frame_states), start=1
        ):
            frame = frames[frame_idx]
            poss_info = possession_tracker.get_possession(
                frame, state, clusterer
            )
            annotated = frame.copy()

            # Draw referees.
            for referee in state.referees.values():
                b = referee.bbox
                cv2.rectangle(annotated, (b.x1, b.y1), (b.x2, b.y2),
                              (255, 0, 255), 2)
                cv2.putText(annotated, "REFEREE", (b.x1, max(15, b.y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)

            possessor_id = poss_info.player_id if poss_info is not None else None

            # Draw players with their predicted team.
            for player_id, player in state.players.items():
                b = player.bbox
                torso = clusterer.crop_torso(frame, b)
                team_id, team_conf, team_color = clusterer.predict_team(
                    torso, track_id=player.id
                )

                if team_id == -1:
                    cv2.rectangle(annotated, (b.x1, b.y1), (b.x2, b.y2),
                                  (255, 0, 255), 2)
                    cv2.putText(annotated, "REFEREE", (b.x1, max(15, b.y1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
                    continue

                if poss_info is not None and player_id == possessor_id:
                    team_id = poss_info.team_id
                    team_conf = poss_info.confidence
                    team_color = poss_info.team_color_bgr

                label = (
                    clusterer.team_names[team_id]
                    if 0 <= team_id < len(clusterer.team_names)
                    else f"Team {team_id + 1}"
                )
                thickness = 4 if player_id == possessor_id else 2
                cv2.rectangle(annotated, (b.x1, b.y1), (b.x2, b.y2),
                              team_color, thickness)
                cv2.putText(annotated, f"{label} {team_conf:.2f}",
                            (b.x1, max(15, b.y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, team_color, 1)

            # Draw cleaned ball.
            if state.ball is not None:
                bb = state.ball.bbox
                cv2.rectangle(annotated, (bb.x1, bb.y1), (bb.x2, bb.y2),
                              (0, 255, 0), 2)
                cv2.putText(annotated, "BALL", (bb.x1, max(15, bb.y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

            # Accumulate controlled possession time only for the two teams.
            if poss_info is not None and poss_info.team_id in (0, 1):
                possession_seconds[poss_info.team_id] += frame_interval_seconds
                pb = poss_info.player_obj.bbox
                team_col = poss_info.team_color_bgr
                cv2.rectangle(annotated, (pb.x1, pb.y1), (pb.x2, pb.y2),
                              team_col, 4)
                if state.ball is not None:
                    cv2.line(annotated, state.ball.bbox.center,
                             pb.bottom_center, team_col, 2)
            else:
                uncontrolled_seconds += frame_interval_seconds

            controlled = possession_seconds[0] + possession_seconds[1]
            pct_t1 = possession_seconds[0] / controlled * 100.0 if controlled else 0.0
            pct_t2 = possession_seconds[1] / controlled * 100.0 if controlled else 0.0

            draw_broadcast_scoreboard(
                annotated,
                clusterer.team_names[0],
                clusterer.team_names[1],
                t1_bgr,
                t2_bgr,
                pct_t1,
                pct_t2,
                uncontrolled_seconds,
                poss_info,
            )
            writer.write(annotated)

            if count % 30 == 0:
                elapsed = time.time() - start_time
                print(f"Processed {count}/{len(frame_states)} sampled frames "
                      f"({count / max(elapsed, 1e-6):.1f} FPS)")

    finally:
        writer.release()

    elapsed = time.time() - start_time
    controlled = possession_seconds[0] + possession_seconds[1]
    pct_t1 = possession_seconds[0] / controlled * 100.0 if controlled else 0.0
    pct_t2 = possession_seconds[1] / controlled * 100.0 if controlled else 0.0

    print("\n" + "=" * 58)
    print("PIPELINE COMPLETED")
    print("=" * 58)
    print(f"Processed frames : {len(frame_states)}")
    print(f"Elapsed time     : {elapsed:.2f}s")
    print(f"Team 1 possession: {possession_seconds[0]:.2f}s ({pct_t1:.1f}%)")
    print(f"Team 2 possession: {possession_seconds[1]:.2f}s ({pct_t2:.1f}%)")
    print(f"No control       : {uncontrolled_seconds:.2f}s")
    print(f"Output           : {output_video}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Football detection, team clustering and possession pipeline"
    )
    parser.add_argument("--video", type=str, default=None,
                        help="Input video path; relative paths are resolved from Test Data")
    parser.add_argument("--output", type=str, default=None,
                        help="Output video path")
    parser.add_argument("--sample-frames", type=int, default=SAMPLE_MAX_FRAMES)
    parser.add_argument("--step", type=int, default=SAMPLE_FRAME_STEP,
                        help="Frame interval used to sample jerseys for team clustering")
    parser.add_argument("--process-step", type=int, default=3,
                        help="Process every Nth video frame")
    parser.add_argument("--dist-threshold", type=float,
                        default=POSSESSION_DIST_THRESHOLD)
    args = parser.parse_args()

    if args.video:
        video_path = Path(args.video)
        if not video_path.is_absolute():
            video_path = INPUT_VIDEO_PATH.parent / video_path
    else:
        video_path = Path(INPUT_VIDEO_PATH)

    output_path = (
        Path(args.output)
        if args.output
        else video_path.parent / f"{video_path.stem}_possession_output.mp4"
    )

    run_pipeline(
        input_video=video_path,
        output_video=output_path,
        sample_max_frames=args.sample_frames,
        sample_step=args.step,
        process_step=args.process_step,
        dist_threshold=args.dist_threshold,
    )


if __name__ == "__main__":
    main()
