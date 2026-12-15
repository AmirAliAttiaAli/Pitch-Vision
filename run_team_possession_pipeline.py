"""Football detection, team classification, possession, and optional spatial analytics.

Pitch calibration is intentionally independent of the existing detector. When
provided, ``pitch_keypoint_provider`` must return matching image-space and
metric-pitch-space keypoints for each processed frame. Without that provider,
spatial records are still written when requested, but pitch coordinates remain
null and calibration confidence remains zero.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Optional, Tuple

import cv2
import imageio
import numpy as np

from src.config import (
    INPUT_VIDEO_PATH,
    MODEL_PATH,
    OUTPUT_VIDEO_PATH,
    POSSESSION_DIST_THRESHOLD,
    SAMPLE_FRAME_STEP,
    SAMPLE_MAX_FRAMES,
)
from src.detector import FootballDetector
from src.pitch_calibration import CalibrationConfig, PitchCalibrator
from src.pitch_keypoint_detector import (
    DEFAULT_PITCH_MODEL_PATH,
    PitchKeypointDetector,
)
from src.pitch_visualization import draw_player_positions_map
from src.possession_tracker import PossessionInfo, PossessionTracker
from src.spatial_analytics import (
    DEFAULT_FORMATION_WINDOW_FRAMES,
    PlayerObservation,
    generate_occupancy_heatmap,
    infer_formations,
)
from src.team_clusterer import TeamClusterer


PitchKeypointProvider = Callable[
    [np.ndarray, int],
    Optional[Tuple[np.ndarray, np.ndarray]],
]


def _get_player_role(player: object) -> Optional[str]:
    """Return a string role label when the detector exposes one."""

    for attribute in ("role", "class_name", "class_label", "label"):
        value = getattr(player, attribute, None)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    return None


def draw_broadcast_scoreboard(
    frame: np.ndarray,
    team1_name: str,
    team2_name: str,
    t1_bgr: Tuple[int, int, int],
    t2_bgr: Tuple[int, int, int],
    pct_t1: Optional[float],
    pct_t2: Optional[float],
    uncontrolled_seconds: float = 0.0,
    poss_info: Optional[PossessionInfo] = None,
) -> None:
    """Draw a broadcast-style possession scoreboard at the top of a frame."""

    _, width = frame.shape[:2]

    bar_width = min(820, width - 40)
    bar_height = 45
    x1, y1 = (width - bar_width) // 2, 15
    x2, y2 = x1 + bar_width, y1 + bar_height

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 80, 80), 1)

    # Team 1.
    t1_active = poss_info is not None and poss_info.team_id == 0
    cv2.rectangle(frame, (x1 + 8, y1 + 8), (x1 + 26, y2 - 8), t1_bgr, -1)
    t1_value = f"{pct_t1:.1f}%" if pct_t1 is not None else "N/A"
    t1_text = f"{team1_name.upper()[:12]}: {t1_value}"
    if t1_active:
        cv2.rectangle(frame, (x1 + 30, y1 + 4), (x1 + 255, y2 - 4), t1_bgr, 2)
        t1_text = f"> {t1_text}"
    cv2.putText(
        frame, t1_text, (x1 + 35, y1 + 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
    )

    # Divider and Team 2.
    divider1_x = x1 + 265
    cv2.line(
        frame, (divider1_x, y1 + 8), (divider1_x, y2 - 8),
        (100, 100, 100), 1,
    )
    t2_active = poss_info is not None and poss_info.team_id == 1
    t2_start_x = divider1_x + 15
    cv2.rectangle(
        frame, (t2_start_x, y1 + 8), (t2_start_x + 18, y2 - 8), t2_bgr, -1,
    )
    t2_value = f"{pct_t2:.1f}%" if pct_t2 is not None else "N/A"
    t2_text = f"{team2_name.upper()[:12]}: {t2_value}"
    if t2_active:
        cv2.rectangle(
            frame, (t2_start_x + 22, y1 + 4),
            (t2_start_x + 245, y2 - 4), t2_bgr, 2,
        )
        t2_text = f"> {t2_text}"
    cv2.putText(
        frame, t2_text, (t2_start_x + 26, y1 + 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
    )

    # Uncontrolled-ball indicator.
    divider2_x = t2_start_x + 255
    cv2.line(
        frame, (divider2_x, y1 + 8), (divider2_x, y2 - 8),
        (100, 100, 100), 1,
    )
    loose_text = f"NO CONTROL: {uncontrolled_seconds:.1f}s"
    cv2.putText(
        frame, loose_text, (divider2_x + 15, y1 + 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 180), 1,
    )


def run_pipeline(
    input_video: Path,
    output_video: Path,
    sample_max_frames: int = SAMPLE_MAX_FRAMES,
    sample_step: int = SAMPLE_FRAME_STEP,
    process_step: int = 3,
    dist_threshold: float = POSSESSION_DIST_THRESHOLD,
    pitch_keypoint_provider: Optional[PitchKeypointProvider] = None,
    analytics_output: Optional[Path] = None,
    pitch_calibration_config: Optional[CalibrationConfig] = None,
    pitch_model_path: Optional[Path] = DEFAULT_PITCH_MODEL_PATH,
    pitch_model_imgsz: int = 640,
    pitch_keypoint_confidence: float = 0.50,
    max_frames: Optional[int] = None,
) -> None:
    """Run the existing pipeline with optional pitch and spatial analytics.

    Args:
        input_video: Input video path.
        output_video: Annotated video output path.
        sample_max_frames: Number of initial frames used for team sampling.
        sample_step: Sampling interval during team-cluster fitting.
        process_step: Process every Nth video frame.
        dist_threshold: Existing pixel-distance possession threshold.
        pitch_keypoint_provider: Optional callback returning
            ``(image_points, pitch_points)`` for a frame. Both arrays must have
            matching N x 2 coordinates, with pitch points measured in metres.
        analytics_output: Optional JSONL path for per-frame spatial records.
        pitch_calibration_config: Optional calibration configuration.
        pitch_model_path: Path to the 32-point pitch model. Set to None to
            disable automatic pitch detection. A custom provider takes priority.
        pitch_model_imgsz: Inference image size for the pitch model.
        pitch_keypoint_confidence: Minimum per-keypoint confidence threshold.
    """

    if not input_video.exists():
        print(f"❌ Error: Input video not found at {input_video}")
        return
    if sample_step <= 0 or process_step <= 0:
        raise ValueError("sample_step and process_step must be positive integers.")
    if sample_max_frames <= 0:
        raise ValueError("sample_max_frames must be positive.")

    input_video = Path(input_video)
    output_video = Path(output_video)
    if analytics_output is not None:
        analytics_output = Path(analytics_output)

    # Prefer an explicitly supplied provider; otherwise load the local
    # pretrained pitch model when its weights are present.
    active_pitch_provider = pitch_keypoint_provider
    pitch_detector = None
    if active_pitch_provider is None and pitch_model_path is not None:
        pitch_model_path = Path(pitch_model_path)
        if pitch_model_path.is_file():
            pitch_detector = PitchKeypointDetector(
                model_path=pitch_model_path,
                imgsz=pitch_model_imgsz,
                keypoint_confidence=pitch_keypoint_confidence,
            )
            active_pitch_provider = pitch_detector
            print(f"⚽ Pitch keypoint model: {pitch_model_path}")
        else:
            print(f"ℹ️ Pitch-keypoint model not found: {pitch_model_path}")
            print("   Download it to enable pitch calibration and spatial projection.")

    print("==================================================")
    print(" ⚽ FOOTBALL POSSESSION & TEAM CLUSTERING PIPELINE")
    print("==================================================")
    print(f"📹 Input Video:   {input_video.name}")
    print(f"🤖 YOLO Model:    {MODEL_PATH}")
    print(f"⏩ Process Step:  Every {process_step} frames (Drop {process_step - 1} frames)")
    print(f"🎯 Dist Threshold: {dist_threshold} px")
    if analytics_output is not None and active_pitch_provider is None:
        print("ℹ️ Spatial output enabled, but pitch detection is disabled.")
        print("   Pitch coordinates will be null until the pitch model is installed.")

    # Existing Member 1 & 2 components.
    detector = FootballDetector(model_path=str(MODEL_PATH))
    clusterer = TeamClusterer(n_teams=2)
    possession_tracker = PossessionTracker(
        dist_threshold=dist_threshold,
        confirm_frames=2,
        switch_frames=2,
        release_frames=3,
    )

    # Member 3 components are independent of Member 1's detection pipeline.
    cal_config = pitch_calibration_config or CalibrationConfig(
        max_dropout_frames=8,
        smoothing_alpha=0.25,
    )
    pitch_calibrator = PitchCalibrator(config=cal_config)
    smoothed_pitch_pos: dict[str, tuple[float, float]] = {}
    spatial_observations: list[PlayerObservation] = []
    analytics_file = None
    provider_error_logged = False
    possession_diagnostic_counts: dict[str, int] = {}

    # ------------------------------------------------------------------
    # PHASE 1: Sample frames for team-cluster fitting.
    # ------------------------------------------------------------------
    print(
        f"\n--- PHASE 1: Sampling first {sample_max_frames} frames "
        f"(step = {sample_step}) ---"
    )
    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        print("❌ Error: Failed to open video file.")
        cap.release()
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    sampled_crops = []
    frame_index = 0
    while cap.isOpened() and frame_index < sample_max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_index % sample_step == 0:
            frame_state = detector.process_frame(
                frame, frame_index=frame_index, use_tracking=False, detect_ball=False,
            )
            for player in frame_state.players.values():
                crop = clusterer.crop_torso(frame, player.bbox)
                if crop.size > 0:
                    sampled_crops.append(crop)
            if (frame_index // sample_step) % 5 == 0:
                print(
                    f"   [Phase 1] Sampled frame {frame_index}/{sample_max_frames} "
                    f"({len(sampled_crops)} player crops)",
                    flush=True,
                )

        frame_index += 1

    cap.release()
    print(
        f"✅ Captured {len(sampled_crops)} player jersey crops "
        f"across first {frame_index} frames."
    )

    # Fit the existing two-team Gaussian Mixture Model.
    fit_success = clusterer.fit_gmm(sampled_crops)
    if not fit_success:
        print("❌ Error: Team clustering failed.")
        return

    detector.reset_tracker()
    t1_bgr = clusterer.team_colors_bgr[0]
    t2_bgr = clusterer.team_colors_bgr[1]

    # ------------------------------------------------------------------
    # PHASE 2: Run Member 2 batch detection/tracking + ball cleaning,
    # then render smooth 30 FPS output with possession & 2D pitch.
    # ------------------------------------------------------------------
    output_fps = max(1.0, fps)
    print(
        f"\n--- PHASE 2: Detecting, tracking & cleaning ball tracks ({total_frames} frames, "
        f"step={process_step}) ---",
        flush=True,
    )

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        print("❌ Error: Failed to reopen video file for processing.")
        cap.release()
        return

    sampled_indices = []
    sampled_frames = []
    idx = 0
    while cap.isOpened():
        if max_frames is not None and idx >= max_frames:
            break
        ret, frame = cap.read()
        if not ret:
            break
        if idx % process_step == 0:
            sampled_indices.append(idx)
            sampled_frames.append(frame)
        idx += 1
    cap.release()

    cleaned_states = detector.process_frames(
        sampled_frames,
        fps=fps,
        frame_stride=process_step,
        use_tracking=True,
    )
    states_by_frame = dict(zip(sampled_indices, cleaned_states))
    del sampled_frames

    print(
        f"--- PHASE 3: Possession, 2D pitch & rendering smooth output at {output_fps:.1f} FPS ---",
        flush=True,
    )
    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        print("❌ Error: Failed to reopen video file for rendering.")
        cap.release()
        return

    output_video.parent.mkdir(parents=True, exist_ok=True)
    use_imageio = False
    out_writer = None
    try:
        out_writer = imageio.get_writer(
            str(output_video),
            fps=output_fps,
            codec="libx264",
            macro_block_size=1,
        )
        use_imageio = True
    except Exception as error:
        print(f"ℹ️ imageio writer unavailable ({error}); using OpenCV writer.")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_writer = cv2.VideoWriter(
            str(output_video), fourcc, output_fps, (width, height),
        )
        if not out_writer.isOpened():
            cap.release()
            raise RuntimeError(f"Could not create output video: {output_video}")

    if analytics_output is not None:
        analytics_output.parent.mkdir(parents=True, exist_ok=True)
        analytics_file = analytics_output.open("w", encoding="utf-8")

    frame_index = 0
    processed_count = 0
    start_time = time.time()
    possession_seconds = {0: 0.0, 1: 0.0}
    uncontrolled_seconds = 0.0
    frame_interval_seconds = process_step / max(fps, 1.0)
    last_frame_state = None
    last_team_predictions: dict = {}
    last_poss_info = None
    last_correspondences = None
    last_calibration_confidence = 0.0

    try:
        while cap.isOpened():
            if max_frames is not None and frame_index >= max_frames:
                break
            ret, frame = cap.read()
            if not ret:
                break

            is_processed_frame = frame_index % process_step == 0
            if is_processed_frame:
                processed_count += 1

                # Calibrate independently. PitchCalibrator retains its last
                # valid transform through a bounded number of bad/missing frames
                # and invalidates it immediately when a scene cut is detected.
                correspondences = None
                if active_pitch_provider is not None:
                    try:
                        correspondences = active_pitch_provider(frame, frame_index)
                    except Exception as error:  # Keep the video pipeline running.
                        correspondences = None
                        if not provider_error_logged:
                            print(f"⚠️ Pitch-keypoint provider failed: {error}")
                            provider_error_logged = True

                    if correspondences is None:
                        pitch_calibration = pitch_calibrator.update(
                            None, None, frame=frame,
                        )
                    else:
                        image_points, pitch_points = correspondences
                        pitch_calibration = pitch_calibrator.update(
                            image_points, pitch_points, frame=frame,
                        )
                elif analytics_file is not None:
                    pitch_calibration = pitch_calibrator.update(
                        None, None, frame=frame,
                    )
                else:
                    pitch_calibration = pitch_calibrator.last_result

                calibration_confidence = float(
                    pitch_calibration.calibration_confidence
                )

                # Reuse Member 2's temporally stabilized detections & cleaned ball.
                frame_state = states_by_frame[frame_index]
                team_predictions = {}
                for player_id, player in frame_state.players.items():
                    torso_crop = clusterer.crop_torso(frame, player.bbox)
                    team_predictions[player_id] = clusterer.predict_team(
                        torso_crop,
                        track_id=player.id,
                    )

                poss_info = possession_tracker.get_possession(
                    frame,
                    frame_state,
                    clusterer,
                    team_predictions=team_predictions,
                )
                diagnostic_reason = str(
                    possession_tracker.last_diagnostics.get("reason", "unknown")
                )
                possession_diagnostic_counts[diagnostic_reason] = (
                    possession_diagnostic_counts.get(diagnostic_reason, 0) + 1
                )
                if processed_count % 30 == 0:
                    diagnostics = possession_tracker.last_diagnostics
                    nearest = diagnostics.get("nearest_player_distance")
                    nearest_text = f"{nearest:.1f}px" if nearest is not None else "N/A"
                    print(
                        "   [Possession] "
                        f"reason={diagnostics.get('reason')} | "
                        f"ball={diagnostics.get('ball_detected')} | "
                        f"players={diagnostics.get('players_detected')} | "
                        f"nearest={nearest_text} | "
                        f"within={diagnostics.get('players_within_threshold')} | "
                        f"eligible={diagnostics.get('eligible_candidates')} | "
                        f"referee_rejected={diagnostics.get('referee_rejections')} | "
                        f"candidate={diagnostics.get('candidate_player_id')} "
                        f"({diagnostics.get('candidate_frames')})"
                    )
                last_frame_state = frame_state
                last_team_predictions = team_predictions
                last_poss_info = poss_info
                last_correspondences = correspondences
                last_calibration_confidence = calibration_confidence

            if last_frame_state is not None:
                frame_state = last_frame_state
                team_predictions = last_team_predictions
                poss_info = last_poss_info
                correspondences = last_correspondences
                calibration_confidence = last_calibration_confidence
                frame_player_records = []
                annotated = frame.copy()

                # Pitch landmarks are intentionally not connected on the camera view.
                # Player positions are visualized on the separate top-down pitch inset.

                landmark_count = (
                    len(pitch_detector.last_detected_keypoints)
                    if pitch_detector is not None
                    else (len(correspondences[0]) if correspondences is not None else 0)
                )
                calibration_text = (
                    f"PITCH CALIBRATION: {calibration_confidence:.2f} "
                    f"| LANDMARKS: {landmark_count}"
                )
                cv2.putText(
                    annotated,
                    calibration_text,
                    (18, height - 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                # 1. Draw YOLO-detected referees (Magenta).
                for _, referee in frame_state.referees.items():
                    box = referee.bbox
                    cv2.rectangle(
                        annotated,
                        (box.x1, box.y1),
                        (box.x2, box.y2),
                        (255, 0, 255),
                        2,
                    )
                    cv2.putText(
                        annotated,
                        "REFEREE",
                        (box.x1, max(15, box.y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 0, 255),
                        1,
                    )

                # 2. Draw players and preserve existing team classification.
                possessor_id = poss_info.player_id if poss_info is not None else None
                frame_pitch_players = []

                for player_id, player in frame_state.players.items():
                    box = player.bbox
                    team_id, team_conf, team_color = team_predictions[player_id]

                    # TeamClusterer can reject a player as a referee.
                    if team_id == -1:
                        cv2.rectangle(
                            annotated,
                            (box.x1, box.y1),
                            (box.x2, box.y2),
                            (255, 0, 255),
                            2,
                        )
                        cv2.putText(
                            annotated,
                            "REFEREE",
                            (box.x1, max(15, box.y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (255, 0, 255),
                            1,
                        )
                        continue

                    # Keep the possession tracker authoritative for the
                    # possessor's team, as in the original runner.
                    if poss_info is not None and player_id == possessor_id:
                        team_id = poss_info.team_id
                        team_conf = poss_info.confidence
                        team_color = poss_info.team_color_bgr

                    # Optional Member 3 player projection and output record.
                    projected = pitch_calibrator.project_footpoint(
                        (box.x1, box.y1, box.x2, box.y2),
                    )
                    # Reject projections outside the real pitch instead of
                    # drawing misleading dots along the pitch boundary.
                    if projected is not None:
                        pitch_length = pitch_calibrator.config.pitch_length_m
                        pitch_width = pitch_calibrator.config.pitch_width_m
                        if not (
                            0.0 <= projected[0] <= pitch_length
                            and 0.0 <= projected[1] <= pitch_width
                        ):
                            projected = None

                    pitch_x = projected[0] if projected is not None else None
                    pitch_y = projected[1] if projected is not None else None
                    if projected is not None and team_id in (0, 1):
                        tid_key = str(player_id)
                        if is_processed_frame:
                            prev_xy = smoothed_pitch_pos.get(tid_key)
                            if prev_xy is not None:
                                alpha = 0.35
                                sx = alpha * float(pitch_x) + (1.0 - alpha) * prev_xy[0]
                                sy = alpha * float(pitch_y) + (1.0 - alpha) * prev_xy[1]
                            else:
                                sx, sy = float(pitch_x), float(pitch_y)
                            smoothed_pitch_pos[tid_key] = (sx, sy)
                        else:
                            sx, sy = smoothed_pitch_pos.get(tid_key, (float(pitch_x), float(pitch_y)))
                        pitch_x, pitch_y = sx, sy
                        frame_pitch_players.append({
                            "track_id": tid_key,
                            "team_id": int(team_id),
                            "pitch_x": float(pitch_x),
                            "pitch_y": float(pitch_y),
                            "color": tuple(int(channel) for channel in team_color),
                        })

                    player_record = {
                        "track_id": str(player_id),
                        "team_id": int(team_id),
                        "pitch_x": pitch_x,
                        "pitch_y": pitch_y,
                        "calibration_confidence": calibration_confidence,
                    }
                    frame_player_records.append(player_record)

                    if (
                        is_processed_frame
                        and analytics_file is not None
                        and projected is not None
                        and team_id in (0, 1)
                    ):
                        spatial_observations.append(
                            PlayerObservation(
                                frame_index=frame_index,
                                track_id=str(player_id),
                                team_id=int(team_id),
                                pitch_x=float(pitch_x),
                                pitch_y=float(pitch_y),
                                calibration_confidence=calibration_confidence,
                                role=_get_player_role(player),
                            )
                        )

                    label = (
                        clusterer.team_names[team_id]
                        if 0 <= team_id < len(clusterer.team_names)
                        else f"Team {team_id + 1}"
                    )
                    thickness = 4 if player_id == possessor_id else 2
                    cv2.rectangle(
                        annotated,
                        (box.x1, box.y1),
                        (box.x2, box.y2),
                        team_color,
                        thickness,
                    )
                    cv2.putText(
                        annotated,
                        f"{label} {team_conf:.2f}",
                        (box.x1, max(15, box.y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        team_color,
                        1,
                    )

                if frame_state.ball:
                    ball_proj = pitch_calibrator.project_footpoint(
                        (
                            frame_state.ball.bbox.x1,
                            frame_state.ball.bbox.y1,
                            frame_state.ball.bbox.x2,
                            frame_state.ball.bbox.y2,
                        )
                    )
                    if ball_proj is not None and (
                        0.0 <= ball_proj[0] <= pitch_calibrator.config.pitch_length_m
                        and 0.0 <= ball_proj[1] <= pitch_calibrator.config.pitch_width_m
                    ):
                        frame_pitch_players.append({
                            "track_id": "ball",
                            "team_id": -1,
                            "pitch_x": float(ball_proj[0]),
                            "pitch_y": float(ball_proj[1]),
                            "color": (0, 255, 0),
                        })

                if is_processed_frame and analytics_file is not None:
                    analytics_file.write(
                        json.dumps(
                            {
                                "frame_index": int(frame_index),
                                "calibration_confidence": calibration_confidence,
                                "players": frame_player_records,
                            },
                            allow_nan=False,
                        ) + "\n"
                    )

                # 3. Draw Ball (Green).
                if frame_state.ball:
                    ball_box = frame_state.ball.bbox
                    cv2.rectangle(
                        annotated,
                        (ball_box.x1, ball_box.y1),
                        (ball_box.x2, ball_box.y2),
                        (0, 255, 0),
                        2,
                    )
                    cv2.putText(
                        annotated,
                        "BALL",
                        (ball_box.x1, max(15, ball_box.y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 255, 0),
                        1,
                    )

                # 4. Highlight possessor and accumulate possession time.
                if poss_info is not None and poss_info.team_id in (0, 1):
                    if is_processed_frame:
                        possession_seconds[poss_info.team_id] += frame_interval_seconds
                    possessor_box = poss_info.player_obj.bbox
                    team_color = poss_info.team_color_bgr
                    cv2.rectangle(
                        annotated,
                        (possessor_box.x1, possessor_box.y1),
                        (possessor_box.x2, possessor_box.y2),
                        team_color,
                        4,
                    )
                    if frame_state.ball:
                        cv2.line(
                            annotated,
                            frame_state.ball.bbox.center,
                            possessor_box.bottom_center,
                            team_color,
                            2,
                        )
                elif is_processed_frame:
                    uncontrolled_seconds += frame_interval_seconds

                # 5. Update live possession percentages.
                controlled_seconds = possession_seconds[0] + possession_seconds[1]
                if controlled_seconds > 0:
                    current_pct_t1 = possession_seconds[0] / controlled_seconds * 100.0
                    current_pct_t2 = possession_seconds[1] / controlled_seconds * 100.0
                else:
                    current_pct_t1 = None
                    current_pct_t2 = None

                draw_player_positions_map(
                    annotated,
                    frame_pitch_players,
                    calibrated=pitch_calibrator.calibrated,
                    calibration_confidence=calibration_confidence,
                    pitch_length_m=pitch_calibrator.config.pitch_length_m,
                    pitch_width_m=pitch_calibrator.config.pitch_width_m,
                )

                draw_broadcast_scoreboard(
                    frame=annotated,
                    team1_name=clusterer.team_names[0],
                    team2_name=clusterer.team_names[1],
                    t1_bgr=t1_bgr,
                    t2_bgr=t2_bgr,
                    pct_t1=current_pct_t1,
                    pct_t2=current_pct_t2,
                    uncontrolled_seconds=uncontrolled_seconds,
                    poss_info=poss_info,
                )

                if use_imageio:
                    out_writer.append_data(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
                else:
                    out_writer.write(annotated)

            if frame_index > 0 and frame_index % 30 == 0:
                elapsed = time.time() - start_time
                processing_fps = frame_index / max(elapsed, 1e-9)
                print(
                    f"  -> Video frame {frame_index}/{total_frames} "
                    f"({processing_fps:.1f} FPS) | Elapsed: {elapsed:.1f}s"
                )

            frame_index += 1
    finally:
        cap.release()
        if out_writer is not None:
            if use_imageio:
                out_writer.close()
            else:
                out_writer.release()
        if analytics_file is not None:
            analytics_file.close()

    # Build the spatial summary after all observations have been collected.
    if analytics_output is not None:
        formations = infer_formations(
            spatial_observations,
            window_size_frames=DEFAULT_FORMATION_WINDOW_FRAMES,
            min_calibration_confidence=pitch_calibrator.config.min_confidence,
            pitch_length_m=pitch_calibrator.config.pitch_length_m,
            pitch_width_m=pitch_calibrator.config.pitch_width_m,
        )
        heatmap = generate_occupancy_heatmap(
            [(item.pitch_x, item.pitch_y) for item in spatial_observations],
            pitch_length_m=pitch_calibrator.config.pitch_length_m,
            pitch_width_m=pitch_calibrator.config.pitch_width_m,
        )
        summary_path = analytics_output.with_name(
            f"{analytics_output.stem}_summary.json"
        )
        with summary_path.open("w", encoding="utf-8") as summary_file:
            json.dump(
                {
                    "formation_results": [result.to_dict() for result in formations],
                    "occupancy_heatmap": heatmap.tolist(),
                    "calibrated_player_observations": len(spatial_observations),
                },
                summary_file,
                indent=2,
                allow_nan=False,
            )
        print(f"📍 Spatial records saved to: {analytics_output}")
        print(f"📊 Spatial summary saved to: {summary_path}")

    total_time = time.time() - start_time
    controlled_seconds = possession_seconds[0] + possession_seconds[1]
    if controlled_seconds > 0:
        final_pct_t1 = possession_seconds[0] / controlled_seconds * 100.0
        final_pct_t2 = possession_seconds[1] / controlled_seconds * 100.0
    else:
        final_pct_t1 = None
        final_pct_t2 = None

    print("\n==================================================")
    print(" ✅ PIPELINE COMPLETED SUCCESSFULLY!")
    print("==================================================")
    print(f"⏱ Total Time:        {total_time:.2f} seconds")
    print(f"📊 Processed Frames: {processed_count} (Every {process_step} frames)")
    print("📊 Time-Based Possession:")
    team1_pct_text = f"{final_pct_t1:.1f}%" if final_pct_t1 is not None else "N/A (no controlled time)"
    team2_pct_text = f"{final_pct_t2:.1f}%" if final_pct_t2 is not None else "N/A (no controlled time)"
    print(f"   - Team 1: {possession_seconds[0]:.2f} s ({team1_pct_text})")
    print(f"   - Team 2: {possession_seconds[1]:.2f} s ({team2_pct_text})")
    print(f"   - Uncontrolled / Loose: {uncontrolled_seconds:.2f} s")
    print(f"   - Controlled time denominator: {controlled_seconds:.2f} s")
    print("📋 Possession diagnostic reason counts:")
    for reason, count in sorted(
        possession_diagnostic_counts.items(), key=lambda item: (-item[1], item[0])
    ):
        print(f"   - {reason}: {count}")
    print(f"🎥 Output Saved To:   {output_video}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Football Team Clustering & Possession Tracker"
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Input video filename or path inside 'Test Data'",
    )
    parser.add_argument("--output", type=str, default=None, help="Output video path")
    parser.add_argument(
        "--sample-frames",
        type=int,
        default=SAMPLE_MAX_FRAMES,
        help="Number of initial frames to sample for clustering",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=SAMPLE_FRAME_STEP,
        help="Sampling frame step for Phase 1",
    )
    parser.add_argument(
        "--process-step",
        type=int,
        default=3,
        help="Process every Nth frame during Phase 2",
    )
    parser.add_argument(
        "--dist-threshold",
        type=float,
        default=POSSESSION_DIST_THRESHOLD,
        help="Max distance threshold for ball possession (px)",
    )
    parser.add_argument(
        "--analytics-output",
        type=str,
        default=None,
        help="Optional JSONL output path for per-frame spatial records",
    )
    parser.add_argument(
        "--pitch-model",
        type=str,
        default=str(DEFAULT_PITCH_MODEL_PATH),
        help="Path to the pretrained 32-keypoint pitch model",
    )
    parser.add_argument(
        "--no-pitch-detection",
        action="store_true",
        help="Disable automatic pitch-keypoint detection",
    )
    parser.add_argument(
        "--pitch-imgsz",
        type=int,
        default=640,
        help="Pitch-model inference image size (Roboflow tutorial uses 640)",
    )
    parser.add_argument(
        "--pitch-keypoint-conf",
        type=float,
        default=0.50,
        help="Minimum confidence for an individual pitch landmark (Roboflow threshold)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional limit on number of video frames to process (useful for fast CPU demos)",
    )

    args = parser.parse_args()

    if args.video is not None:
        video_path = Path(args.video)
        if not video_path.is_absolute() and not video_path.exists():
            video_path = INPUT_VIDEO_PATH.parent / video_path
    else:
        video_path = INPUT_VIDEO_PATH

    if args.output is not None:
        output_path = Path(args.output)
    else:
        output_path = video_path.parent / f"{video_path.stem}_possession_output.mp4"

    run_pipeline(
        input_video=video_path,
        output_video=output_path,
        sample_max_frames=args.sample_frames,
        sample_step=args.step,
        process_step=args.process_step,
        dist_threshold=args.dist_threshold,
        analytics_output=(Path(args.analytics_output) if args.analytics_output else None),
        pitch_model_path=(None if args.no_pitch_detection else Path(args.pitch_model)),
        pitch_model_imgsz=args.pitch_imgsz,
        pitch_keypoint_confidence=args.pitch_keypoint_conf,
        max_frames=args.max_frames,
    )
