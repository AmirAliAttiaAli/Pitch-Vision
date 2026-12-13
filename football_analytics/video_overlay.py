"""
Broadcast Video Overlay Renderer for Member 4 (Passes & Experimental Offside).

Draws a clean broadcast-style HUD on top of match footage showing:
- Player/referee/ball bounding boxes
- Live pass arrows (completed, progressive, interception) during and right after passes
- Top scoreboard banner with Team A / Team B completed & progressive pass counters
- Experimental offside alert badge at pass-release frames
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from football_analytics.schemas import FrameTrackingRecord, OffsideEvent, PassEvent


def _team_color_bgr(team_id: int) -> Tuple[int, int, int]:
    if team_id == 0:
        return (235, 99, 37)  # Blue-ish BGR
    if team_id == 1:
        return (38, 38, 220)  # Red-ish BGR
    return (255, 0, 255)      # Magenta for referee


def render_annotated_event_video(
    video_path: Path,
    records: Sequence[FrameTrackingRecord],
    pass_events: Sequence[PassEvent],
    offside_events: Sequence[OffsideEvent],
    output_video_path: Path,
    *,
    process_step: int = 3,
    pass_highlight_frames: int = 25,
    offside_highlight_frames: int = 30,
) -> Path:
    """
    Overlay Member 4 pass arrows, pass counters, and experimental offside alerts
    onto the source broadcast video.
    """
    if process_step < 1:
        raise ValueError("process_step must be positive.")
    if video_path.resolve() == output_video_path.resolve():
        raise ValueError("Output video must differ from the input video.")
    if not records:
        raise ValueError("Rendering requires tracking records.")
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video for rendering: {video_path}")

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
    fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0) else 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_fps = max(1.0, fps / max(1, process_step))

    use_imageio = False
    try:
        import imageio  # type: ignore

        writer = imageio.get_writer(
            str(output_video_path),
            fps=out_fps,
            codec="libx264",
            macro_block_size=1,
        )
        use_imageio = True
    except Exception:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_video_path), fourcc, out_fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open video writer: {output_video_path}")

    rec_by_frame: Dict[int, FrameTrackingRecord] = {r.frame_id: r for r in records}
    frames_written = 0

    try:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx not in rec_by_frame:
                frame_idx += 1
                continue

            rec = rec_by_frame[frame_idx]
            annotated = frame.copy()

            # 1. Draw players & referees
            poss_pid = rec.possession.player_id if rec.possession else None
            for pid, p in rec.players.items():
                x1, y1, x2, y2 = (int(v) for v in p.bbox)
                col = _team_color_bgr(p.team_id)
                thick = 3 if pid == poss_pid else 2
                cv2.rectangle(annotated, (x1, y1), (x2, y2), col, thick)
                lbl = "REF" if p.role == "referee" else f"#{pid}"
                cv2.putText(
                    annotated,
                    lbl,
                    (x1, max(16, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    col,
                    1,
                )

            # 2. Draw ball
            if rec.ball is not None:
                bx1, by1, bx2, by2 = (int(v) for v in rec.ball.bbox)
                cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0, 255, 0), 2)

            # 3. Draw active or recently completed pass arrows
            active_passes = [
                ev
                for ev in pass_events
                if ev.start_frame <= frame_idx <= ev.end_frame + pass_highlight_frames
            ]
            for ev in active_passes:
                p_start = None
                p_end = None
                if ev.actor_track_id in rec.players:
                    p_start = tuple(int(v) for v in rec.players[ev.actor_track_id].foot_px)
                elif ev.coordinate_mode == "pixel_fallback":
                    p_start = (int(ev.start_pos[0]), int(ev.start_pos[1]))
                if ev.receiver_track_id is not None and ev.receiver_track_id in rec.players:
                    p_end = tuple(int(v) for v in rec.players[ev.receiver_track_id].foot_px)
                elif ev.coordinate_mode == "pixel_fallback":
                    p_end = (int(ev.end_pos[0]), int(ev.end_pos[1]))

                if p_start and p_end:
                    arrow_col = (0, 215, 255) if ev.is_progressive else _team_color_bgr(ev.team_id)
                    if ev.outcome == "interception":
                        arrow_col = (0, 140, 255)
                    cv2.arrowedLine(annotated, p_start, p_end, arrow_col, 3, tipLength=0.18)
                    mid = ((p_start[0] + p_end[0]) // 2, (p_start[1] + p_end[1]) // 2 - 8)
                    tag = f"{ev.pass_length_class.upper()} {'PROG ' if ev.is_progressive else ''}{ev.outcome.upper()}"
                    cv2.putText(annotated, tag, mid, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)

            # 4. Draw experimental offside alert on pass-release window
            active_offside = [
                ov
                for ov in offside_events
                if ov.frame_id <= frame_idx <= ov.frame_id + offside_highlight_frames
            ]
            if active_offside:
                ov = active_offside[-1]
                badge_col = (
                    (0, 0, 230)
                    if ov.decision == "offside"
                    else ((0, 180, 255) if ov.decision == "ambiguous_uncertain" else (40, 180, 40))
                )
                # A pitch-space line needs inverse calibration to project onto video.
                # A vertical line through the defender would misrepresent perspective.

                txt = f"OFFSIDE EST (NON-VAR): {ov.decision.upper()} (conf {ov.confidence:.2f})"
                (txt_w, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
                box_x2 = min(width - 10, max(470, 40 + txt_w))
                box_y1 = max(10, height - 62)
                box_y2 = max(box_y1 + 24, height - 18)
                cv2.rectangle(annotated, (20, box_y1), (box_x2, box_y2), (20, 20, 20), -1)
                cv2.rectangle(annotated, (20, box_y1), (box_x2, box_y2), badge_col, 2)
                cv2.putText(
                    annotated,
                    txt,
                    (30, box_y2 - 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 255, 255),
                    1,
                )

            # 5. Top broadcast pass-counter HUD
            t0_comp = sum(1 for e in pass_events if e.end_frame <= frame_idx and e.team_id == 0 and e.outcome == "completed")
            t1_comp = sum(1 for e in pass_events if e.end_frame <= frame_idx and e.team_id == 1 and e.outcome == "completed")
            t0_prog = sum(1 for e in pass_events if e.end_frame <= frame_idx and e.team_id == 0 and e.is_progressive)
            t1_prog = sum(1 for e in pass_events if e.end_frame <= frame_idx and e.team_id == 1 and e.is_progressive)

            bar_w = min(760, max(10, width - 40))
            x1 = (width - bar_w) // 2
            overlay = annotated.copy()
            cv2.rectangle(overlay, (x1, 14), (x1 + bar_w, 58), (18, 18, 18), -1)
            cv2.addWeighted(overlay, 0.82, annotated, 0.18, 0, annotated)
            cv2.rectangle(annotated, (x1, 14), (x1 + bar_w, 58), (90, 90, 90), 1)
            hud = (
                f"TEAM A PASSES: {t0_comp} (Prog {t0_prog})   |   "
                f"TEAM B PASSES: {t1_comp} (Prog {t1_prog})"
            )
            cv2.putText(
                annotated,
                hud,
                (x1 + 24, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

            if use_imageio:
                writer.append_data(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
            else:
                writer.write(annotated)

            frames_written += 1
            frame_idx += 1
    finally:
        cap.release()
        if use_imageio:
            writer.close()
        else:
            writer.release()

    if frames_written == 0:
        raise ValueError("No video frames matched the supplied tracking record frame_ids.")

    return output_video_path
