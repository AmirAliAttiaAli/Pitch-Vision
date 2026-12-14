"""Drawing helpers for the live 2D player-position pitch inset."""

from __future__ import annotations

from typing import Mapping, Sequence

import cv2
import numpy as np


PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0


def draw_player_positions_map(
    frame: np.ndarray,
    players: Sequence[Mapping[str, object]],
    *,
    calibrated: bool,
    calibration_confidence: float,
    pitch_length_m: float = PITCH_LENGTH_M,
    pitch_width_m: float = PITCH_WIDTH_M,
) -> None:
    """Draw a top-down pitch and current projected player positions.

    Player records require ``team_id``, ``pitch_x``, ``pitch_y`` and ``color``.
    Coordinates outside the pitch are ignored rather than clipped to an edge.
    """

    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be a BGR image.")

    frame_h, frame_w = frame.shape[:2]
    panel_w = min(390, max(260, frame_w // 3))
    panel_h = int(panel_w * 0.70) + 42
    margin = 18
    x0 = max(8, frame_w - panel_w - margin)
    y0 = max(8, frame_h - panel_h - margin)

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (12, 18, 20), -1)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), (210, 210, 210), 1)

    title = "PLAYER POSITIONS | 2D PITCH"
    cv2.putText(frame, title, (x0 + 12, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)

    pitch_x0 = x0 + 12
    pitch_y0 = y0 + 34
    pitch_w = panel_w - 24
    pitch_h = int(pitch_w * pitch_width_m / pitch_length_m)
    pitch_y0 += max(0, (panel_h - 38 - pitch_h) // 2)
    pitch_x1 = pitch_x0 + pitch_w
    pitch_y1 = pitch_y0 + pitch_h

    green = (52, 105, 58)
    white = (225, 235, 225)
    cv2.rectangle(frame, (pitch_x0, pitch_y0), (pitch_x1, pitch_y1), green, -1)
    cv2.rectangle(frame, (pitch_x0, pitch_y0), (pitch_x1, pitch_y1), white, 1)
    mid_x = (pitch_x0 + pitch_x1) // 2
    cv2.line(frame, (mid_x, pitch_y0), (mid_x, pitch_y1), white, 1)
    center = (mid_x, (pitch_y0 + pitch_y1) // 2)
    cv2.circle(frame, center, max(8, int(pitch_h * 0.135)), white, 1)

    # Penalty and goal areas, drawn to scale relative to pitch dimensions.
    penalty_depth = int(pitch_w * 16.5 / pitch_length_m)
    penalty_half_h = int(pitch_h * 40.32 / pitch_width_m / 2)
    goal_depth = int(pitch_w * 5.5 / pitch_length_m)
    goal_half_h = int(pitch_h * 18.32 / pitch_width_m / 2)
    cy = (pitch_y0 + pitch_y1) // 2
    cv2.rectangle(frame, (pitch_x0, cy - penalty_half_h), (pitch_x0 + penalty_depth, cy + penalty_half_h), white, 1)
    cv2.rectangle(frame, (pitch_x1 - penalty_depth, cy - penalty_half_h), (pitch_x1, cy + penalty_half_h), white, 1)
    cv2.rectangle(frame, (pitch_x0, cy - goal_half_h), (pitch_x0 + goal_depth, cy + goal_half_h), white, 1)
    cv2.rectangle(frame, (pitch_x1 - goal_depth, cy - goal_half_h), (pitch_x1, cy + goal_half_h), white, 1)

    valid_count = 0
    for player in players:
        try:
            team_id = int(player["team_id"])
            px = float(player["pitch_x"])
            py = float(player["pitch_y"])
            color = tuple(int(v) for v in player["color"])
        except (KeyError, TypeError, ValueError):
            continue
        if team_id not in (0, 1) or not np.isfinite([px, py]).all():
            continue
        if not (0.0 <= px <= pitch_length_m and 0.0 <= py <= pitch_width_m):
            continue
        dot_x = int(round(pitch_x0 + px / pitch_length_m * pitch_w))
        dot_y = int(round(pitch_y0 + py / pitch_width_m * pitch_h))
        cv2.circle(frame, (dot_x, dot_y), 6, (15, 15, 15), -1, cv2.LINE_AA)
        cv2.circle(frame, (dot_x, dot_y), 4, color, -1, cv2.LINE_AA)
        valid_count += 1

    if calibrated and valid_count:
        status = f"{valid_count} players | calibration {calibration_confidence:.2f}"
        status_color = (225, 235, 225)
    else:
        status = "CALIBRATING - positions unavailable"
        status_color = (80, 210, 255)
    cv2.putText(
        frame,
        status,
        (x0 + 12, y0 + panel_h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        status_color,
        1,
        cv2.LINE_AA,
    )
