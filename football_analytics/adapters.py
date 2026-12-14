"""
Adapters bridging Member 1's `src/` pipeline outputs and Member 3's optional
2D pitch calibration into Member 4's `FrameTrackingRecord` contract.

Verified against Pitch-Vision's actual `src/`:
- `src.detector.FrameState` (frame_index, players, referees, ball, all_objects)
- `src.detector.DetectedObject` (id, class_id, class_name, confidence, bbox)
- `src.team_clusterer.TeamClusterer` (crop_torso, predict_team, team_names, team_colors_bgr)
- `src.possession_tracker.PossessionInfo` (player_id, distance, team_id, team_name, confidence, team_color_bgr, player_obj)
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple
import numpy as np

from football_analytics.schemas import (
    BallTrackState,
    FrameTrackingRecord,
    PlayerTrackState,
    PossessionSnapshot,
)


def _extract_bbox_tuple(bbox: Any) -> Tuple[float, float, float, float]:
    return (float(bbox.x1), float(bbox.y1), float(bbox.x2), float(bbox.y2))


def _sanitize_metric_pair(
    coords: Optional[Tuple[float, float]],
) -> Tuple[Optional[float], Optional[float]]:
    """Return finite float (x, y) pitch coordinates or (None, None)."""
    if coords is None or len(coords) < 2:
        return (None, None)
    x, y = float(coords[0]), float(coords[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        return (None, None)
    return (x, y)


def _project_point_homography(
    point_px: Tuple[float, float],
    homography: Optional[np.ndarray],
) -> Tuple[Optional[float], Optional[float]]:
    """Project a 2D pixel coordinate to metric pitch coordinates using a 3x3 homography."""
    if homography is None:
        return (None, None)
    H = np.asarray(homography, dtype=np.float64)
    if H.shape != (3, 3) or not np.isfinite(H).all():
        return (None, None)
    vec = np.array([point_px[0], point_px[1], 1.0], dtype=np.float64)
    proj = H @ vec
    if not np.isfinite(proj).all() or abs(proj[2]) < 1e-9:
        return (None, None)
    return (float(proj[0] / proj[2]), float(proj[1] / proj[2]))


def _infer_role(obj: Any, team_id: int) -> str:
    cls_name = str(getattr(obj, "class_name", "")).strip().lower()
    cls_id = getattr(obj, "class_id", None)
    # Trust explicit model class names before numeric IDs because different
    # YOLO checkpoints use different class index orderings.
    if "ref" in cls_name:
        return "referee"
    if "goalkeeper" in cls_name or cls_name == "gk":
        return "goalkeeper"
    if "player" in cls_name:
        return "player"
    if cls_id == 2:
        return "referee"
    if cls_id == 3:
        return "goalkeeper"
    return "player"


def frame_state_to_tracking_record(
    frame: Optional[np.ndarray],
    frame_state: Any,
    clusterer: Any,
    possession_info: Any = None,
    *,
    match_id: str = "match_001",
    frame_id: Optional[int] = None,
    fps: float = 25.0,
    homography: Optional[np.ndarray] = None,
    pitch_coords_by_track: Optional[Dict[int, Tuple[float, float]]] = None,
    ball_pitch_coords: Optional[Tuple[float, float]] = None,
    calibration_confidence: Optional[float] = None,
    scene_cut: bool = False,
) -> FrameTrackingRecord:
    """
    Convert Member 1's live `FrameState` + `TeamClusterer` + `PossessionInfo`
    into a Member 4 `FrameTrackingRecord`.

    Supports Member 3's pitch calibration in two ways:
    1. Pass a 3x3 `homography` matrix (pixel -> meters), OR
    2. Pass pre-mapped `pitch_coords_by_track` and `ball_pitch_coords`.
    If neither is supplied, Member 4 operates in `pixel_fallback` mode seamlessly.
    """
    resolved_frame_id = (
        int(frame_id)
        if frame_id is not None
        else int(getattr(frame_state, "frame_index", 0))
    )
    timestamp = float(resolved_frame_id) / float(fps) if fps > 0 else 0.0
    frame_h, frame_w = (
        (int(frame.shape[0]), int(frame.shape[1])) if frame is not None else (None, None)
    )

    players_out: Dict[int, PlayerTrackState] = {}

    # 1. Players & goalkeepers from FrameState.players (Dict[int, DetectedObject])
    raw_players = getattr(frame_state, "players", {}) or {}
    for pid, obj in raw_players.items():
        track_id = int(getattr(obj, "id", pid))
        bbox = obj.bbox
        foot_px = (float(bbox.bottom_center[0]), float(bbox.bottom_center[1]))
        det_conf = float(getattr(obj, "confidence", getattr(obj, "conf", 1.0)))

        team_id = -1
        if frame is not None and clusterer is not None and getattr(clusterer, "is_fitted", False):
            torso = clusterer.crop_torso(frame, bbox)
            pred_team, _, _ = clusterer.predict_team(torso, track_id=track_id)
            team_id = int(pred_team)

        role = _infer_role(obj, team_id)
        if role == "referee":
            team_id = -1
        # A fitted clusterer explicitly rejects referee-like shirts with -1;
        # an unfitted/missing clusterer only means the team is unknown.
        elif team_id == -1 and frame is not None and clusterer is not None and getattr(clusterer, "is_fitted", False) and role != "goalkeeper":
            role = "referee"

        if pitch_coords_by_track and track_id in pitch_coords_by_track:
            px, py = _sanitize_metric_pair(pitch_coords_by_track[track_id])
        else:
            px, py = _project_point_homography(foot_px, homography)

        players_out[track_id] = PlayerTrackState(
            track_id=track_id,
            team_id=team_id,
            role=role,
            bbox=_extract_bbox_tuple(bbox),
            confidence=det_conf,
            foot_px=foot_px,
            pitch_x=px,
            pitch_y=py,
            calibration_confidence=calibration_confidence,
        )

    # 2. YOLO-detected referees from FrameState.referees (always team_id == -1)
    raw_refs = getattr(frame_state, "referees", None)
    if isinstance(raw_refs, dict):
        for rid, obj in raw_refs.items():
            track_id = int(getattr(obj, "id", rid))
            if track_id in players_out:
                continue
            bbox = obj.bbox
            foot_px = (float(bbox.bottom_center[0]), float(bbox.bottom_center[1]))
            det_conf = float(getattr(obj, "confidence", getattr(obj, "conf", 1.0)))
            px, py = (
                _sanitize_metric_pair(pitch_coords_by_track[track_id])
                if (pitch_coords_by_track and track_id in pitch_coords_by_track)
                else _project_point_homography(foot_px, homography)
            )
            players_out[track_id] = PlayerTrackState(
                track_id=track_id,
                team_id=-1,
                role="referee",
                bbox=_extract_bbox_tuple(bbox),
                confidence=det_conf,
                foot_px=foot_px,
                pitch_x=px,
                pitch_y=py,
                calibration_confidence=calibration_confidence,
            )

    # 3. Ball
    ball_out: Optional[BallTrackState] = None
    raw_ball = getattr(frame_state, "ball", None)
    if raw_ball is not None:
        bb = raw_ball.bbox
        center_px = (float(bb.center[0]), float(bb.center[1]))
        ball_conf = float(getattr(raw_ball, "confidence", getattr(raw_ball, "conf", 1.0)))
        if ball_pitch_coords is not None:
            bpx, bpy = _sanitize_metric_pair(ball_pitch_coords)
        else:
            bpx, bpy = _project_point_homography(center_px, homography)
        ball_out = BallTrackState(
            bbox=_extract_bbox_tuple(bb),
            confidence=ball_conf,
            center_px=center_px,
            pitch_x=bpx,
            pitch_y=bpy,
            calibration_confidence=calibration_confidence,
        )

    # 4. Possession snapshot from Member 1's PossessionInfo
    poss_out: Optional[PossessionSnapshot] = None
    if possession_info is not None:
        poss_out = PossessionSnapshot(
            player_id=int(possession_info.player_id),
            team_id=int(possession_info.team_id),
            team_name=str(possession_info.team_name),
            distance_px=float(possession_info.distance),
            confidence=float(possession_info.confidence),
        )
        # Keep possessor's team_id consistent with confirmed possession
        if poss_out.team_id >= 0 and poss_out.player_id in players_out:
            players_out[poss_out.player_id].team_id = poss_out.team_id
            if players_out[poss_out.player_id].role == "referee":
                players_out[poss_out.player_id].role = "player"

    return FrameTrackingRecord(
        match_id=match_id,
        frame_id=resolved_frame_id,
        timestamp=timestamp,
        fps=fps,
        players=players_out,
        ball=ball_out,
        possession=poss_out,
        calibration_confidence=calibration_confidence,
        scene_cut=scene_cut,
        frame_width=frame_w,
        frame_height=frame_h,
    )
