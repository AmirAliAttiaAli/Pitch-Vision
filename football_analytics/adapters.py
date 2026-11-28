"""
Adapters bridging Member 1's `src/` pipeline outputs and Member 3's optional
2D pitch calibration into Member 4's `FrameTrackingRecord` contract.

Compatible with Pitch-Vision's:
- `src.detector.FrameState`, `DetectedObject`, `BBox`
- `src.team_clusterer.TeamClusterer`
- `src.possession_tracker.PossessionInfo`
"""

from __future__ import annotations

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


def _project_point_homography(
    point_px: Tuple[float, float],
    homography: Optional[np.ndarray],
) -> Tuple[Optional[float], Optional[float]]:
    """Project a 2D pixel coordinate to metric pitch coordinates using a 3x3 homography."""
    if homography is None:
        return (None, None)
    H = np.asarray(homography, dtype=np.float64)
    if H.shape != (3, 3):
        return (None, None)
    vec = np.array([point_px[0], point_px[1], 1.0], dtype=np.float64)
    proj = H @ vec
    if abs(proj[2]) < 1e-9:
        return (None, None)
    return (float(proj[0] / proj[2]), float(proj[1] / proj[2]))


def frame_state_to_tracking_record(
    frame: Optional[np.ndarray],
    frame_state: Any,
    clusterer: Any,
    possession_info: Any = None,
    *,
    match_id: str = "match_001",
    frame_id: int = 0,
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
    timestamp = float(frame_id) / float(fps) if fps > 0 else 0.0
    frame_h, frame_w = (
        (int(frame.shape[0]), int(frame.shape[1])) if frame is not None else (None, None)
    )

    players_out: Dict[int, PlayerTrackState] = {}

    # 1. Players from FrameState.players (Dict[int, DetectedObject])
    raw_players = getattr(frame_state, "players", {}) or {}
    for pid, obj in raw_players.items():
        track_id = int(getattr(obj, "id", pid))
        bbox = obj.bbox
        foot_px = (float(bbox.bottom_center[0]), float(bbox.bottom_center[1]))
        det_conf = float(getattr(obj, "conf", getattr(obj, "confidence", 1.0)))

        team_id = -1
        if frame is not None and clusterer is not None and getattr(clusterer, "is_fitted", False):
            torso = clusterer.crop_torso(frame, bbox)
            pred_team, _, _ = clusterer.predict_team(torso, track_id=track_id)
            team_id = int(pred_team)

        if pitch_coords_by_track and track_id in pitch_coords_by_track:
            px, py = pitch_coords_by_track[track_id]
        else:
            px, py = _project_point_homography(foot_px, homography)

        players_out[track_id] = PlayerTrackState(
            track_id=track_id,
            team_id=team_id,
            role="referee" if team_id == -1 else "player",
            bbox=_extract_bbox_tuple(bbox),
            confidence=det_conf,
            foot_px=foot_px,
            pitch_x=px,
            pitch_y=py,
            calibration_confidence=calibration_confidence,
        )

    # 2. Optional goalkeepers if FrameState exposes them separately
    raw_gks = getattr(frame_state, "goalkeepers", None)
    if isinstance(raw_gks, dict):
        for gk_id, obj in raw_gks.items():
            track_id = int(getattr(obj, "id", gk_id))
            if track_id in players_out:
                players_out[track_id].role = "goalkeeper"
                continue
            bbox = obj.bbox
            foot_px = (float(bbox.bottom_center[0]), float(bbox.bottom_center[1]))
            det_conf = float(getattr(obj, "conf", getattr(obj, "confidence", 1.0)))
            px, py = (
                pitch_coords_by_track[track_id]
                if (pitch_coords_by_track and track_id in pitch_coords_by_track)
                else _project_point_homography(foot_px, homography)
            )
            players_out[track_id] = PlayerTrackState(
                track_id=track_id,
                team_id=-1,
                role="goalkeeper",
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
        ball_conf = float(getattr(raw_ball, "conf", getattr(raw_ball, "confidence", 1.0)))
        if ball_pitch_coords is not None:
            bpx, bpy = float(ball_pitch_coords[0]), float(ball_pitch_coords[1])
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
        # Keep player's team_id consistent with confirmed possession
        if poss_out.player_id in players_out:
            players_out[poss_out.player_id].team_id = poss_out.team_id

    return FrameTrackingRecord(
        match_id=match_id,
        frame_id=frame_id,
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
