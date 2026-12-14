"""
Pass-Spotting Engine (Member 4).

Detects timestamped pass events from frame-level tracking, possession, and
(when available) calibrated 2D pitch coordinates.

Key capabilities:
- Ball-player spatial-temporal association & release-frame refinement
- Outcome classification: completed, interception, incomplete, contested
- Length classification: short (<15m), medium (15-30m), long (>30m)
- Progressive pass classification (moves ball meaningfully toward opponent goal)
- Scene-cut & occlusion handling with explicit uncertainty flags
- Optional fusion with a Temporal Sequence Model (TCN / BiLSTM)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from football_analytics.schemas import FrameTrackingRecord, PassEvent


@dataclass
class PassDetectorConfig:
    """Tunable physical and temporal thresholds for pass spotting."""

    # Pitch geometry defaults (standard FIFA pitch in meters)
    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0

    # Attacking direction per team_id: +1 means attacking toward +x, -1 toward -x
    attacking_direction_by_team: Dict[int, int] = field(
        default_factory=lambda: {0: 1, 1: -1}
    )

    # Spatial-temporal pass validity windows
    min_flight_frames: int = 2
    max_flight_seconds: float = 4.5
    min_pass_distance_m: float = 2.5
    min_pass_distance_px: float = 45.0
    max_pass_speed_mps: float = 42.0  # ~150 km/h upper physical bound
    max_pass_speed_px_per_sec: float = 1600.0  # reject false-positive ball teleports in pixel mode

    # Length classification thresholds (meters / pixel fallback)
    short_pass_max_m: float = 15.0
    medium_pass_max_m: float = 30.0
    short_pass_max_px: float = 180.0
    medium_pass_max_px: float = 360.0

    # Progressive pass thresholds (meters / pixel fallback)
    progressive_min_gain_m: float = 10.0
    progressive_min_ratio: float = 0.25  # 25% closer to opponent goal
    progressive_min_gain_px: float = 120.0

    # Contested situation threshold (opponent within this radius at reception)
    contested_radius_m: float = 2.2
    contested_radius_px: float = 35.0

    # Ball-release refinement: backtrack while ball is still within this radius of sender
    release_radius_m: float = 1.5
    release_radius_px: float = 55.0

    # Minimum ball speed to confirm intentional kick/pass during incomplete passes
    incomplete_min_speed_mps: float = 5.0
    incomplete_min_speed_px_per_sec: float = 180.0
    incomplete_free_flight_seconds: float = 0.7

    # Optional temporal model fusion weight (0.0 = pure rules, 0.5 = 50/50 blend)
    temporal_model_weight: float = 0.35


class PassDetector:
    """
    Hybrid rule-based + optional temporal-ML pass-spotting engine.

    Consumes a chronological sequence of `FrameTrackingRecord`s (produced by
    Member 1's pipeline via `frame_state_to_tracking_record`, optionally enriched
    with Member 3's 2D pitch coordinates) and emits timestamped `PassEvent`s.
    """

    def __init__(
        self,
        config: Optional[PassDetectorConfig] = None,
        temporal_scorer: Optional[object] = None,
    ):
        self.config = config or PassDetectorConfig()
        self.temporal_scorer = temporal_scorer

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_passes(
        self,
        records: Sequence[FrameTrackingRecord],
    ) -> List[PassEvent]:
        """Run pass spotting over a chronological sequence of tracking frames."""
        if len(records) < 3:
            return []
        for previous, current in zip(records, records[1:]):
            if current.match_id != previous.match_id:
                raise ValueError("Pass detection requires one match at a time.")
            if current.timestamp <= previous.timestamp or current.frame_id <= previous.frame_id:
                raise ValueError("Tracking frames and timestamps must be strictly increasing.")

        events: List[PassEvent] = []
        event_counter = 0

        # Track last confirmed possession segment
        last_poss_idx: Optional[int] = None
        last_poss_player: Optional[int] = None
        last_poss_team: Optional[int] = None

        n = len(records)
        i = 0
        while i < n:
            rec = records[i]

            # Scene cut invalidates in-flight continuity from before the cut,
            # while still allowing a fresh post-cut possession segment to start here.
            if rec.scene_cut:
                last_poss_idx = None
                last_poss_player = None
                last_poss_team = None

            poss = rec.possession
            if poss is not None and poss.team_id < 0:
                poss = None
            if poss is None:
                # Check if ball left previous possessor cleanly and was never received
                if (
                    last_poss_idx is not None
                    and last_poss_player is not None
                    and last_poss_team is not None
                ):
                    dt = rec.timestamp - records[last_poss_idx].timestamp
                    if dt >= self.config.max_flight_seconds:
                        inc_event = self._try_build_incomplete_pass(
                            records,
                            last_poss_idx,
                            i,
                            last_poss_player,
                            last_poss_team,
                            event_counter + 1,
                        )
                        if inc_event is not None:
                            events.append(inc_event)
                            event_counter += 1
                        last_poss_idx = None
                        last_poss_player = None
                        last_poss_team = None
                i += 1
                continue

            # Possession exists on frame i
            curr_player = poss.player_id
            curr_team = poss.team_id

            if last_poss_player is None:
                last_poss_idx = i
                last_poss_player = curr_player
                last_poss_team = curr_team
                i += 1
                continue

            if curr_player == last_poss_player:
                # Same player still holds the ball -> advance last holding index
                last_poss_idx = i
                last_poss_team = curr_team
                i += 1
                continue

            # Possession switched from last_poss_player -> curr_player!
            candidate = self._evaluate_transition(
                records=records,
                sender_last_idx=last_poss_idx,
                receiver_first_idx=i,
                sender_id=last_poss_player,
                sender_team=last_poss_team,
                receiver_id=curr_player,
                receiver_team=curr_team,
                event_seq=event_counter + 1,
            )
            if candidate is not None:
                events.append(candidate)
                event_counter += 1

            last_poss_idx = i
            last_poss_player = curr_player
            last_poss_team = curr_team
            i += 1

        # A clip may end before the timeout; preserve a visible unresolved flight.
        if last_poss_idx is not None and last_poss_player is not None and last_poss_team is not None and last_poss_idx < n - 1:
            candidate = self._try_build_incomplete_pass(
                records, last_poss_idx, n - 1, last_poss_player,
                last_poss_team, event_counter + 1,
            )
            if candidate is not None:
                events.append(candidate)
        return events

    # ------------------------------------------------------------------
    # Transition & Ball-Trajectory Analysis
    # ------------------------------------------------------------------

    def _evaluate_transition(
        self,
        records: Sequence[FrameTrackingRecord],
        sender_last_idx: int,
        receiver_first_idx: int,
        sender_id: int,
        sender_team: int,
        receiver_id: int,
        receiver_team: int,
        event_seq: int,
    ) -> Optional[PassEvent]:
        cfg = self.config

        # Ensure no scene cut occurred after sender's last frame through reception
        if any(records[k].scene_cut for k in range(sender_last_idx + 1, receiver_first_idx + 1)):
            return None

        release_idx = self._refine_release_index(records, sender_last_idx, receiver_first_idx, sender_id)
        start_rec = records[release_idx]
        end_rec = records[receiver_first_idx]

        flight_frames = end_rec.frame_id - start_rec.frame_id
        duration = max(end_rec.timestamp - start_rec.timestamp, 1.0 / max(start_rec.fps, 1.0))

        if flight_frames < cfg.min_flight_frames or duration > cfg.max_flight_seconds:
            return None

        # Determine coordinate mode (metric pitch if both endpoints have calibrated coords)
        start_pos_m, start_pos_px = self._get_event_position(start_rec, sender_id)
        end_pos_m, end_pos_px = self._get_event_position(end_rec, receiver_id)
        if start_pos_px is None or end_pos_px is None:
            return None

        use_metric = start_pos_m is not None and end_pos_m is not None
        dist_px = math.hypot(end_pos_px[0] - start_pos_px[0], end_pos_px[1] - start_pos_px[1])
        dist_m = (
            math.hypot(end_pos_m[0] - start_pos_m[0], end_pos_m[1] - start_pos_m[1])
            if use_metric
            else None
        )

        speed_px = dist_px / duration

        # Reject tiny jitters / immediate handoffs / ID-switch or ball-teleport artifacts
        if use_metric:
            assert dist_m is not None
            if dist_m < cfg.min_pass_distance_m:
                return None
            speed_mps = dist_m / duration
            if speed_mps > cfg.max_pass_speed_mps:
                return None
        else:
            max_px_speed = cfg.max_pass_speed_px_per_sec
            if start_rec.frame_width:
                max_px_speed = max(max_px_speed, 1.5 * float(start_rec.frame_width))
            if dist_px < cfg.min_pass_distance_px or speed_px > max_px_speed:
                return None
            speed_mps = None

        # Check ball visibility & trajectory straightness during flight
        ball_vis_ratio, trajectory_linearity = self._analyze_ball_flight(
            records, release_idx, receiver_first_idx, use_metric
        )

        # Determine outcome & contested flag
        uncertainty_flags: List[str] = []
        if not use_metric:
            uncertainty_flags.append("uncalibrated_pixel_fallback")
        if ball_vis_ratio < 0.5:
            uncertainty_flags.append("low_ball_visibility")
        if trajectory_linearity < 0.70 and ball_vis_ratio >= 0.4:
            uncertainty_flags.append("deflected_or_curved_trajectory")

        contested = self._is_contested_reception(end_rec, receiver_id, receiver_team, use_metric)
        if contested:
            uncertainty_flags.append("contested_reception")

        if sender_team == receiver_team:
            outcome = "contested" if (contested and ball_vis_ratio < 0.35) else "completed"
        else:
            outcome = "interception"

        # Pass length class & progressive pass check
        length_class = self._classify_pass_length(dist_m, dist_px, use_metric)
        start_pos = start_pos_m if use_metric else start_pos_px
        end_pos = end_pos_m if use_metric else end_pos_px
        is_progressive = self._is_progressive_pass(
            start_pos=start_pos,
            end_pos=end_pos,
            team_id=sender_team,
            use_metric=use_metric,
            frame_width=start_rec.frame_width,
        )

        # Rule-based confidence score in [0, 1]
        sender_conf = start_rec.possession.confidence if start_rec.possession else 0.7
        recv_conf = end_rec.possession.confidence if end_rec.possession else 0.7
        rule_conf = (
            0.35 * min(1.0, sender_conf)
            + 0.35 * min(1.0, recv_conf)
            + 0.20 * ball_vis_ratio
            + 0.10 * trajectory_linearity
        )
        if contested:
            rule_conf *= 0.88
        if not use_metric:
            rule_conf *= 0.92
        rule_conf = float(np.clip(rule_conf, 0.05, 0.99))

        # Optional temporal sequence model score fusion (TCN / BiLSTM)
        temporal_score: Optional[float] = None
        final_conf = rule_conf
        if self.temporal_scorer is not None and hasattr(self.temporal_scorer, "score_window"):
            temporal_score = float(
                self.temporal_scorer.score_window(
                    records, release_idx, receiver_first_idx, sender_id, receiver_id
                )
            )
            w = float(np.clip(cfg.temporal_model_weight, 0.0, 1.0))
            final_conf = float(np.clip((1.0 - w) * rule_conf + w * temporal_score, 0.05, 0.99))

        return PassEvent(
            event_id=f"{start_rec.match_id}_pass_{event_seq:04d}",
            match_id=start_rec.match_id,
            event_type="pass",
            start_frame=start_rec.frame_id,
            end_frame=end_rec.frame_id,
            start_time=round(start_rec.timestamp, 3),
            end_time=round(end_rec.timestamp, 3),
            actor_track_id=sender_id,
            receiver_track_id=receiver_id,
            team_id=sender_team,
            receiver_team_id=receiver_team,
            outcome=outcome,
            pass_length_class=length_class,
            is_progressive=is_progressive,
            distance_m=round(dist_m, 2) if dist_m is not None else None,
            distance_px=round(dist_px, 2),
            ball_speed_mps=round(speed_mps, 2) if speed_mps is not None else None,
            ball_speed_px_per_sec=round(speed_px, 2),
            start_pos=(round(start_pos[0], 2), round(start_pos[1], 2)),
            end_pos=(round(end_pos[0], 2), round(end_pos[1], 2)),
            coordinate_mode="metric_pitch" if use_metric else "pixel_fallback",
            confidence=round(final_conf, 3),
            temporal_model_score=round(temporal_score, 3) if temporal_score is not None else None,
            uncertainty_flags=uncertainty_flags,
            participants=[sender_id, receiver_id],
        )

    def _try_build_incomplete_pass(
        self,
        records: Sequence[FrameTrackingRecord],
        sender_last_idx: int,
        end_idx: int,
        sender_id: int,
        sender_team: int,
        event_seq: int,
    ) -> Optional[PassEvent]:
        """Detect an incomplete pass when the ball travels decisively away with no receiver."""
        cfg = self.config
        start_rec = records[sender_last_idx]
        # Find last frame with visible ball after sender_last_idx
        last_ball_idx: Optional[int] = None
        for k in range(sender_last_idx + 1, min(end_idx + 1, len(records))):
            if records[k].scene_cut:
                break
            if records[k].ball is not None:
                last_ball_idx = k

        if last_ball_idx is None or records[last_ball_idx].frame_id - start_rec.frame_id < cfg.min_flight_frames:
            return None

        end_rec = records[last_ball_idx]
        duration = end_rec.timestamp - start_rec.timestamp
        if duration < cfg.incomplete_free_flight_seconds:
            return None

        start_m, start_px = self._get_event_position(start_rec, sender_id)
        end_ball = end_rec.ball
        if start_px is None or end_ball is None:
            return None

        end_px = end_ball.center_px
        end_m = (
            (float(end_ball.pitch_x), float(end_ball.pitch_y))
            if end_ball.has_metric_coords
            else None
        )
        use_metric = start_m is not None and end_m is not None

        dist_px = math.hypot(end_px[0] - start_px[0], end_px[1] - start_px[1])
        dist_m = math.hypot(end_m[0] - start_m[0], end_m[1] - start_m[1]) if use_metric else None
        speed_px = dist_px / max(duration, 1e-3)
        speed_mps = (dist_m / max(duration, 1e-3)) if dist_m is not None else None

        if use_metric:
            if dist_m is None or dist_m < cfg.min_pass_distance_m or (speed_mps or 0.0) < cfg.incomplete_min_speed_mps or (speed_mps or 0.0) > cfg.max_pass_speed_mps:
                return None
        else:
            max_px_speed = cfg.max_pass_speed_px_per_sec
            if start_rec.frame_width:
                max_px_speed = max(max_px_speed, 1.5 * float(start_rec.frame_width))
            if dist_px < cfg.min_pass_distance_px or speed_px < cfg.incomplete_min_speed_px_per_sec or speed_px > max_px_speed:
                return None

        start_pos = start_m if use_metric else start_px
        end_pos = end_m if use_metric else end_px
        return PassEvent(
            event_id=f"{start_rec.match_id}_pass_{event_seq:04d}",
            match_id=start_rec.match_id,
            event_type="pass",
            start_frame=start_rec.frame_id,
            end_frame=end_rec.frame_id,
            start_time=round(start_rec.timestamp, 3),
            end_time=round(end_rec.timestamp, 3),
            actor_track_id=sender_id,
            receiver_track_id=None,
            team_id=sender_team,
            receiver_team_id=None,
            outcome="incomplete",
            pass_length_class=self._classify_pass_length(dist_m, dist_px, use_metric),
            is_progressive=self._is_progressive_pass(
                start_pos, end_pos, sender_team, use_metric, start_rec.frame_width
            ),
            distance_m=round(dist_m, 2) if dist_m is not None else None,
            distance_px=round(dist_px, 2),
            ball_speed_mps=round(speed_mps, 2) if speed_mps is not None else None,
            ball_speed_px_per_sec=round(speed_px, 2),
            start_pos=(round(start_pos[0], 2), round(start_pos[1], 2)),
            end_pos=(round(end_pos[0], 2), round(end_pos[1], 2)),
            coordinate_mode="metric_pitch" if use_metric else "pixel_fallback",
            confidence=0.60 if use_metric else 0.52,
            uncertainty_flags=(
                ["no_confirmed_receiver"]
                + ([] if use_metric else ["uncalibrated_pixel_fallback"])
            ),
            participants=[sender_id],
        )

    # ------------------------------------------------------------------
    # Geometric Helpers
    # ------------------------------------------------------------------

    def _refine_release_index(
        self,
        records: Sequence[FrameTrackingRecord],
        sender_last_idx: int,
        receiver_first_idx: int,
        sender_id: int,
    ) -> int:
        """
        Estimate the exact ball-release frame: the last frame around `sender_last_idx`
        where the ball is still within release radius of the sender before accelerating away.
        """
        cfg = self.config
        best_idx = sender_last_idx
        for k in range(sender_last_idx, receiver_first_idx):
            rec = records[k]
            if rec.ball is None or sender_id not in rec.players:
                continue
            p = rec.players[sender_id]
            if rec.ball.has_metric_coords and p.has_metric_coords:
                d = math.hypot(rec.ball.pitch_x - p.pitch_x, rec.ball.pitch_y - p.pitch_y)
                if d <= cfg.release_radius_m:
                    best_idx = k
                else:
                    break
            else:
                d = math.hypot(
                    rec.ball.center_px[0] - p.foot_px[0],
                    rec.ball.center_px[1] - p.foot_px[1],
                )
                if d <= cfg.release_radius_px:
                    best_idx = k
                else:
                    break
        return best_idx

    def _get_event_position(
        self,
        rec: FrameTrackingRecord,
        player_id: int,
    ) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
        """Return (metric_pos_or_None, pixel_pos_or_None) preferring ball position if present."""
        if rec.ball is not None:
            px_pos = rec.ball.center_px
            m_pos = (
                (float(rec.ball.pitch_x), float(rec.ball.pitch_y))
                if rec.ball.has_metric_coords
                else None
            )
            return m_pos, px_pos

        if player_id in rec.players:
            p = rec.players[player_id]
            px_pos = p.foot_px
            m_pos = (
                (float(p.pitch_x), float(p.pitch_y))
                if p.has_metric_coords
                else None
            )
            return m_pos, px_pos

        return None, None

    def _analyze_ball_flight(
        self,
        records: Sequence[FrameTrackingRecord],
        start_idx: int,
        end_idx: int,
        use_metric: bool,
    ) -> Tuple[float, float]:
        """Compute (ball_visibility_ratio, trajectory_linearity) during flight."""
        total = max(1, end_idx - start_idx + 1)
        pts: List[Tuple[float, float]] = []
        for k in range(start_idx, end_idx + 1):
            b = records[k].ball
            if b is None:
                continue
            if use_metric and not b.has_metric_coords:
                continue
            pts.append(b.position(prefer_metric=use_metric))

        vis_ratio = len(pts) / float(total)
        if len(pts) < 2:
            return vis_ratio, 0.5

        path_len = sum(
            math.hypot(pts[j + 1][0] - pts[j][0], pts[j + 1][1] - pts[j][1])
            for j in range(len(pts) - 1)
        )
        direct_len = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
        if path_len < 1e-6:
            return vis_ratio, 0.5
        linearity = float(np.clip(direct_len / path_len, 0.0, 1.0))
        return vis_ratio, linearity

    def _is_contested_reception(
        self,
        rec: FrameTrackingRecord,
        receiver_id: int,
        receiver_team: int,
        use_metric: bool,
    ) -> bool:
        if receiver_id not in rec.players:
            return False
        if use_metric and not rec.players[receiver_id].has_metric_coords:
            return False
        recv_pos = rec.players[receiver_id].position(prefer_metric=use_metric)
        radius = self.config.contested_radius_m if use_metric else self.config.contested_radius_px
        for pid, p in rec.players.items():
            if pid == receiver_id or p.team_id in (-1, receiver_team):
                continue
            if use_metric and not p.has_metric_coords:
                continue
            pos = p.position(prefer_metric=use_metric)
            if math.hypot(pos[0] - recv_pos[0], pos[1] - recv_pos[1]) <= radius:
                return True
        return False

    def _classify_pass_length(
        self,
        dist_m: Optional[float],
        dist_px: float,
        use_metric: bool,
    ) -> str:
        cfg = self.config
        if use_metric and dist_m is not None:
            if dist_m < cfg.short_pass_max_m:
                return "short"
            if dist_m <= cfg.medium_pass_max_m:
                return "medium"
            return "long"
        if dist_px < cfg.short_pass_max_px:
            return "short"
        if dist_px <= cfg.medium_pass_max_px:
            return "medium"
        return "long"

    def _is_progressive_pass(
        self,
        start_pos: Tuple[float, float],
        end_pos: Tuple[float, float],
        team_id: int,
        use_metric: bool,
        frame_width: Optional[int],
    ) -> bool:
        cfg = self.config
        direction = cfg.attacking_direction_by_team.get(team_id, 1)
        if use_metric:
            goal_x = cfg.pitch_length_m if direction > 0 else 0.0
            goal_y = cfg.pitch_width_m / 2.0
            d_start = math.hypot(goal_x - start_pos[0], goal_y - start_pos[1])
            d_end = math.hypot(goal_x - end_pos[0], goal_y - end_pos[1])
            gain = d_start - d_end
            return gain >= cfg.progressive_min_gain_m or (
                d_start > 1e-3 and (gain / d_start) >= cfg.progressive_min_ratio and gain >= 5.0
            )
        # Pixel fallback: forward displacement along x
        dx = (end_pos[0] - start_pos[0]) * direction
        min_gain = cfg.progressive_min_gain_px
        if frame_width:
            min_gain = max(min_gain, 0.12 * frame_width)
        return dx >= min_gain
