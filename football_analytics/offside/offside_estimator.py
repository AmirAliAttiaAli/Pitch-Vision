"""
Experimental Offside Law Geometry Estimator (Member 4).

Evaluates IFAB Law 11 offside-position geometry at the ball-release frame of passes:
- Identifies the second-last defending player (excluding referees).
- Computes the offside line = ahead-most of (ball_x, second_last_defender_x).
- Checks whether the targeted attacker is in the opponent's half and ahead of the line.
- Propagates explicit spatial + temporal uncertainty bounds:
    1. Pitch calibration reprojection error (`calibration_confidence`)
    2. Bounding-box footpoint localization error
    3. Ball-release frame timing error (±dt frames × relative attacker/defender velocity)
- Outputs one of: `onside`, `offside`, or `ambiguous_uncertain`.

IMPORTANT: Experimental broadcast-video geometry estimate only; NOT an official VAR decision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from football_analytics.schemas import FrameTrackingRecord, OffsideEvent, PassEvent


@dataclass
class OffsideConfig:
    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0

    # Attacking direction per team_id: +1 -> attacking toward +x, -1 -> toward -x
    attacking_direction_by_team: Dict[int, int] = field(
        default_factory=lambda: {0: 1, 1: -1}
    )

    # Uncertainty model parameters (metric mode)
    base_calibration_error_m: float = 0.25  # best-case homography reprojection error (m)
    max_calibration_penalty_m: float = 1.25  # added when calibration_confidence -> 0
    footpoint_error_m: float = 0.18  # player footpoint bbox jitter (m)
    release_timing_frames: float = 1.5  # ± frames of ball-release timing ambiguity
    min_calibration_confidence: float = 0.55

    # Pixel fallback uncertainty parameters (when Member 3 calibration is unavailable)
    base_pixel_uncertainty_px: float = 28.0
    min_forward_gain_m: float = 1.5
    min_forward_gain_px: float = 25.0


class OffsideEstimator:
    """Evaluates experimental offside geometry on pass release frames."""

    def __init__(self, config: Optional[OffsideConfig] = None):
        self.config = config or OffsideConfig()

    def evaluate_passes(
        self,
        records: Sequence[FrameTrackingRecord],
        pass_events: Sequence[PassEvent],
    ) -> List[OffsideEvent]:
        """Evaluate release-position geometry for teammate passes with a receiver."""
        frame_index: Dict[int, int] = {r.frame_id: idx for idx, r in enumerate(records)}
        results: List[OffsideEvent] = []
        counter = 0

        for ev in pass_events:
            if ev.receiver_track_id is None or ev.team_id < 0:
                continue
            # Only evaluate passes directed to a teammate (or attempted attacking pass)
            if ev.receiver_team_id is not None and ev.receiver_team_id != ev.team_id:
                continue
            idx = frame_index.get(ev.start_frame)
            if idx is None:
                continue

            # Position at the teammate's touch determines offside geometry;
            # the eventual direction of ball travel does not exempt a receiver.

            counter += 1
            offside_ev = self.evaluate_single_release(
                records=records,
                release_idx=idx,
                passer_id=ev.actor_track_id,
                attacker_id=ev.receiver_track_id,
                attacking_team_id=ev.team_id,
                pass_event_id=ev.event_id,
                event_seq=counter,
            )
            if offside_ev is not None:
                results.append(offside_ev)

        return results

    def evaluate_single_release(
        self,
        records: Sequence[FrameTrackingRecord],
        release_idx: int,
        passer_id: int,
        attacker_id: int,
        attacking_team_id: int,
        pass_event_id: Optional[str] = None,
        event_seq: int = 1,
    ) -> Optional[OffsideEvent]:
        """Evaluate offside law geometry at a specific frame index."""
        cfg = self.config
        rec = records[release_idx]
        direction = cfg.attacking_direction_by_team.get(attacking_team_id, 1)

        if attacker_id not in rec.players or attacking_team_id < 0:
            return None

        attacker = rec.players[attacker_id]
        if attacker.team_id != attacking_team_id or attacker.role == "referee":
            return None
        defending_team = 1 - attacking_team_id if attacking_team_id in (0, 1) else -2

        # Collect visible defenders (exclude referees team_id == -1)
        defenders = [
            p
            for p in rec.players.values()
            if p.role != "referee" and p.team_id != -1 and (p.team_id == defending_team or (defending_team == -2 and p.team_id != attacking_team_id))
        ]

        # Determine whether calibrated metric pitch coordinates are available
        has_metric = (
            attacker.has_metric_coords
            and all(d.has_metric_coords for d in defenders)
            and ((rec.ball is not None and rec.ball.has_metric_coords)
                 or (rec.ball is None and passer_id in rec.players and rec.players[passer_id].has_metric_coords))
        )
        use_metric = has_metric and len(defenders) >= 2

        uncertainty_flags: List[str] = []
        if not has_metric:
            uncertainty_flags.append("uncalibrated_pixel_fallback")

        if len(defenders) < 2:
            uncertainty_flags.append("fewer_than_two_defenders_visible")
            att_x = attacker.position(prefer_metric=has_metric)[0]
            if rec.ball is not None:
                ball_x = rec.ball.position(prefer_metric=has_metric)[0]
            elif passer_id in rec.players:
                ball_x = rec.players[passer_id].position(prefer_metric=has_metric)[0]
            else:
                ball_x = att_x
            return OffsideEvent(
                event_id=f"{rec.match_id}_offside_{event_seq:04d}",
                match_id=rec.match_id,
                frame_id=rec.frame_id,
                timestamp=round(rec.timestamp, 3),
                pass_event_id=pass_event_id,
                actor_track_id=passer_id,
                target_track_id=attacker_id,
                team_id=attacking_team_id,
                second_last_defender_id=None,
                attacking_direction=direction,
                offside_line_x=round(ball_x, 2),
                attacker_x=round(att_x, 2),
                ball_x=round(ball_x, 2),
                margin_m=None,
                margin_px=0.0,
                uncertainty_m=None,
                uncertainty_px=0.0 if has_metric else cfg.base_pixel_uncertainty_px * 2.0,
                decision="ambiguous_uncertain",
                confidence=0.25,
                coordinate_mode="metric_pitch" if has_metric else "pixel_fallback",
                uncertainty_flags=uncertainty_flags,
                participants=[passer_id, attacker_id],
            )

        # Sort defenders from deepest (closest to defended goal) outward.
        # If attacking +x, deepest defender has LARGEST x -> sort descending; index 1 is second-last.
        defenders_sorted = sorted(
            defenders,
            key=lambda p: p.position(prefer_metric=use_metric)[0],
            reverse=(direction > 0),
        )
        second_last_def = defenders_sorted[1]
        def_x = second_last_def.position(prefer_metric=use_metric)[0]
        att_x = attacker.position(prefer_metric=use_metric)[0]

        if rec.ball is not None:
            ball_x = rec.ball.position(prefer_metric=use_metric)[0]
        elif passer_id in rec.players:
            ball_x = rec.players[passer_id].position(prefer_metric=use_metric)[0]
            uncertainty_flags.append("ball_position_inferred_from_passer")
        else:
            ball_x = att_x
            uncertainty_flags.append("ball_missing_at_release")

        # Law 11: offside line is the more advanced of (ball_x, second_last_defender_x)
        # and cannot lie inside the attacking team's own half (halfway line in metric space).
        halfway_x = cfg.pitch_length_m / 2.0
        if direction > 0:
            offside_line_x = max(def_x, ball_x, halfway_x) if use_metric else max(def_x, ball_x)
            margin = att_x - offside_line_x  # > 0 => attacker ahead of line
        else:
            offside_line_x = min(def_x, ball_x, halfway_x) if use_metric else min(def_x, ball_x)
            margin = offside_line_x - att_x  # > 0 => attacker ahead of line

        # Estimate relative x-velocity between attacker and second-last defender for timing error
        rel_vx = self._estimate_relative_vx(
            records, release_idx, attacker_id, second_last_def.track_id, use_metric
        )
        dt_timing = cfg.release_timing_frames / max(rec.fps, 1.0)
        timing_err = abs(rel_vx) * dt_timing

        if use_metric:
            cal_conf = (
                rec.calibration_confidence
                if rec.calibration_confidence is not None
                else (attacker.calibration_confidence if attacker.calibration_confidence is not None else 0.75)
            )
            cal_conf = float(np.clip(cal_conf, 0.0, 1.0))
            if cal_conf < cfg.min_calibration_confidence:
                uncertainty_flags.append("low_calibration_confidence")

            cal_err = cfg.base_calibration_error_m + (1.0 - cal_conf) * cfg.max_calibration_penalty_m
            total_unc_m = math.sqrt(cal_err**2 + (2.0 * cfg.footpoint_error_m) ** 2 + timing_err**2)

            if cal_conf < cfg.min_calibration_confidence:
                decision = "ambiguous_uncertain"
                conf = 0.2
            elif abs(margin) <= total_unc_m:
                decision = "ambiguous_uncertain"
                uncertainty_flags.append("within_uncertainty_bound")
                conf = float(np.clip(0.45 * cal_conf, 0.15, 0.65))
            elif margin > total_unc_m:
                decision = "offside"
                z = margin / max(total_unc_m, 1e-3)
                conf = float(np.clip(0.65 + 0.12 * min(z, 2.5), 0.65, 0.96))
            else:
                decision = "onside"
                z = abs(margin) / max(total_unc_m, 1e-3)
                conf = float(np.clip(0.65 + 0.12 * min(z, 2.5), 0.65, 0.96))

            return OffsideEvent(
                event_id=f"{rec.match_id}_offside_{event_seq:04d}",
                match_id=rec.match_id,
                frame_id=rec.frame_id,
                timestamp=round(rec.timestamp, 3),
                pass_event_id=pass_event_id,
                actor_track_id=passer_id,
                target_track_id=attacker_id,
                team_id=attacking_team_id,
                second_last_defender_id=second_last_def.track_id,
                attacking_direction=direction,
                offside_line_x=round(offside_line_x, 3),
                attacker_x=round(att_x, 3),
                ball_x=round(ball_x, 3),
                margin_m=round(margin, 3),
                margin_px=round((attacker.foot_px[0] - second_last_def.foot_px[0]) * direction, 2),
                uncertainty_m=round(total_unc_m, 3),
                uncertainty_px=0.0,
                decision=decision,
                confidence=round(conf, 3),
                coordinate_mode="metric_pitch",
                uncertainty_flags=uncertainty_flags,
                participants=[passer_id, attacker_id, second_last_def.track_id],
            )

        # Pixel fallback mode (uncalibrated broadcast view -> wide uncertainty bound)
        total_unc_px = math.sqrt(cfg.base_pixel_uncertainty_px**2 + timing_err**2)
        # Image x-order is not pitch depth under broadcast perspective.
        decision = "ambiguous_uncertain"
        uncertainty_flags.append("pixel_geometry_not_sufficient_for_offside")
        conf = 0.25
        if abs(margin) <= total_unc_px:
            uncertainty_flags.append("within_uncertainty_bound")

        return OffsideEvent(
            event_id=f"{rec.match_id}_offside_{event_seq:04d}",
            match_id=rec.match_id,
            frame_id=rec.frame_id,
            timestamp=round(rec.timestamp, 3),
            pass_event_id=pass_event_id,
            actor_track_id=passer_id,
            target_track_id=attacker_id,
            team_id=attacking_team_id,
            second_last_defender_id=second_last_def.track_id,
            attacking_direction=direction,
            offside_line_x=round(offside_line_x, 2),
            attacker_x=round(att_x, 2),
            ball_x=round(ball_x, 2),
            margin_m=None,
            margin_px=round(margin, 2),
            uncertainty_m=None,
            uncertainty_px=round(total_unc_px, 2),
            decision=decision,
            confidence=round(conf, 3),
            coordinate_mode="pixel_fallback",
            uncertainty_flags=uncertainty_flags,
            participants=[passer_id, attacker_id, second_last_def.track_id],
        )

    @staticmethod
    def _estimate_relative_vx(
        records: Sequence[FrameTrackingRecord],
        idx: int,
        attacker_id: int,
        defender_id: int,
        use_metric: bool,
    ) -> float:
        """Finite-difference estimate of relative horizontal speed at release frame."""
        lo = max(0, idx - 2)
        hi = min(len(records) - 1, idx + 2)
        if lo == hi:
            return 0.0
        r_lo, r_hi = records[lo], records[hi]
        if any(r.scene_cut for r in records[lo + 1:hi + 1]):
            return 0.0
        dt = r_hi.timestamp - r_lo.timestamp
        if dt <= 1e-3:
            return 0.0

        def _vx(tid: int) -> float:
            if tid in r_lo.players and tid in r_hi.players:
                if use_metric and not (r_lo.players[tid].has_metric_coords and r_hi.players[tid].has_metric_coords):
                    return 0.0
                x0 = r_lo.players[tid].position(prefer_metric=use_metric)[0]
                x1 = r_hi.players[tid].position(prefer_metric=use_metric)[0]
                return (x1 - x0) / dt
            return 0.0

        return _vx(attacker_id) - _vx(defender_id)

    def plot_offside_diagram(
        self,
        record: FrameTrackingRecord,
        event: OffsideEvent,
        output_path: str | Path,
    ) -> Path:
        """Render a 2D pitch snapshot showing the offside line and uncertainty band."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        use_metric = event.coordinate_mode == "metric_pitch"

        fig, ax = plt.subplots(figsize=(10.0, 6.2), dpi=150)
        if use_metric:
            L, W = self.config.pitch_length_m, self.config.pitch_width_m
            ax.set_facecolor("#2b6e3c")
            ax.add_patch(Rectangle((0, 0), L, W, fill=False, color="white", lw=1.4))
            ax.plot([L / 2, L / 2], [0, W], color="white", lw=1.2, alpha=0.8)
            ax.set_xlim(-2, L + 2)
            ax.set_ylim(-2, W + 2)
            unc = event.uncertainty_m or 0.0
        else:
            ax.set_facecolor("#1e293b")
            ax.invert_yaxis()
            unc = event.uncertainty_px

        # Offside line & uncertainty band
        ax.axvline(event.offside_line_x, color="#facc15", lw=2.2, linestyle="--", label="Offside Line")
        if unc > 0:
            ax.axvspan(
                event.offside_line_x - unc,
                event.offside_line_x + unc,
                color="#facc15",
                alpha=0.22,
                label="Uncertainty Band",
            )

        # Plot players
        for pid, p in record.players.items():
            if use_metric and not p.has_metric_coords:
                continue
            x, y = p.position(prefer_metric=use_metric)
            color = "#3b82f6" if p.team_id == 0 else ("#ef4444" if p.team_id == 1 else "#d946ef")
            edge = "#facc15" if pid in (event.target_track_id, event.second_last_defender_id) else "white"
            ax.scatter([x], [y], s=180, color=color, edgecolors=edge, linewidths=2.0, zorder=5)
            ax.text(x, y, str(pid), color="white", fontsize=8, ha="center", va="center", zorder=6)

        if record.ball is not None and (not use_metric or record.ball.has_metric_coords):
            bx, by = record.ball.position(prefer_metric=use_metric)
            ax.scatter([bx], [by], s=90, color="white", edgecolors="black", zorder=7, label="Ball")

        margin_str = (
            f"{event.margin_m:+.2f}m (±{event.uncertainty_m:.2f}m)"
            if event.margin_m is not None and event.uncertainty_m is not None
            else f"{event.margin_px:+.1f}px (±{event.uncertainty_px:.1f}px)"
        )
        ax.set_title(
            f"Experimental Offside Check @ t={event.timestamp:.2f}s | "
            f"Decision: {event.decision.upper()} | Margin: {margin_str}",
            fontsize=11,
            fontweight="bold",
        )
        ax.legend(loc="upper right", fontsize=8)
        plt.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return out
