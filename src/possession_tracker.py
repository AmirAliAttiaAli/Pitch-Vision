import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from src.config import POSSESSION_DIST_THRESHOLD
from src.detector import FrameState, DetectedObject
from src.team_clusterer import TeamClusterer


TeamPrediction = Tuple[int, float, Tuple[int, int, int]]


@dataclass
class PossessionInfo:
    player_id: int
    distance: float
    team_id: int
    team_name: str
    confidence: float
    team_color_bgr: Tuple[int, int, int]
    player_obj: DetectedObject


class PossessionTracker:
    def __init__(
        self,
        dist_threshold: float = POSSESSION_DIST_THRESHOLD,
        confirm_frames: int = 5,
        switch_frames: int = 4,
        release_frames: int = 5,
        keep_ratio: float = 0.80,
    ):
        if dist_threshold <= 0:
            raise ValueError("dist_threshold must be positive.")
        if confirm_frames <= 0 or switch_frames <= 0 or release_frames <= 0:
            raise ValueError("Frame confirmation/release values must be positive.")
        if not 0.0 <= keep_ratio <= 1.0:
            raise ValueError("keep_ratio must be in [0, 1].")

        self.dist_threshold = float(dist_threshold)
        self.confirm_frames = int(confirm_frames)
        self.switch_frames = int(switch_frames)
        self.release_frames = int(release_frames)
        self.keep_ratio = float(keep_ratio)

        self.current_player_id: Optional[int] = None
        self.current_team_id: Optional[int] = None
        self.candidate_player_id: Optional[int] = None
        self.candidate_team_id: Optional[int] = None
        self.candidate_frames = 0
        self.lost_frames = 0

        self.last_diagnostics: Dict[str, object] = {}
        self._reset_diagnostics()

    def _reset_diagnostics(self) -> None:
        self.last_diagnostics = {
            "reason": "not_evaluated",
            "ball_detected": False,
            "players_detected": 0,
            "nearest_player_distance": None,
            "players_within_threshold": 0,
            "eligible_candidates": 0,
            "referee_rejections": 0,
            "candidate_player_id": None,
            "candidate_frames": 0,
            "possessor_player_id": None,
        }

    def reset(self) -> None:
        """Reset all possession state, including candidate confirmation."""
        self.current_player_id = None
        self.current_team_id = None
        self.candidate_player_id = None
        self.candidate_team_id = None
        self.candidate_frames = 0
        self.lost_frames = 0

    def _get_team_info(
        self,
        frame: np.ndarray,
        player: DetectedObject,
        clusterer: TeamClusterer,
    ) -> TeamPrediction:
        """Classify a player's team when no per-frame cached result is supplied."""
        torso_crop = clusterer.crop_torso(frame, player.bbox)
        return clusterer.predict_team(torso_crop, track_id=player.id)

    def _create_possession_info(
        self,
        player: DetectedObject,
        distance: float,
        team_id: int,
        confidence: float,
        team_color: Tuple[int, int, int],
        clusterer: TeamClusterer,
    ) -> PossessionInfo:
        if hasattr(clusterer, "team_names") and 0 <= team_id < len(clusterer.team_names):
            team_name = clusterer.team_names[team_id]
        else:
            team_name = f"Team {team_id + 1}"

        return PossessionInfo(
            player_id=player.id,
            distance=float(distance),
            team_id=int(team_id),
            team_name=team_name,
            confidence=float(confidence),
            team_color_bgr=team_color,
            player_obj=player,
        )

    def _clear_candidate(self) -> None:
        self.candidate_player_id = None
        self.candidate_team_id = None
        self.candidate_frames = 0

    def get_possession(
        self,
        frame: np.ndarray,
        frame_state: FrameState,
        clusterer: TeamClusterer,
        team_predictions: Optional[Dict[int, TeamPrediction]] = None,
    ) -> Optional[PossessionInfo]:
        """Return a stable possessor, using cached per-frame team predictions.

        ``team_predictions`` maps player track IDs to the result of one call to
        ``TeamClusterer.predict_team`` for that player in the current frame.
        Passing it prevents the track-based referee vote counters from being
        updated twice in one frame by the possession and drawing pipelines.
        """
        self._reset_diagnostics()
        self.last_diagnostics["ball_detected"] = frame_state.ball is not None
        self.last_diagnostics["players_detected"] = len(frame_state.players)

        def finish(result: Optional[PossessionInfo], reason: str):
            self.last_diagnostics.update(
                {
                    "reason": reason,
                    "candidate_player_id": self.candidate_player_id,
                    "candidate_frames": self.candidate_frames,
                    "possessor_player_id": self.current_player_id,
                }
            )
            return result

        # Missing detections break consecutive candidate confirmation.
        if frame_state.ball is None:
            self._clear_candidate()
            self.lost_frames += 1
            if self.lost_frames >= self.release_frames:
                self.reset()
            return finish(None, "ball_missing")

        if not frame_state.players:
            self._clear_candidate()
            self.lost_frames += 1
            if self.lost_frames >= self.release_frames:
                self.reset()
            return finish(None, "no_players_detected")

        bx, by = frame_state.ball.bbox.center
        candidates = []
        nearest_distance = math.inf
        players_within_threshold = 0
        referee_rejections = 0

        for player_id, player in frame_state.players.items():
            px, py = player.bbox.bottom_center
            distance = math.hypot(bx - px, by - py)
            nearest_distance = min(nearest_distance, distance)

            if distance > self.dist_threshold:
                continue

            players_within_threshold += 1
            if team_predictions is not None and player_id in team_predictions:
                team_id, confidence, team_color = team_predictions[player_id]
            else:
                team_id, confidence, team_color = self._get_team_info(
                    frame, player, clusterer
                )

            if team_id == -1:
                referee_rejections += 1
                continue

            candidates.append(
                {
                    "player": player,
                    "distance": distance,
                    "team_id": team_id,
                    "confidence": confidence,
                    "team_color": team_color,
                }
            )

        self.last_diagnostics.update(
            {
                "nearest_player_distance": (
                    None if math.isinf(nearest_distance) else float(nearest_distance)
                ),
                "players_within_threshold": players_within_threshold,
                "eligible_candidates": len(candidates),
                "referee_rejections": referee_rejections,
            }
        )

        if not candidates:
            self._clear_candidate()
            self.lost_frames += 1
            if self.lost_frames >= self.release_frames:
                self.reset()
            if players_within_threshold == 0:
                reason = "no_player_within_distance_threshold"
            else:
                reason = "all_nearby_players_rejected_as_referees"
            return finish(None, reason)

        self.lost_frames = 0
        candidates.sort(key=lambda item: item["distance"])
        best = candidates[0]
        best_player = best["player"]
        best_player_id = best_player.id
        best_team_id = best["team_id"]

        # A possessor is already established: retain or confirm a switch.
        if self.current_player_id is not None:
            current_candidate = next(
                (c for c in candidates if c["player"].id == self.current_player_id),
                None,
            )

            if current_candidate is not None:
                if (
                    best_player_id != self.current_player_id
                    and best["distance"]
                    >= current_candidate["distance"] * self.keep_ratio
                ):
                    self._clear_candidate()
                    result = self._create_possession_info(
                        current_candidate["player"],
                        current_candidate["distance"],
                        current_candidate["team_id"],
                        current_candidate["confidence"],
                        current_candidate["team_color"],
                        clusterer,
                    )
                    return finish(result, "current_possessor_retained")

                if best_player_id == self.current_player_id:
                    self._clear_candidate()
                    result = self._create_possession_info(
                        best_player,
                        best["distance"],
                        best_team_id,
                        best["confidence"],
                        best["team_color"],
                        clusterer,
                    )
                    return finish(result, "current_possessor_remains_closest")

            if self.candidate_player_id == best_player_id:
                self.candidate_frames += 1
            else:
                self.candidate_player_id = best_player_id
                self.candidate_team_id = best_team_id
                self.candidate_frames = 1

            if self.candidate_frames >= self.switch_frames:
                self.current_player_id = best_player_id
                self.current_team_id = best_team_id
                self._clear_candidate()
                result = self._create_possession_info(
                    best_player,
                    best["distance"],
                    best_team_id,
                    best["confidence"],
                    best["team_color"],
                    clusterer,
                )
                return finish(result, "possession_switched")

            if current_candidate is not None:
                result = self._create_possession_info(
                    current_candidate["player"],
                    current_candidate["distance"],
                    current_candidate["team_id"],
                    current_candidate["confidence"],
                    current_candidate["team_color"],
                    clusterer,
                )
                return finish(result, "switch_pending_old_possessor_retained")

            return finish(None, "switch_pending_old_possessor_not_visible")

        # No possessor yet: require consecutive valid candidate frames.
        if self.candidate_player_id == best_player_id:
            self.candidate_frames += 1
        else:
            self.candidate_player_id = best_player_id
            self.candidate_team_id = best_team_id
            self.candidate_frames = 1

        if self.candidate_frames >= self.confirm_frames:
            self.current_player_id = best_player_id
            self.current_team_id = best_team_id
            self._clear_candidate()
            result = self._create_possession_info(
                best_player,
                best["distance"],
                best_team_id,
                best["confidence"],
                best["team_color"],
                clusterer,
            )
            return finish(result, "initial_possession_confirmed")

        return finish(None, "initial_candidate_pending_confirmation")
