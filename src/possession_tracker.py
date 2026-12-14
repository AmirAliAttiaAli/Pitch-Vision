import math
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple

from src.config import POSSESSION_DIST_THRESHOLD
from src.detector import FrameState, DetectedObject
from src.team_clusterer import TeamClusterer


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
        confirm_frames: int = 2,
        switch_frames: int = 2,
        release_frames: int = 3,
        keep_ratio: float = 0.80
    ):
        self.dist_threshold = dist_threshold
        self.confirm_frames = confirm_frames
        self.switch_frames = switch_frames
        self.release_frames = release_frames
        self.keep_ratio = keep_ratio

        self.current_player_id: Optional[int] = None
        self.current_team_id: Optional[int] = None

        self.candidate_player_id: Optional[int] = None
        self.candidate_team_id: Optional[int] = None
        self.candidate_frames = 0

        self.lost_frames = 0

    def reset(self):
        """Reset possession state."""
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
        clusterer: TeamClusterer
    ):
        """Classify the player's team using the existing TeamClusterer."""
        torso_crop = clusterer.crop_torso(frame, player.bbox)
        return clusterer.predict_team(
            torso_crop,
            track_id=player.id
        )

    def _create_possession_info(
        self,
        player: DetectedObject,
        distance: float,
        team_id: int,
        confidence: float,
        team_color: Tuple[int, int, int],
        clusterer: TeamClusterer
    ) -> PossessionInfo:
        if (
            hasattr(clusterer, "team_names")
            and 0 <= team_id < len(clusterer.team_names)
        ):
            team_name = clusterer.team_names[team_id]
        else:
            team_name = f"Team {team_id + 1}"

        return PossessionInfo(
            player_id=player.id,
            distance=distance,
            team_id=team_id,
            team_name=team_name,
            confidence=confidence,
            team_color_bgr=team_color,
            player_obj=player
        )

    def _clear_candidate(self):
        self.candidate_player_id = None
        self.candidate_team_id = None
        self.candidate_frames = 0

    def get_possession(
        self,
        frame: np.ndarray,
        frame_state: FrameState,
        clusterer: TeamClusterer
    ) -> Optional[PossessionInfo]:
        """
        Stable possession tracking excluding YOLO referees (frame_state.referees)
        and color-rejected referees (team_id == -1).
        """
        if frame_state.ball is None or len(frame_state.players) == 0:
            self.lost_frames += 1
            if self.lost_frames >= self.release_frames:
                self.reset()
            return None

        bx, by = frame_state.ball.bbox.center
        candidates = []

        for player_id, player in frame_state.players.items():
            px_foot, py_foot = player.bbox.bottom_center
            px_body, py_body = player.bbox.center

            dist_foot = math.hypot(bx - px_foot, by - py_foot)
            dist_body = math.hypot(bx - px_body, by - py_body)
            distance = min(dist_foot, dist_body)

            if distance > self.dist_threshold:
                continue

            team_id, confidence, team_color = self._get_team_info(
                frame,
                player,
                clusterer
            )

            if team_id == -1:
                continue

            candidates.append({
                "player": player,
                "distance": distance,
                "team_id": team_id,
                "confidence": confidence,
                "team_color": team_color
            })

        if not candidates:
            self.lost_frames += 1
            if self.lost_frames >= self.release_frames:
                self.reset()
            return None

        self.lost_frames = 0

        candidates.sort(key=lambda x: x["distance"])
        best = candidates[0]
        best_player = best["player"]
        best_player_id = best_player.id
        best_team_id = best["team_id"]

        if self.current_player_id is not None:
            current_candidate = next(
                (c for c in candidates if c["player"].id == self.current_player_id),
                None
            )

            if current_candidate is not None:
                if (
                    best_player_id != self.current_player_id
                    and best["distance"] >= current_candidate["distance"] * self.keep_ratio
                ):
                    self._clear_candidate()
                    return self._create_possession_info(
                        current_candidate["player"],
                        current_candidate["distance"],
                        current_candidate["team_id"],
                        current_candidate["confidence"],
                        current_candidate["team_color"],
                        clusterer
                    )

                if best_player_id == self.current_player_id:
                    self._clear_candidate()
                    return self._create_possession_info(
                        best_player,
                        best["distance"],
                        best_team_id,
                        best["confidence"],
                        best["team_color"],
                        clusterer
                    )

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
                return self._create_possession_info(
                    best_player,
                    best["distance"],
                    best_team_id,
                    best["confidence"],
                    best["team_color"],
                    clusterer
                )

            if current_candidate is not None:
                return self._create_possession_info(
                    current_candidate["player"],
                    current_candidate["distance"],
                    current_candidate["team_id"],
                    current_candidate["confidence"],
                    current_candidate["team_color"],
                    clusterer
                )

            return None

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
            return self._create_possession_info(
                best_player,
                best["distance"],
                best_team_id,
                best["confidence"],
                best["team_color"],
                clusterer
            )

        return None