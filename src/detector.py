import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ultralytics import YOLO

from src.config import (
    MODEL_PATH,
    CLASS_BALL,
    CLASS_PLAYER,
    CLASS_REFEREE,
    CLASS_GOALKEEPER,
    CLASS_NAMES,
    DEVICE,
    INFERENCE_IMGSZ,
    GLOBAL_CONF,
    PLAYER_CONF,
    REFEREE_CONF,
    BALL_CONF,
    GOALKEEPER_CONF,
)


@dataclass
class BBox:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center(self) -> Tuple[int, int]:
        return (
            int((self.x1 + self.x2) / 2),
            int((self.y1 + self.y2) / 2)
        )

    @property
    def bottom_center(self) -> Tuple[int, int]:
        return (
            int((self.x1 + self.x2) / 2),
            self.y2
        )

    @property
    def width(self) -> int:
        return max(1, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(1, self.y2 - self.y1)


@dataclass
class DetectedObject:
    id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: BBox


@dataclass
class FrameState:
    frame_index: int
    players: Dict[int, DetectedObject]
    referees: Dict[int, DetectedObject]
    ball: Optional[DetectedObject]
    all_objects: Dict[int, DetectedObject] = field(default_factory=dict)


class FootballDetector:

    def __init__(
        self,
        model_path: str = str(MODEL_PATH),
        conf: float = GLOBAL_CONF
    ):
        self.model = YOLO(model_path)
        self.model.to(DEVICE)
        self.conf = conf

        self.last_ball: Optional[DetectedObject] = None
        self.frames_since_ball: int = 999
        self.max_ball_hold_frames: int = 2
        self.prev_ball_center: Optional[Tuple[int, int]] = None
        self.recent_ball_centers: List[Tuple[int, int]] = []

    def reset_tracker(self):
        """Reset predictor and ball state for a fresh video pass."""
        self.model.predictor = None
        self.last_ball = None
        self.frames_since_ball = 999
        self.prev_ball_center = None
        self.recent_ball_centers = []

    def _min_dist_to_players(
        self,
        ball_box: BBox,
        players: Dict[int, DetectedObject]
    ) -> float:
        """Compute minimum pixel distance from ball center to any player's feet/body."""
        if not players:
            return 0.0
        bx, by = ball_box.center
        min_d = float("inf")
        for p in players.values():
            fx, fy = p.bbox.bottom_center
            cx, cy = p.bbox.center
            d = min(np.hypot(bx - fx, by - fy), np.hypot(bx - cx, by - cy))
            if d < min_d:
                min_d = d
        return min_d

    def _is_stationary_spot(self, center: Tuple[int, int]) -> bool:
        """Check if candidate center matches a repeated static pitch spot (like penalty spot)."""
        if len(self.recent_ball_centers) < 2:
            return False
        matches = sum(
            1 for prev in self.recent_ball_centers[-4:]
            if np.hypot(center[0] - prev[0], center[1] - prev[1]) < 9.0
        )
        return matches >= 2

    def _has_yellow_jersey(self, frame: np.ndarray, bbox: BBox) -> bool:
        """Verify tight central chest is vivid neon-yellow (referee/linesman)."""
        h, w = bbox.height, bbox.width
        y1 = max(0, bbox.y1 + int(h * 0.20))
        y2 = min(frame.shape[0], bbox.y1 + int(h * 0.55))
        x1 = max(0, bbox.x1 + int(w * 0.28))
        x2 = min(frame.shape[1], bbox.x1 + int(w * 0.72))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return False
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        yellow_mask = (
            (hsv[:, :, 0] >= 21) & (hsv[:, :, 0] <= 35) &
            (hsv[:, :, 1] >= 135) &
            (hsv[:, :, 2] >= 135)
        )
        return (float(np.count_nonzero(yellow_mask)) / float(crop.shape[0] * crop.shape[1])) > 0.30

    def process_frame(
        self,
        frame: np.ndarray,
        frame_index: int = 0,
        use_tracking: bool = True
    ) -> FrameState:

        h, w = frame.shape[:2]

        if use_tracking:
            results = self.model.track(
                frame,
                persist=True,
                conf=self.conf,
                imgsz=INFERENCE_IMGSZ,
                tracker="bytetrack.yaml",
                verbose=False
            )
        else:
            results = self.model.predict(
                frame,
                conf=self.conf,
                imgsz=INFERENCE_IMGSZ,
                verbose=False
            )

        players: Dict[int, DetectedObject] = {}
        referees: Dict[int, DetectedObject] = {}
        all_objects: Dict[int, DetectedObject] = {}
        ball_candidates: List[DetectedObject] = []
        ball: Optional[DetectedObject] = None

        if results and len(results) > 0:
            result = results[0]
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:
                for i, box in enumerate(boxes):
                    cls_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())

                    if box.id is not None and len(box.id) > 0:
                        track_id = int(box.id[0].item())
                    else:
                        track_id = i + 1

                    xyxy = box.xyxy[0].cpu().numpy()
                    x1 = max(0, min(w - 1, int(xyxy[0])))
                    y1 = max(0, min(h - 1, int(xyxy[1])))
                    x2 = max(x1 + 1, min(w, int(xyxy[2])))
                    y2 = max(y1 + 1, min(h, int(xyxy[3])))
                    bbox = BBox(x1=x1, y1=y1, x2=x2, y2=y2)

                    if hasattr(result, "names") and result.names:
                        model_cls_name = result.names.get(cls_id, str(cls_id))
                    else:
                        model_cls_name = CLASS_NAMES.get(cls_id, f"cls_{cls_id}")

                    name_lower = str(model_cls_name).lower()

                    obj = DetectedObject(
                        id=track_id,
                        class_id=cls_id,
                        class_name=model_cls_name,
                        confidence=confidence,
                        bbox=bbox
                    )

                    # 1. Ball candidates
                    if "ball" in name_lower or cls_id == CLASS_BALL:
                        if confidence >= max(BALL_CONF, 0.25) and bbox.width < w * 0.045 and bbox.height < h * 0.045:
                            ball_candidates.append(obj)

                    # 2. Referee (must pass yellow jersey check; otherwise route to players)
                    elif "ref" in name_lower or cls_id == CLASS_REFEREE:
                        if confidence >= REFEREE_CONF and self._has_yellow_jersey(frame, bbox):
                            referees[track_id] = obj
                            all_objects[track_id] = obj
                        elif confidence >= PLAYER_CONF:
                            players[track_id] = obj
                            all_objects[track_id] = obj

                    # 3. Goalkeeper
                    elif "goalkeeper" in name_lower or cls_id == CLASS_GOALKEEPER:
                        if confidence >= GOALKEEPER_CONF:
                            players[track_id] = obj
                            all_objects[track_id] = obj

                    # 4. Player
                    elif "player" in name_lower or cls_id == CLASS_PLAYER:
                        if confidence >= PLAYER_CONF:
                            players[track_id] = obj
                            all_objects[track_id] = obj

        # Filter out penalty spot & stationary pitch markings
        valid_balls = []
        for b_obj in ball_candidates:
            if self._is_stationary_spot(b_obj.bbox.center):
                continue

            dist_to_player = self._min_dist_to_players(b_obj.bbox, players) if players else 0.0
            shift = 999.0
            if self.prev_ball_center is not None:
                shift = float(np.hypot(
                    b_obj.bbox.center[0] - self.prev_ball_center[0],
                    b_obj.bbox.center[1] - self.prev_ball_center[1]
                ))

            # Reject if isolated far from players (> 115 px) AND not moving (< 12 px)
            if dist_to_player > 115.0 and shift < 12.0:
                continue

            valid_balls.append(b_obj)

        if valid_balls:
            ball = max(valid_balls, key=lambda x: x.confidence)
            all_objects[ball.id] = ball
            self.prev_ball_center = ball.bbox.center
            self.recent_ball_centers.append(ball.bbox.center)
            if len(self.recent_ball_centers) > 8:
                self.recent_ball_centers.pop(0)
            self.last_ball = ball
            self.frames_since_ball = 0
        elif use_tracking and self.last_ball is not None and self.frames_since_ball < self.max_ball_hold_frames:
            self.frames_since_ball += 1
            ball = self.last_ball
        else:
            self.frames_since_ball += 1
            if self.frames_since_ball > 6:
                self.prev_ball_center = None

        return FrameState(
            frame_index=frame_index,
            players=players,
            referees=referees,
            ball=ball,
            all_objects=all_objects
        )