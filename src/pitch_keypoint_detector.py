"""YOLO keypoint detection using Roboflow's 32-landmark soccer-pitch method.

The keypoint indices and target geometry match Roboflow's
``SoccerPitchConfiguration``. Coordinates are expressed in metres rather than
centimetres, but are otherwise identical (12000 x 7000 cm -> 120 x 70 m).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PITCH_MODEL_PATH = PROJECT_ROOT / "Model" / "football_pitch_detection.pt"
# Roboflow SoccerPitchConfiguration defaults, converted from centimetres to m.
ROBOFLOW_PITCH_LENGTH_CM = 12000.0
ROBOFLOW_PITCH_WIDTH_CM = 7000.0
ROBOFLOW_PENALTY_BOX_WIDTH_CM = 4100.0
ROBOFLOW_PENALTY_BOX_LENGTH_CM = 2015.0
ROBOFLOW_GOAL_BOX_WIDTH_CM = 1832.0
ROBOFLOW_GOAL_BOX_LENGTH_CM = 550.0
ROBOFLOW_CENTRE_CIRCLE_RADIUS_CM = 915.0
ROBOFLOW_PENALTY_SPOT_DISTANCE_CM = 1100.0

PITCH_LENGTH_M = ROBOFLOW_PITCH_LENGTH_CM / 100.0
PITCH_WIDTH_M = ROBOFLOW_PITCH_WIDTH_CM / 100.0
MIN_VISIBLE_KEYPOINTS = 4


def _build_pitch_keypoints() -> np.ndarray:
    """Return the model's 32 keypoints in Roboflow vertex order, in metres."""

    length = PITCH_LENGTH_M
    width = PITCH_WIDTH_M
    penalty_box_width = ROBOFLOW_PENALTY_BOX_WIDTH_CM / 100.0
    penalty_box_length = ROBOFLOW_PENALTY_BOX_LENGTH_CM / 100.0
    goal_box_width = ROBOFLOW_GOAL_BOX_WIDTH_CM / 100.0
    goal_box_length = ROBOFLOW_GOAL_BOX_LENGTH_CM / 100.0
    centre_circle_radius = ROBOFLOW_CENTRE_CIRCLE_RADIUS_CM / 100.0
    penalty_spot_distance = ROBOFLOW_PENALTY_SPOT_DISTANCE_CM / 100.0

    y_penalty_top = (width - penalty_box_width) / 2.0
    y_goal_top = (width - goal_box_width) / 2.0
    y_goal_bottom = (width + goal_box_width) / 2.0
    y_penalty_bottom = (width + penalty_box_width) / 2.0
    centre_x = length / 2.0
    centre_y = width / 2.0

    # Keep this order aligned with Roboflow SoccerPitchConfiguration.vertices.
    return np.asarray(
        [
            (0.0, 0.0),
            (0.0, y_penalty_top),
            (0.0, y_goal_top),
            (0.0, y_goal_bottom),
            (0.0, y_penalty_bottom),
            (0.0, width),
            (goal_box_length, y_goal_top),
            (goal_box_length, y_goal_bottom),
            (penalty_spot_distance, centre_y),
            (penalty_box_length, y_penalty_top),
            (penalty_box_length, y_goal_top),
            (penalty_box_length, y_goal_bottom),
            (penalty_box_length, y_penalty_bottom),
            (centre_x, 0.0),
            (centre_x, centre_y - centre_circle_radius),
            (centre_x, centre_y + centre_circle_radius),
            (centre_x, width),
            (length - penalty_box_length, y_penalty_top),
            (length - penalty_box_length, y_goal_top),
            (length - penalty_box_length, y_goal_bottom),
            (length - penalty_box_length, y_penalty_bottom),
            (length - penalty_spot_distance, centre_y),
            (length - goal_box_length, y_goal_top),
            (length - goal_box_length, y_goal_bottom),
            (length, 0.0),
            (length, y_penalty_top),
            (length, y_goal_top),
            (length, y_goal_bottom),
            (length, y_penalty_bottom),
            (length, width),
            (centre_x - centre_circle_radius, centre_y),
            (centre_x + centre_circle_radius, centre_y),
        ],
        dtype=np.float32,
    )


PITCH_KEYPOINTS_M = _build_pitch_keypoints()

# One-based vertex connections from Roboflow's SoccerPitchConfiguration.edges.
PITCH_EDGES = (
    (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (7, 8),
    (10, 11), (11, 12), (12, 13), (14, 15), (15, 16), (16, 17),
    (18, 19), (19, 20), (20, 21), (23, 24), (25, 26), (26, 27),
    (27, 28), (28, 29), (29, 30), (1, 14), (2, 10), (3, 7),
    (4, 8), (5, 13), (6, 17), (14, 25), (18, 26), (23, 27),
    (24, 28), (21, 29), (17, 30),
)


class PitchKeypointDetector:
    """Callable frame provider for the existing ``PitchCalibrator``.

    Returns ``(image_points, pitch_points)`` for in-frame keypoints whose
    model confidence is greater than or equal to ``keypoint_confidence``
    (0.5 by default). Returns ``None`` when fewer
    than four usable landmarks are visible. Four non-collinear correspondences
    are the mathematical minimum for estimating a homography.

    ``model`` is injectable to make the detector easy to unit test without
    downloading weights or importing Ultralytics.
    """

    def __init__(
        self,
        model_path: Path | str = DEFAULT_PITCH_MODEL_PATH,
        *,
        imgsz: int = 1280,
        detection_confidence: float = 0.30,
        keypoint_confidence: float = 0.50,
        device: Optional[str] = None,
        model: Any = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.imgsz = int(imgsz)
        self.detection_confidence = float(detection_confidence)
        self.keypoint_confidence = float(keypoint_confidence)
        self.device = device

        if self.imgsz <= 0:
            raise ValueError("imgsz must be positive.")
        if not 0.0 <= self.detection_confidence <= 1.0:
            raise ValueError("detection_confidence must be in [0, 1].")
        if not 0.0 <= self.keypoint_confidence <= 1.0:
            raise ValueError("keypoint_confidence must be in [0, 1].")

        if model is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f"Pitch-keypoint weights not found: {self.model_path}"
                )
            try:
                from ultralytics import YOLO
            except ImportError as error:
                raise ImportError(
                    "Pitch-keypoint detection requires Ultralytics. "
                    "Install it with: pip install ultralytics"
                ) from error
            self.model = YOLO(str(self.model_path))
        else:
            self.model = model

        self.last_detected_keypoints: dict[int, Tuple[float, float, float]] = {}

    @staticmethod
    def _to_numpy(value: Any) -> Optional[np.ndarray]:
        if value is None:
            return None
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()
        return np.asarray(value)

    def __call__(
        self,
        frame: np.ndarray,
        frame_index: int,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        del frame_index  # The detector is stateless across video frames.
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.size == 0:
            raise ValueError("frame must be a non-empty BGR image.")

        self.last_detected_keypoints = {}
        prediction_kwargs = {
            "source": frame,
            "imgsz": self.imgsz,
            "conf": self.detection_confidence,
            "verbose": False,
        }
        if self.device is not None:
            prediction_kwargs["device"] = self.device

        results = self.model.predict(**prediction_kwargs)
        self.last_detected_keypoints = {}
        if not results:
            return None

        result = results[0]
        keypoints_result = getattr(result, "keypoints", None)
        if keypoints_result is None:
            return None

        keypoints_xy = self._to_numpy(getattr(keypoints_result, "xy", None))
        if keypoints_xy is None:
            return None
        if keypoints_xy.ndim == 2:
            keypoints_xy = keypoints_xy[np.newaxis, ...]
        if (
            keypoints_xy.ndim != 3
            or keypoints_xy.shape[2] != 2
            or keypoints_xy.shape[1] != len(PITCH_KEYPOINTS_M)
        ):
            raise ValueError(
                "Pitch model must return keypoints with shape (N, 32, 2); "
                f"received {keypoints_xy.shape}. Check that the supplied weights "
                "are the 32-keypoint Roboflow soccer pitch model."
            )

        # YOLO can return a valid keypoint tensor with zero detected instances.
        # Handle that case before selecting an instance with argmax.
        if keypoints_xy.shape[0] == 0:
            return None

        keypoint_conf = self._to_numpy(getattr(keypoints_result, "conf", None))
        if keypoint_conf is None:
            keypoint_conf = np.ones(keypoints_xy.shape[:2], dtype=np.float32)
        elif keypoint_conf.ndim == 1:
            keypoint_conf = keypoint_conf[np.newaxis, ...]
        if keypoint_conf.shape != keypoints_xy.shape[:2]:
            raise ValueError("Keypoint confidence shape does not match keypoint coordinates.")

        # A pose model may emit more than one pitch instance. Use the one with
        # the highest object confidence, keeping its keypoint indices intact.
        instance_index = 0
        boxes = getattr(result, "boxes", None)
        box_conf = self._to_numpy(getattr(boxes, "conf", None))
        if box_conf is not None and box_conf.size > 0 and box_conf.size == keypoints_xy.shape[0]:
            flat_conf = box_conf.reshape(-1)
            finite_conf = np.isfinite(flat_conf)
            if np.any(finite_conf):
                safe_conf = np.where(finite_conf, flat_conf, -np.inf)
                instance_index = int(np.argmax(safe_conf))

        points = np.asarray(keypoints_xy[instance_index], dtype=np.float32)
        confidences = np.asarray(keypoint_conf[instance_index], dtype=np.float32)
        height, width = frame.shape[:2]
        valid = (
            np.isfinite(points).all(axis=1)
            & np.isfinite(confidences)
            & (confidences >= self.keypoint_confidence)
            & (points[:, 0] >= 0.0)
            & (points[:, 0] < width)
            & (points[:, 1] >= 0.0)
            & (points[:, 1] < height)
        )
        indices = np.flatnonzero(valid)
        if len(indices) < MIN_VISIBLE_KEYPOINTS:
            return None

        image_points = points[indices].astype(np.float32)
        pitch_points = PITCH_KEYPOINTS_M[indices].astype(np.float32)
        self.last_detected_keypoints = {
            int(index): (
                float(points[index, 0]),
                float(points[index, 1]),
                float(confidences[index]),
            )
            for index in indices
        }
        return image_points, pitch_points

    def draw_overlay(self, frame: np.ndarray) -> None:
        """Draw only confidence-filtered landmark vertices for debugging.

        Roboflow's tutorial visualizes filtered keypoints as vertices. It does
        not connect transient detections into line segments, which can produce
        misleading flickering geometry when individual landmarks are absent.
        """

        for x, y, confidence in self.last_detected_keypoints.values():
            point = (int(round(x)), int(round(y)))
            cv2.circle(frame, point, 5, (0, 255, 255), -1, cv2.LINE_AA)

