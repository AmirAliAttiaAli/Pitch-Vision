from types import SimpleNamespace

import cv2
import numpy as np

from src.pitch_calibration import estimate_pitch_homography
from src.pitch_keypoint_detector import (
    PITCH_KEYPOINTS_M,
    PitchKeypointDetector,
)


class FakeModel:
    def __init__(self, result):
        self.result = result
        self.last_kwargs = None

    def predict(self, **kwargs):
        self.last_kwargs = kwargs
        return [self.result]


def make_result(points, confidences=None, box_confidence=0.9):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim == 2:
        points = points[None, ...]
    if confidences is not None:
        confidences = np.asarray(confidences, dtype=np.float32)
        if confidences.ndim == 1:
            confidences = confidences[None, ...]
    keypoints = SimpleNamespace(xy=points, conf=confidences)
    boxes = SimpleNamespace(conf=np.asarray([box_confidence], dtype=np.float32))
    return SimpleNamespace(keypoints=keypoints, boxes=boxes)


def test_detector_returns_only_confident_visible_landmarks():
    points = np.full((32, 2), 0.0, dtype=np.float32)
    points[:, 0] = np.linspace(50, 900, 32)
    points[:, 1] = np.linspace(40, 500, 32)
    confidences = np.full(32, 0.9, dtype=np.float32)
    confidences[1] = 0.1
    confidences[2] = 0.2  # Threshold is inclusive.

    model = FakeModel(make_result(points, confidences))
    detector = PitchKeypointDetector(model=model, keypoint_confidence=0.2)
    correspondences = detector(np.zeros((576, 1024, 3), dtype=np.uint8), 0)

    assert correspondences is not None
    image_points, pitch_points = correspondences
    assert image_points.shape == (31, 2)
    assert pitch_points.shape == (31, 2)
    assert 1 not in detector.last_detected_keypoints
    assert 2 in detector.last_detected_keypoints
    assert np.allclose(pitch_points, PITCH_KEYPOINTS_M[np.arange(32) != 1])
    assert model.last_kwargs["imgsz"] == 1280
    assert model.last_kwargs["verbose"] is False


def test_detector_returns_none_when_fewer_than_four_keypoints_are_visible():
    points = np.zeros((32, 2), dtype=np.float32)
    points[:3] = [(100, 100), (200, 100), (150, 200)]
    confidences = np.zeros(32, dtype=np.float32)
    confidences[:3] = 0.95

    detector = PitchKeypointDetector(model=FakeModel(make_result(points, confidences)))
    assert detector(np.zeros((576, 1024, 3), dtype=np.uint8), 0) is None
    assert detector.last_detected_keypoints == {}


def test_detector_ignores_out_of_frame_keypoints():
    points = np.zeros((32, 2), dtype=np.float32)
    points[:5] = [(-1, 20), (20, -1), (1024, 200), (200, 576), (500, 300)]
    confidences = np.zeros(32, dtype=np.float32)
    confidences[:5] = 0.95
    # Add three valid landmarks to meet the homography minimum.
    points[5:8] = [(100, 100), (300, 200), (800, 400)]
    confidences[5:8] = 0.95

    detector = PitchKeypointDetector(model=FakeModel(make_result(points, confidences)))
    result = detector(np.zeros((576, 1024, 3), dtype=np.uint8), 0)

    assert result is not None
    image_points, _ = result
    assert len(image_points) == 4


def test_detector_returns_none_when_model_has_no_pose_result():
    result = SimpleNamespace(keypoints=None, boxes=None)
    detector = PitchKeypointDetector(model=FakeModel(result))
    assert detector(np.zeros((576, 1024, 3), dtype=np.uint8), 0) is None


def test_pitch_template_produces_a_valid_metric_homography():
    pitch_points = PITCH_KEYPOINTS_M.astype(np.float32)
    pitch_to_image = np.asarray(
        [[5.0, 0.1, 100.0], [0.1, 4.0, 60.0], [0.0003, 0.0001, 1.0]],
        dtype=np.float32,
    )
    image_points = cv2.perspectiveTransform(
        pitch_points.reshape(-1, 1, 2), pitch_to_image,
    ).reshape(-1, 2)

    result = estimate_pitch_homography(image_points, pitch_points)

    assert result.calibrated
    assert result.inlier_count == 32
    assert result.calibration_confidence >= 0.30
