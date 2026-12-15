from types import SimpleNamespace

import numpy as np

from src.pitch_keypoint_detector import (
    PITCH_KEYPOINTS_M,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    PitchKeypointDetector,
)
from src.pitch_calibration import CalibrationConfig


class FakeModel:
    def __init__(self, result):
        self.result = result

    def predict(self, **kwargs):
        return [self.result]


def _result(points, confidences, box_conf=None):
    keypoints = SimpleNamespace(
        xy=points,
        conf=confidences,
    )
    boxes = SimpleNamespace(
        conf=np.asarray([] if box_conf is None else box_conf, dtype=np.float32)
    )
    return SimpleNamespace(keypoints=keypoints, boxes=boxes)


def test_robo_flow_configuration_geometry_matches_blog_defaults():
    assert PITCH_LENGTH_M == 120.0
    assert PITCH_WIDTH_M == 70.0
    assert CalibrationConfig().pitch_length_m == 120.0
    assert CalibrationConfig().pitch_width_m == 70.0

    # Roboflow SoccerPitchConfiguration vertices, converted from cm to m.
    assert np.allclose(PITCH_KEYPOINTS_M[0], (0.0, 0.0))
    assert np.allclose(PITCH_KEYPOINTS_M[9], (20.15, 14.5))
    assert np.allclose(PITCH_KEYPOINTS_M[13], (60.0, 0.0))
    assert np.allclose(PITCH_KEYPOINTS_M[29], (120.0, 70.0))


def test_detector_filters_landmarks_using_inclusive_confidence_threshold():
    points = np.zeros((1, 32, 2), dtype=np.float32)
    confidences = np.zeros((1, 32), dtype=np.float32)

    indices = [0, 6, 13, 29]
    points[0, indices] = [
        (100, 100),
        (220, 150),
        (500, 120),
        (900, 500),
    ]
    confidences[0, indices] = [0.9, 0.8, 0.7, 0.6]

    # Exactly 0.5 is included because the threshold is inclusive.
    points[0, 1] = (50, 50)
    confidences[0, 1] = 0.5

    detector = PitchKeypointDetector(
        model=FakeModel(_result(points, confidences)),
    )
    detected = detector(np.zeros((576, 1024, 3), dtype=np.uint8), 0)

    assert detected is not None

    image_points, pitch_points = detected

    expected_indices = [0, 1, 6, 13, 29]

    assert image_points.shape == (5, 2)
    assert np.allclose(pitch_points, PITCH_KEYPOINTS_M[expected_indices])
    assert 1 in detector.last_detected_keypoints
    
def test_detector_returns_none_when_model_has_zero_pitch_instances():
    points = np.empty((0, 32, 2), dtype=np.float32)
    confidences = np.empty((0, 32), dtype=np.float32)
    detector = PitchKeypointDetector(
        model=FakeModel(_result(points, confidences, box_conf=[])),
    )

    assert detector(np.zeros((576, 1024, 3), dtype=np.uint8), 0) is None
