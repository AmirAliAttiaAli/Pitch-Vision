import numpy as np

from src.pitch_keypoint_detector import PitchKeypointDetector


class FakeModel:
    def predict(self, **kwargs):
        keypoints = type(
            "Keypoints",
            (),
            {
                "xy": np.empty((0, 32, 2), dtype=np.float32),
                "conf": np.empty((0, 32), dtype=np.float32),
            },
        )()
        boxes = type("Boxes", (), {"conf": np.empty((0,), dtype=np.float32)})()
        result = type("Result", (), {"keypoints": keypoints, "boxes": boxes})()
        return [result]


def test_detector_returns_none_when_model_returns_zero_instances():
    detector = PitchKeypointDetector(model=FakeModel())
    frame = np.zeros((576, 1024, 3), dtype=np.uint8)

    assert detector(frame, 0) is None
    assert detector.last_detected_keypoints == {}
