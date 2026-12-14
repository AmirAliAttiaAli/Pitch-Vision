"""Smoke tests for Member 3 pitch calibration and spatial analytics."""

import numpy as np

from src.pitch_calibration import (
    CalibrationConfig,
    PitchCalibrator,
    calculate_reprojection_error,
    estimate_pitch_homography,
    line_intersection,
)
from src.spatial_analytics import (
    PlayerObservation,
    generate_occupancy_heatmap,
    infer_formations,
)


def synthetic_correspondences(offset=(0.0, 0.0)):
    image_points = np.array(
        [[0, 0], [500, 0], [500, 300], [0, 300], [250, 150]],
        dtype=np.float32,
    )
    pitch_points = np.array(
        [[0, 0], [100, 0], [100, 60], [0, 60], [50, 30]],
        dtype=np.float32,
    )
    pitch_points += np.asarray(offset, dtype=np.float32)
    return image_points, pitch_points


def test_homography_projection_and_reprojection_error():
    image_points, pitch_points = synthetic_correspondences()
    result = estimate_pitch_homography(image_points, pitch_points)

    assert result.calibrated
    assert result.homography is not None
    assert result.calibration_confidence > 0.8
    assert result.inlier_count == len(image_points)
    assert calculate_reprojection_error(result.homography, image_points, pitch_points) < 1e-3

    # RANSAC should reject an incorrect image-to-pitch correspondence.
    outlier_image = np.vstack([image_points, [[350.0, 230.0]]])
    outlier_pitch = np.vstack([pitch_points, [[12.0, 55.0]]])
    robust_result = estimate_pitch_homography(outlier_image, outlier_pitch)
    assert robust_result.calibrated
    assert robust_result.inlier_count == len(image_points)

    calibrator = PitchCalibrator()
    calibrator.update(image_points, pitch_points)
    projected = calibrator.project_footpoint((190, 80, 210, 100))
    assert projected is not None
    assert np.allclose(projected, (40.0, 20.0), atol=1e-3)


def test_uncalibrated_and_low_confidence_fallback():
    calibrator = PitchCalibrator()
    assert calibrator.project_footpoint((10, 10, 30, 50)) is None

    image_points, pitch_points = synthetic_correspondences()
    result = calibrator.update(image_points[:3], pitch_points[:3])
    assert not result.calibrated
    assert result.reset_reason == "insufficient_keypoints"
    assert calibrator.project_footpoint((10, 10, 30, 50)) is None

    image_points, pitch_points = synthetic_correspondences()
    calibrator.update(image_points, pitch_points)
    invalid = calibrator.update([1.0, 2.0], [3.0, 4.0])
    assert not invalid.calibrated
    assert invalid.reset_reason.startswith("invalid_keypoints:")
    assert calibrator.project_footpoint((10, 10, 30, 50)) is None


def test_scene_cut_resets_smoothing_and_homography():
    config = CalibrationConfig(smoothing_alpha=0.1, scene_cut_threshold=0.4)
    calibrator = PitchCalibrator(config)
    image_points, pitch_points_a = synthetic_correspondences()
    _, pitch_points_b = synthetic_correspondences(offset=(4.0, 3.0))
    red_frame = np.zeros((120, 200, 3), dtype=np.uint8)
    red_frame[:, :] = (0, 0, 255)
    blue_frame = np.zeros((120, 200, 3), dtype=np.uint8)
    blue_frame[:, :] = (255, 0, 0)

    first = calibrator.update(image_points, pitch_points_a, frame=red_frame)
    assert first.calibrated
    second = calibrator.update(image_points, pitch_points_b, frame=blue_frame)
    assert second.calibrated
    assert second.reset_reason == "scene_cut_recalibrated"

    # A scene cut must use the new estimate directly, not blend it with the old one.
    transformed = calibrator.project_points([[250.0, 150.0]])
    assert transformed is not None
    assert np.allclose(transformed[0], (54.0, 33.0), atol=1e-2)

    missing = calibrator.update(None, None, frame=red_frame)
    assert not missing.calibrated
    assert missing.reset_reason == "scene_cut"


def test_windowed_formation_inference_and_coverage_filter():
    observations = []
    x_positions = [20.0] * 4 + [50.0] * 3 + [80.0] * 3
    for frame_index in (0, 10, 20):
        for track_id, pitch_x in enumerate(x_positions):
            observations.append(PlayerObservation(
                frame_index=frame_index,
                track_id=track_id,
                team_id=0,
                pitch_x=pitch_x,
                pitch_y=8.0 + track_id * 5.0,
                calibration_confidence=0.95,
            ))
        observations.append(PlayerObservation(
            frame_index=frame_index,
            track_id="gk",
            team_id=0,
            pitch_x=5.0,
            pitch_y=34.0,
            calibration_confidence=0.95,
            role="goalkeeper",
        ))

    results = infer_formations(
        observations,
        window_size_frames=30,
        min_frames=3,
        min_players=7,
        min_player_coverage=0.6,
        attacking_directions={0: 1},
    )
    assert len(results) == 1
    assert results[0].formation == "1-4-3-3"
    assert results[0].line_counts == (4, 3, 3)
    assert results[0].goalkeeper_count == 1
    assert results[0].line_order == "defence_to_attack"

    low_confidence = [
        PlayerObservation(o.frame_index, o.track_id, o.team_id, o.pitch_x, o.pitch_y, 0.05, o.role)
        for o in observations
    ]
    assert infer_formations(low_confidence, window_size_frames=30, min_frames=3) == []


def test_occupancy_heatmap_shape_normalization_and_empty_input():
    points = np.array([[10.0, 10.0], [10.0, 10.0], [90.0, 60.0], [200.0, 10.0]])
    heatmap = generate_occupancy_heatmap(points, x_bins=50, y_bins=30)
    assert heatmap.shape == (30, 50)
    assert np.isclose(float(heatmap.max()), 1.0)
    assert np.count_nonzero(heatmap) > 0

    empty = generate_occupancy_heatmap([], x_bins=12, y_bins=8)
    assert empty.shape == (8, 12)
    assert np.count_nonzero(empty) == 0


def test_homography_temporal_smoothing_without_scene_cut():
    calibrator = PitchCalibrator(CalibrationConfig(smoothing_alpha=0.35))
    image_points, pitch_points_a = synthetic_correspondences()
    _, pitch_points_b = synthetic_correspondences(offset=(4.0, 3.0))
    calibrator.update(image_points, pitch_points_a)
    calibrator.update(image_points, pitch_points_b)

    projected = calibrator.project_points([[250.0, 150.0]])
    assert projected is not None
    assert np.allclose(projected[0], (51.4, 31.05), atol=1e-2)


def test_line_intersection_for_pitch_landmark_keypoints():
    intersection = line_intersection(((0, 0), (10, 10)), ((0, 10), (10, 0)))
    assert intersection is not None
    assert np.allclose(intersection, (5.0, 5.0))
    assert line_intersection(((0, 0), (10, 0)), ((0, 2), (10, 2))) is None


def test_formation_windows_with_poor_player_coverage_are_skipped():
    observations = []
    for frame_index in (0, 10, 20):
        for track_id in range(6):
            observations.append(PlayerObservation(
                frame_index=frame_index,
                track_id=track_id,
                team_id=1,
                pitch_x=20.0 + (track_id % 3) * 30.0,
                pitch_y=10.0 + track_id * 7.0,
                calibration_confidence=0.9,
            ))
    assert infer_formations(
        observations,
        window_size_frames=30,
        min_frames=3,
        min_players=7,
        min_player_coverage=0.6,
    ) == []


def test_scene_cut_check_preserves_calibration_without_cut_and_resets_on_cut():
    calibrator = PitchCalibrator(
        CalibrationConfig(scene_cut_threshold=0.4)
    )
    image_points, pitch_points = synthetic_correspondences()
    red_frame = np.zeros((120, 200, 3), dtype=np.uint8)
    red_frame[:, :] = (0, 0, 255)
    blue_frame = np.zeros((120, 200, 3), dtype=np.uint8)
    blue_frame[:, :] = (255, 0, 0)

    assert calibrator.update(image_points, pitch_points, frame=red_frame).calibrated
    assert calibrator.check_scene_cut(red_frame) is False
    assert calibrator.calibrated
    assert calibrator.check_scene_cut(blue_frame) is True
    assert not calibrator.calibrated


def test_calibration_survives_two_bad_frames_then_expires():
    calibrator = PitchCalibrator(CalibrationConfig(max_dropout_frames=2))
    image_points, pitch_points = synthetic_correspondences()

    assert calibrator.update(image_points, pitch_points).calibrated

    first_dropout = calibrator.update(image_points[:3], pitch_points[:3])
    assert first_dropout.calibrated
    assert first_dropout.reset_reason.startswith("temporary_dropout:")

    second_dropout = calibrator.update(None, None)
    assert second_dropout.calibrated
    assert second_dropout.reset_reason == "temporary_dropout:missing_keypoints"

    third_dropout = calibrator.update(None, None)
    assert not third_dropout.calibrated
    assert third_dropout.reset_reason == "missing_keypoints"
