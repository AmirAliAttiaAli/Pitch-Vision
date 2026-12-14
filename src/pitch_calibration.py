"""Pitch-plane calibration and player footpoint projection.

The module deliberately does not detect pitch markings. A caller supplies matched
image-space keypoints and metric pitch-space keypoints (for example, intersections
of detected lines with known pitch landmarks). This keeps calibration independent
from the existing player detection/tracking pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


# Roboflow SoccerPitchConfiguration defaults: 12000 x 7000 cm.
# Keep calibration in metres to make reprojection thresholds and analytics readable.
DEFAULT_PITCH_LENGTH_M = 120.0
DEFAULT_PITCH_WIDTH_M = 70.0
MIN_HOMOGRAPHY_POINTS = 4


@dataclass(frozen=True)
class CalibrationConfig:
    """Tunable pitch calibration and temporal-stability settings."""

    pitch_length_m: float = DEFAULT_PITCH_LENGTH_M
    pitch_width_m: float = DEFAULT_PITCH_WIDTH_M
    ransac_reprojection_threshold_m: float = 2.0
    max_reprojection_error_m: float = 4.0
    min_inlier_ratio: float = 0.50
    min_confidence: float = 0.30
    smoothing_alpha: float = 0.35
    scene_cut_threshold: float = 0.55
    max_dropout_frames: int = 2
    histogram_bins: Tuple[int, int] = (32, 32)

    def __post_init__(self) -> None:
        if self.pitch_length_m <= 0 or self.pitch_width_m <= 0:
            raise ValueError("Pitch dimensions must be positive.")
        if self.ransac_reprojection_threshold_m <= 0:
            raise ValueError("RANSAC threshold must be positive.")
        if self.max_reprojection_error_m <= 0:
            raise ValueError("Maximum reprojection error must be positive.")
        if not 0.0 <= self.min_inlier_ratio <= 1.0:
            raise ValueError("min_inlier_ratio must be in [0, 1].")
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1].")
        if not 0.0 < self.smoothing_alpha <= 1.0:
            raise ValueError("smoothing_alpha must be in (0, 1].")
        if not 0.0 <= self.scene_cut_threshold <= 1.0:
            raise ValueError("scene_cut_threshold must be in [0, 1].")
        if self.max_dropout_frames < 0:
            raise ValueError("max_dropout_frames must be non-negative.")


@dataclass(frozen=True)
class ReprojectionMetrics:
    """Reprojection error summary, measured in metric pitch coordinates."""

    errors_m: np.ndarray
    mean_error_m: float
    median_error_m: float
    max_error_m: float


@dataclass(frozen=True)
class CalibrationResult:
    """Result from one calibration update."""

    homography: Optional[np.ndarray]
    calibration_confidence: float
    inlier_ratio: float = 0.0
    mean_reprojection_error_m: Optional[float] = None
    inlier_count: int = 0
    correspondence_count: int = 0
    reset_reason: Optional[str] = None

    @property
    def calibrated(self) -> bool:
        return self.homography is not None and self.calibration_confidence > 0.0


@dataclass(frozen=True)
class FootpointProjection:
    """Projected player footpoint and confidence for one bounding box."""

    pitch_x: float
    pitch_y: float
    confidence: float


def _as_points(points: Sequence[Sequence[float]], name: str) -> np.ndarray:
    """Validate and normalize an input point collection to an N x 2 float array."""

    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2).")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite coordinates.")
    return array


def calculate_reprojection_metrics(
    homography: np.ndarray,
    image_points: Sequence[Sequence[float]],
    pitch_points: Sequence[Sequence[float]],
) -> ReprojectionMetrics:
    """Calculate per-keypoint and aggregate reprojection errors in metres."""

    source = _as_points(image_points, "image_points")
    target = _as_points(pitch_points, "pitch_points")
    if source.shape != target.shape:
        raise ValueError("image_points and pitch_points must have matching shapes.")
    if source.shape[0] == 0:
        raise ValueError("At least one point correspondence is required.")

    matrix = np.asarray(homography, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("homography must be a finite 3 x 3 matrix.")

    projected = cv2.perspectiveTransform(source.astype(np.float32).reshape(-1, 1, 2), matrix)
    projected = projected.reshape(-1, 2).astype(np.float64)
    errors = np.linalg.norm(projected - target, axis=1)
    return ReprojectionMetrics(
        errors_m=errors,
        mean_error_m=float(np.mean(errors)),
        median_error_m=float(np.median(errors)),
        max_error_m=float(np.max(errors)),
    )


def calculate_reprojection_error(
    homography: np.ndarray,
    image_points: Sequence[Sequence[float]],
    pitch_points: Sequence[Sequence[float]],
) -> float:
    """Return mean point reprojection error in metres."""

    return calculate_reprojection_metrics(homography, image_points, pitch_points).mean_error_m


def line_intersection(
    line_a: Sequence[Sequence[float]],
    line_b: Sequence[Sequence[float]],
) -> Optional[Tuple[float, float]]:
    """Return the intersection of two finite-endpoint lines, or ``None`` if parallel.

    Each line is represented by two image points. The returned point can be used
    as an image-space pitch keypoint when its corresponding pitch landmark is known.
    """

    a = _as_points(line_a, "line_a")
    b = _as_points(line_b, "line_b")
    if a.shape != (2, 2) or b.shape != (2, 2):
        raise ValueError("Each line must contain exactly two 2D endpoints.")

    p1, p2 = a
    p3, p4 = b
    denominator = (p1[0] - p2[0]) * (p3[1] - p4[1]) - (p1[1] - p2[1]) * (p3[0] - p4[0])
    if abs(float(denominator)) < 1e-10:
        return None

    determinant_a = p1[0] * p2[1] - p1[1] * p2[0]
    determinant_b = p3[0] * p4[1] - p3[1] * p4[0]
    x = (determinant_a * (p3[0] - p4[0]) - (p1[0] - p2[0]) * determinant_b) / denominator
    y = (determinant_a * (p3[1] - p4[1]) - (p1[1] - p2[1]) * determinant_b) / denominator
    if not np.isfinite(x) or not np.isfinite(y):
        return None
    return float(x), float(y)


def _geometry_quality(points: np.ndarray) -> float:
    """Estimate whether source keypoints span a useful 2D area."""

    if len(points) < MIN_HOMOGRAPHY_POINTS:
        return 0.0
    hull = cv2.convexHull(points.astype(np.float32))
    hull_area = float(cv2.contourArea(hull))
    x_span = float(np.ptp(points[:, 0]))
    y_span = float(np.ptp(points[:, 1]))
    bounding_area = x_span * y_span
    if bounding_area <= 1e-8:
        return 0.0
    # Ratios near one indicate that points span their bounding rectangle well.
    return float(np.clip(hull_area / bounding_area, 0.0, 1.0))


def estimate_pitch_homography(
    image_points: Sequence[Sequence[float]],
    pitch_points: Sequence[Sequence[float]],
    config: Optional[CalibrationConfig] = None,
) -> CalibrationResult:
    """Estimate image-to-pitch homography with RANSAC and score its reliability.

    ``image_points`` and ``pitch_points`` must contain corresponding points, with
    pitch coordinates expressed in metres (origin at a pitch corner).
    """

    settings = config or CalibrationConfig()
    source = _as_points(image_points, "image_points")
    target = _as_points(pitch_points, "pitch_points")
    if source.shape != target.shape:
        raise ValueError("image_points and pitch_points must have matching shapes.")
    if len(source) < MIN_HOMOGRAPHY_POINTS:
        return CalibrationResult(None, 0.0, reset_reason="insufficient_keypoints", correspondence_count=len(source))

    try:
        homography, mask = cv2.findHomography(
            source.astype(np.float32),
            target.astype(np.float32),
            method=cv2.RANSAC,
            ransacReprojThreshold=settings.ransac_reprojection_threshold_m,
        )
    except cv2.error:
        return CalibrationResult(None, 0.0, reset_reason="homography_estimation_failed", correspondence_count=len(source))
    if homography is None or mask is None or not np.all(np.isfinite(homography)):
        return CalibrationResult(None, 0.0, reset_reason="homography_estimation_failed", correspondence_count=len(source))

    inlier_mask = mask.reshape(-1).astype(bool)
    inlier_count = int(np.count_nonzero(inlier_mask))
    inlier_ratio = inlier_count / len(source)
    if inlier_count < MIN_HOMOGRAPHY_POINTS or inlier_ratio < settings.min_inlier_ratio:
        return CalibrationResult(
            None,
            0.0,
            inlier_ratio=inlier_ratio,
            inlier_count=inlier_count,
            correspondence_count=len(source),
            reset_reason="too_few_ransac_inliers",
        )

    try:
        metrics = calculate_reprojection_metrics(homography, source[inlier_mask], target[inlier_mask])
    except (ValueError, cv2.error):
        return CalibrationResult(None, 0.0, reset_reason="invalid_reprojection", correspondence_count=len(source))

    geometry_quality = _geometry_quality(source[inlier_mask])
    error_quality = float(np.exp(-metrics.mean_error_m / settings.max_reprojection_error_m))
    confidence = float(np.clip(inlier_ratio * error_quality * geometry_quality, 0.0, 1.0))

    if confidence < settings.min_confidence:
        return CalibrationResult(
            None,
            confidence,
            inlier_ratio=inlier_ratio,
            mean_reprojection_error_m=metrics.mean_error_m,
            inlier_count=inlier_count,
            correspondence_count=len(source),
            reset_reason="low_calibration_confidence",
        )

    return CalibrationResult(
        homography=homography.astype(np.float64),
        calibration_confidence=confidence,
        inlier_ratio=inlier_ratio,
        mean_reprojection_error_m=metrics.mean_error_m,
        inlier_count=inlier_count,
        correspondence_count=len(source),
    )


def smooth_homography(
    previous: np.ndarray,
    current: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Exponential smoothing of consecutive homographies after scale alignment."""

    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1].")
    previous_matrix = np.asarray(previous, dtype=np.float64).copy()
    current_matrix = np.asarray(current, dtype=np.float64).copy()
    if previous_matrix.shape != (3, 3) or current_matrix.shape != (3, 3):
        raise ValueError("Both homographies must have shape (3, 3).")
    if not np.all(np.isfinite(previous_matrix)) or not np.all(np.isfinite(current_matrix)):
        raise ValueError("Homographies must contain only finite values.")

    def normalize(matrix: np.ndarray) -> np.ndarray:
        if abs(float(matrix[2, 2])) > 1e-9:
            return matrix / matrix[2, 2]
        norm = float(np.linalg.norm(matrix))
        return matrix / norm if norm > 1e-12 else matrix

    previous_matrix = normalize(previous_matrix)
    current_matrix = normalize(current_matrix)
    if float(np.sum(previous_matrix * current_matrix)) < 0.0:
        current_matrix *= -1.0
    blended = (1.0 - alpha) * previous_matrix + alpha * current_matrix
    if not np.all(np.isfinite(blended)) or abs(float(np.linalg.det(blended))) < 1e-12:
        return normalize(current_matrix)
    return normalize(blended)


class PitchCalibrator:
    """Stateful per-frame calibrator with smoothing and scene-cut invalidation."""

    def __init__(self, config: Optional[CalibrationConfig] = None) -> None:
        self.config = config or CalibrationConfig()
        self._homography: Optional[np.ndarray] = None
        self._confidence: float = 0.0
        self._previous_histogram: Optional[np.ndarray] = None
        self._dropout_frames = 0
        self.last_result = CalibrationResult(None, 0.0, reset_reason="not_calibrated")

    @property
    def homography(self) -> Optional[np.ndarray]:
        """Return a defensive copy of the active homography, if calibrated."""

        return None if self._homography is None else self._homography.copy()

    @property
    def confidence(self) -> float:
        """Current calibration confidence in the range [0, 1]."""

        return self._confidence

    @property
    def calibrated(self) -> bool:
        return self._homography is not None and self._confidence >= self.config.min_confidence

    def reset(self, reason: str = "manual_reset", clear_scene_history: bool = False) -> None:
        """Invalidate the current transform so it cannot leak across a cut."""

        self._homography = None
        self._confidence = 0.0
        self._dropout_frames = 0
        if clear_scene_history:
            self._previous_histogram = None
        self.last_result = CalibrationResult(None, 0.0, reset_reason=reason)

    def _frame_histogram(self, frame: np.ndarray) -> np.ndarray:
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("frame must be a non-empty BGR image.")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must have shape (height, width, 3).")
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist(
            [hsv],
            [0, 1],
            None,
            list(self.config.histogram_bins),
            [0, 180, 0, 256],
        )
        cv2.normalize(histogram, histogram, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
        return histogram

    def _detect_scene_cut(self, frame: Optional[np.ndarray]) -> bool:
        if frame is None:
            return False
        current_histogram = self._frame_histogram(frame)
        is_cut = False
        if self._previous_histogram is not None:
            distance = cv2.compareHist(
                self._previous_histogram,
                current_histogram,
                cv2.HISTCMP_BHATTACHARYYA,
            )
            is_cut = bool(distance >= self.config.scene_cut_threshold)
        self._previous_histogram = current_histogram
        return is_cut

    def check_scene_cut(self, frame: np.ndarray) -> bool:
        """Update scene history and invalidate calibration if the view cuts.

        This is used on frames where the landmark detector temporarily returns
        no points. It allows a short detector dropout without discarding a valid
        homography, while still preventing a transform from leaking across cuts.
        """

        is_cut = self._detect_scene_cut(frame)
        if is_cut:
            self.reset(reason="scene_cut")
        return is_cut

    def _handle_dropout(self, reason: str) -> CalibrationResult:
        """Keep the last valid transform briefly during detector dropouts.

        A temporary loss of landmarks or a rejected estimate is common in
        broadcast footage. Retaining the last transform for a small, bounded
        number of processed frames avoids flicker. Scene cuts and malformed
        inputs still invalidate calibration immediately.
        """
        self._dropout_frames += 1
        if (
            self._homography is not None
            and self._confidence >= self.config.min_confidence
            and self._dropout_frames <= self.config.max_dropout_frames
        ):
            previous = self.last_result
            self.last_result = CalibrationResult(
                homography=self._homography.copy(),
                calibration_confidence=self._confidence,
                inlier_ratio=previous.inlier_ratio,
                mean_reprojection_error_m=previous.mean_reprojection_error_m,
                inlier_count=previous.inlier_count,
                correspondence_count=previous.correspondence_count,
                reset_reason=f"temporary_dropout:{reason}",
            )
            return self.last_result

        self.reset(reason=reason)
        return self.last_result

    def update(
        self,
        image_points: Optional[Sequence[Sequence[float]]],
        pitch_points: Optional[Sequence[Sequence[float]]],
        frame: Optional[np.ndarray] = None,
    ) -> CalibrationResult:
        """Update calibration, tolerating a bounded number of bad frames.

        A detected scene cut clears calibration immediately. Missing or
        geometrically poor keypoints retain the previous transform for at most
        ``config.max_dropout_frames`` consecutive processed frames.
        """
        try:
            scene_cut = self._detect_scene_cut(frame)
        except (ValueError, cv2.error) as error:
            self.reset(reason=f"invalid_frame:{error}")
            return self.last_result

        if scene_cut:
            self.reset(reason="scene_cut")
            if image_points is None or pitch_points is None:
                return self.last_result

        if image_points is None or pitch_points is None:
            return self._handle_dropout("missing_keypoints")

        try:
            estimate = estimate_pitch_homography(image_points, pitch_points, self.config)
        except (ValueError, cv2.error) as error:
            # A malformed provider result is not treated as a temporary
            # detection dropout: it indicates an invalid input contract.
            self.reset(reason=f"invalid_keypoints:{error}")
            return self.last_result

        if not estimate.calibrated:
            return self._handle_dropout(
                estimate.reset_reason or "low_calibration_confidence"
            )

        estimated_homography = estimate.homography
        if self._homography is not None:
            estimated_homography = smooth_homography(
                self._homography,
                estimated_homography,
                self.config.smoothing_alpha,
            )

        self._homography = estimated_homography
        self._confidence = estimate.calibration_confidence
        self._dropout_frames = 0
        self.last_result = CalibrationResult(
            homography=self._homography.copy(),
            calibration_confidence=self._confidence,
            inlier_ratio=estimate.inlier_ratio,
            mean_reprojection_error_m=estimate.mean_reprojection_error_m,
            inlier_count=estimate.inlier_count,
            correspondence_count=estimate.correspondence_count,
            reset_reason="scene_cut_recalibrated" if scene_cut else None,
        )
        return self.last_result

    def project_points(
        self,
        image_points: Sequence[Sequence[float]],
        min_confidence: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        """Project N image points to metric pitch coordinates, or return ``None``."""

        threshold = self.config.min_confidence if min_confidence is None else min_confidence
        if not self.calibrated or self._confidence < threshold or self._homography is None:
            return None
        points = _as_points(image_points, "image_points")
        if len(points) == 0:
            return np.empty((0, 2), dtype=np.float64)
        projected = cv2.perspectiveTransform(
            points.astype(np.float32).reshape(-1, 1, 2),
            self._homography,
        )
        projected = projected.reshape(-1, 2).astype(np.float64)
        if not np.all(np.isfinite(projected)):
            return None
        return projected

    def project_footpoint_with_confidence(
        self,
        bbox: Sequence[float],
        min_confidence: Optional[float] = None,
    ) -> Optional[FootpointProjection]:
        """Project a player bbox footpoint: ``((x1+x2)/2, y2)``."""

        box = np.asarray(bbox, dtype=np.float64)
        if box.shape != (4,) or not np.all(np.isfinite(box)):
            raise ValueError("bbox must contain finite (x1, y1, x2, y2) coordinates.")
        footpoint = ((box[0] + box[2]) / 2.0, box[3])
        projected = self.project_points([footpoint], min_confidence=min_confidence)
        if projected is None:
            return None
        pitch_x, pitch_y = projected[0]
        return FootpointProjection(
            pitch_x=float(pitch_x),
            pitch_y=float(pitch_y),
            confidence=self._confidence,
        )

    def project_footpoint(
        self,
        bbox: Sequence[float],
        min_confidence: Optional[float] = None,
    ) -> Optional[Tuple[float, float]]:
        """Return the metric footpoint ``(pitch_x, pitch_y)``, or ``None``."""

        projection = self.project_footpoint_with_confidence(bbox, min_confidence)
        if projection is None:
            return None
        return projection.pitch_x, projection.pitch_y
