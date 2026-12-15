"""Window-based formation inference and pitch occupancy heatmaps."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


DEFAULT_PITCH_LENGTH_M = 105.0
DEFAULT_PITCH_WIDTH_M = 68.0
DEFAULT_FORMATION_WINDOW_FRAMES = 150
DEFAULT_MIN_PLAYERS = 7
DEFAULT_MIN_PLAYER_COVERAGE = 0.60
DEFAULT_MIN_CALIBRATION_CONFIDENCE = 0.30
EXPECTED_OUTFIELD_PLAYERS = 10


@dataclass(frozen=True)
class PlayerObservation:
    """One calibrated player location from one processed video frame."""

    frame_index: int
    track_id: Union[int, str]
    team_id: int
    pitch_x: float
    pitch_y: float
    calibration_confidence: float = 1.0
    role: Optional[str] = None


@dataclass(frozen=True)
class FormationLine:
    """A longitudinal player line inferred from clustered pitch positions."""

    role: str
    player_count: int
    center_pitch_x: float
    center_pitch_y: float


@dataclass(frozen=True)
class FormationResult:
    """Formation estimate for one team and one time window."""

    team_id: int
    window_start_frame: int
    window_end_frame: int
    formation: str
    line_counts: Tuple[int, ...]
    player_count: int
    goalkeeper_count: int
    player_coverage: float
    mean_calibration_confidence: float
    line_order: str
    lines: Tuple[FormationLine, ...]

    def to_dict(self) -> dict:
        """Return a JSON-serializable representation."""

        return asdict(self)


def _valid_observations(
    observations: Iterable[PlayerObservation],
    min_calibration_confidence: float,
    pitch_length_m: float,
    pitch_width_m: float,
) -> list[PlayerObservation]:
    valid: list[PlayerObservation] = []
    for item in observations:
        values = (item.pitch_x, item.pitch_y, item.calibration_confidence)
        if not all(np.isfinite(value) for value in values):
            continue
        if item.calibration_confidence < min_calibration_confidence:
            continue
        if not (0.0 <= item.pitch_x <= pitch_length_m and 0.0 <= item.pitch_y <= pitch_width_m):
            continue
        valid.append(item)
    return valid


def _choose_line_clusters(x_positions: np.ndarray, random_state: int) -> Tuple[np.ndarray, int]:
    """Choose 2-4 longitudinal lines using a 1D K-Means silhouette score."""

    values = x_positions.reshape(-1, 1).astype(np.float64)
    unique_count = len(np.unique(np.round(x_positions, decimals=2)))
    max_clusters = min(4, len(values) - 1, unique_count)
    if max_clusters < 2:
        return np.zeros(len(values), dtype=np.int32), 1

    best_labels: Optional[np.ndarray] = None
    best_score = -1.0
    best_k = 2
    for n_clusters in range(2, max_clusters + 1):
        model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        labels = model.fit_predict(values)
        if len(np.unique(labels)) < 2 or len(np.unique(labels)) >= len(values):
            continue
        score = float(silhouette_score(values, labels))
        if score > best_score:
            best_score = score
            best_labels = labels
            best_k = n_clusters

    if best_labels is None:
        return np.zeros(len(values), dtype=np.int32), 1
    return best_labels.astype(np.int32), best_k


def _line_role(index: int, total_lines: int, direction_known: bool) -> str:
    if not direction_known:
        return f"line_{index + 1}"
    if total_lines == 1:
        return "outfield"
    if index == 0:
        return "defence"
    if index == total_lines - 1:
        return "attack"
    if total_lines == 3:
        return "midfield"
    return f"midfield_{index}"


def infer_formations(
    observations: Iterable[PlayerObservation],
    *,
    window_size_frames: int = DEFAULT_FORMATION_WINDOW_FRAMES,
    min_calibration_confidence: float = DEFAULT_MIN_CALIBRATION_CONFIDENCE,
    min_players: int = DEFAULT_MIN_PLAYERS,
    min_player_coverage: float = DEFAULT_MIN_PLAYER_COVERAGE,
    min_frames: int = 3,
    attacking_directions: Optional[Mapping[int, int]] = None,
    random_state: int = 42,
    pitch_length_m: float = DEFAULT_PITCH_LENGTH_M,
    pitch_width_m: float = DEFAULT_PITCH_WIDTH_M,
) -> list[FormationResult]:
    """Infer team formations over fixed frame windows.

    Track locations are median-aggregated within each window. K-Means groups
    outfield players along the pitch length (``pitch_x``); goalkeeper observations
    are identified by ``role='goalkeeper'`` and excluded from those line counts.
    ``attacking_directions`` maps team IDs to +1 (attacking toward increasing
    pitch_x) or -1 (attacking toward decreasing pitch_x). Without it, lines are
    reported in low-to-high ``pitch_x`` order and the label is a coordinate-order
    pattern, not a claim about defensive/attacking direction.

    Windows with weak calibration, fewer than ``min_players`` distinct outfield
    tracks, inadequate expected-player coverage, or too few frames are skipped.
    """

    if window_size_frames <= 0 or min_frames <= 0 or min_players <= 0:
        raise ValueError("window_size_frames, min_frames, and min_players must be positive.")
    if not 0.0 <= min_player_coverage <= 1.0:
        raise ValueError("min_player_coverage must be in [0, 1].")
    if attacking_directions is not None and any(value not in (-1, 1) for value in attacking_directions.values()):
        raise ValueError("Attacking directions must be +1 or -1.")

    valid = _valid_observations(
        observations,
        min_calibration_confidence,
        pitch_length_m,
        pitch_width_m,
    )
    windows: Dict[int, list[PlayerObservation]] = defaultdict(list)
    for observation in valid:
        windows[observation.frame_index // window_size_frames].append(observation)

    results: list[FormationResult] = []
    goalkeeper_roles = {"goalkeeper", "keeper", "gk"}

    for window_index, window_items in sorted(windows.items()):
        frame_ids = {item.frame_index for item in window_items}
        if len(frame_ids) < min_frames:
            continue

        by_team: Dict[int, Dict[Union[int, str], list[PlayerObservation]]] = defaultdict(lambda: defaultdict(list))
        for item in window_items:
            by_team[item.team_id][item.track_id].append(item)

        window_start = window_index * window_size_frames
        window_end = window_start + window_size_frames - 1

        for team_id, tracks in sorted(by_team.items(), key=lambda pair: str(pair[0])):
            player_positions = []
            goalkeeper_count = 0
            track_confidences = []
            for track_observations in tracks.values():
                # Ignore one-frame ghosts; a track must be seen more than once.
                if len({item.frame_index for item in track_observations}) < 2:
                    continue
                roles = {str(item.role).lower() for item in track_observations if item.role}
                if roles & goalkeeper_roles:
                    goalkeeper_count += 1
                    continue
                player_positions.append((
                    float(np.median([item.pitch_x for item in track_observations])),
                    float(np.median([item.pitch_y for item in track_observations])),
                ))
                track_confidences.append(float(np.mean([item.calibration_confidence for item in track_observations])))

            player_count = len(player_positions)
            coverage = min(1.0, player_count / EXPECTED_OUTFIELD_PLAYERS)
            if player_count < min_players or coverage < min_player_coverage:
                continue

            positions = np.asarray(player_positions, dtype=np.float64)
            labels, n_lines = _choose_line_clusters(positions[:, 0], random_state)
            direction = 1 if attacking_directions is None else attacking_directions.get(team_id, 1)
            line_groups = []
            for cluster_id in range(n_lines):
                cluster_positions = positions[labels == cluster_id]
                if len(cluster_positions) == 0:
                    continue
                line_groups.append((
                    float(np.mean(cluster_positions[:, 0])),
                    int(len(cluster_positions)),
                    float(np.mean(cluster_positions[:, 1])),
                ))
            line_groups.sort(key=lambda group: group[0], reverse=(direction == -1))

            line_counts = tuple(group[1] for group in line_groups)
            direction_known = attacking_directions is not None and team_id in attacking_directions
            lines = tuple(
                FormationLine(
                    role=_line_role(index, len(line_groups), direction_known),
                    player_count=count,
                    center_pitch_x=center_x,
                    center_pitch_y=center_y,
                )
                for index, (center_x, count, center_y) in enumerate(line_groups)
            )
            formation_parts = ([goalkeeper_count] if goalkeeper_count else []) + list(line_counts)
            formation = "-".join(str(count) for count in formation_parts)
            results.append(FormationResult(
                team_id=team_id,
                window_start_frame=window_start,
                window_end_frame=window_end,
                formation=formation,
                line_counts=line_counts,
                player_count=player_count,
                goalkeeper_count=goalkeeper_count,
                player_coverage=coverage,
                mean_calibration_confidence=float(np.mean(track_confidences)) if track_confidences else 0.0,
                line_order="defence_to_attack" if attacking_directions is not None and team_id in attacking_directions else "low_to_high_pitch_x",
                lines=lines,
            ))

    return results


def generate_occupancy_heatmap(
    points: Union[Sequence[Sequence[float]], np.ndarray],
    *,
    x_bins: int = 105,
    y_bins: int = 68,
    pitch_length_m: float = DEFAULT_PITCH_LENGTH_M,
    pitch_width_m: float = DEFAULT_PITCH_WIDTH_M,
    normalize: bool = True,
    blur_kernel_size: int = 5,
) -> np.ndarray:
    """Create a top-down occupancy heatmap from calibrated ``(pitch_x, pitch_y)``.

    The returned array has shape ``(y_bins, x_bins)``. Rows map to pitch width
    and columns map to pitch length. Invalid/out-of-pitch points are ignored.
    """

    if x_bins <= 0 or y_bins <= 0:
        raise ValueError("x_bins and y_bins must be positive.")
    if pitch_length_m <= 0 or pitch_width_m <= 0:
        raise ValueError("Pitch dimensions must be positive.")
    if blur_kernel_size < 0 or (blur_kernel_size > 0 and blur_kernel_size % 2 == 0):
        raise ValueError("blur_kernel_size must be zero or a positive odd integer.")

    coordinates = np.asarray(points, dtype=np.float64)
    if coordinates.size == 0:
        return np.zeros((y_bins, x_bins), dtype=np.float32)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("points must have shape (N, 2).")

    valid_mask = (
        np.all(np.isfinite(coordinates), axis=1)
        & (coordinates[:, 0] >= 0.0)
        & (coordinates[:, 0] <= pitch_length_m)
        & (coordinates[:, 1] >= 0.0)
        & (coordinates[:, 1] <= pitch_width_m)
    )
    valid = coordinates[valid_mask]
    if len(valid) == 0:
        return np.zeros((y_bins, x_bins), dtype=np.float32)

    heatmap, _, _ = np.histogram2d(
        valid[:, 1],
        valid[:, 0],
        bins=(y_bins, x_bins),
        range=((0.0, pitch_width_m), (0.0, pitch_length_m)),
    )
    heatmap = heatmap.astype(np.float32)
    if blur_kernel_size > 1:
        heatmap = cv2.GaussianBlur(heatmap, (blur_kernel_size, blur_kernel_size), sigmaX=0.0)
    if normalize and float(np.max(heatmap)) > 0.0:
        heatmap /= float(np.max(heatmap))
    return heatmap


def observations_to_heatmap(
    observations: Iterable[PlayerObservation],
    **heatmap_kwargs: object,
) -> np.ndarray:
    """Generate an occupancy heatmap from sufficiently confident observations."""

    min_confidence = float(heatmap_kwargs.pop("min_calibration_confidence", DEFAULT_MIN_CALIBRATION_CONFIDENCE))
    points = [
        (item.pitch_x, item.pitch_y)
        for item in observations
        if item.calibration_confidence >= min_confidence
    ]
    return generate_occupancy_heatmap(points, **heatmap_kwargs)
