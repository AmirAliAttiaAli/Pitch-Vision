import numpy as np

from src.detector import BBox, DetectedObject, FrameState
from src.possession_tracker import PossessionTracker


class FakeClusterer:
    team_names = ["Team A", "Team B"]

    def crop_torso(self, frame, bbox):
        raise AssertionError("Cached team predictions should avoid reclassification")

    def predict_team(self, torso_crop, track_id=None):
        raise AssertionError("Cached team predictions should avoid reclassification")


def make_player(player_id=7):
    return DetectedObject(
        id=player_id,
        class_id=1,
        class_name="player",
        confidence=0.95,
        bbox=BBox(10, 10, 30, 50),
    )


def make_ball():
    return DetectedObject(
        id=99,
        class_id=0,
        class_name="ball",
        confidence=0.90,
        bbox=BBox(18, 45, 22, 49),
    )


def make_state(ball=True, players=True):
    player_map = {7: make_player()} if players else {}
    return FrameState(
        frame_index=0,
        players=player_map,
        referees={},
        ball=make_ball() if ball else None,
    )


def test_initial_possession_requires_consecutive_candidates():
    tracker = PossessionTracker(confirm_frames=5)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    clusterer = FakeClusterer()
    predictions = {7: (0, 0.95, (255, 0, 0))}

    for _ in range(4):
        assert tracker.get_possession(
            frame, make_state(), clusterer, team_predictions=predictions
        ) is None

    assert tracker.candidate_player_id == 7
    assert tracker.candidate_frames == 4

    # A missing ball interrupts the sequence; the previous candidate is cleared.
    assert tracker.get_possession(
        frame, make_state(ball=False), clusterer, team_predictions=predictions
    ) is None
    assert tracker.candidate_player_id is None
    assert tracker.candidate_frames == 0

    for _ in range(4):
        assert tracker.get_possession(
            frame, make_state(), clusterer, team_predictions=predictions
        ) is None

    possession = tracker.get_possession(
        frame, make_state(), clusterer, team_predictions=predictions
    )
    assert possession is not None
    assert possession.player_id == 7
    assert possession.team_id == 0
    assert tracker.last_diagnostics["reason"] == "initial_possession_confirmed"


def test_diagnostics_identify_no_player_within_threshold():
    tracker = PossessionTracker(dist_threshold=2)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    clusterer = FakeClusterer()
    predictions = {7: (0, 0.95, (255, 0, 0))}

    result = tracker.get_possession(
        frame, make_state(), clusterer, team_predictions=predictions
    )

    assert result is None
    assert tracker.last_diagnostics["reason"] == "no_player_within_distance_threshold"
    assert tracker.last_diagnostics["nearest_player_distance"] is not None
    assert tracker.last_diagnostics["eligible_candidates"] == 0


def test_diagnostics_identify_nearby_player_rejected_as_referee():
    tracker = PossessionTracker()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    clusterer = FakeClusterer()

    result = tracker.get_possession(
        frame,
        make_state(),
        clusterer,
        team_predictions={7: (-1, 0.9, (255, 0, 255))},
    )

    assert result is None
    assert tracker.last_diagnostics["reason"] == "all_nearby_players_rejected_as_referees"
    assert tracker.last_diagnostics["referee_rejections"] == 1
