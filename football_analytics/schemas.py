"""
Shared data contracts for FootballIQ / Pitch-Vision (Section 3 & Section 10).

All intermediate tracking frames and detected events serialize cleanly to JSON / JSONL
so downstream modules (Member 5 predictive analytics, backend API, and evaluation scripts)
can consume outputs without rerunning the YOLO video pipeline.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


@dataclass
class PlayerTrackState:
    """Single tracked player/goalkeeper/referee in a video frame."""

    track_id: int
    team_id: int  # 0 -> Team A, 1 -> Team B, -1 -> Referee / unknown
    role: str = "player"  # "player" | "goalkeeper" | "referee"
    bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # (x1, y1, x2, y2)
    confidence: float = 1.0
    foot_px: Tuple[float, float] = (0.0, 0.0)  # bottom-center of bbox in pixels
    pitch_x: Optional[float] = None  # meters along pitch length [0, 105]
    pitch_y: Optional[float] = None  # meters along pitch width [0, 68]
    calibration_confidence: Optional[float] = None

    def position(self, prefer_metric: bool = True) -> Tuple[float, float]:
        """Return calibrated pitch (x, y) if available and preferred, else pixel footpoint."""
        if prefer_metric and self.has_metric_coords:
            return (float(self.pitch_x), float(self.pitch_y))
        return (float(self.foot_px[0]), float(self.foot_px[1]))

    @property
    def has_metric_coords(self) -> bool:
        return (self.pitch_x is not None and self.pitch_y is not None
                and math.isfinite(float(self.pitch_x)) and math.isfinite(float(self.pitch_y)))


@dataclass
class BallTrackState:
    """Tracked ball state in a video frame."""

    bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    confidence: float = 1.0
    center_px: Tuple[float, float] = (0.0, 0.0)
    pitch_x: Optional[float] = None
    pitch_y: Optional[float] = None
    calibration_confidence: Optional[float] = None

    def position(self, prefer_metric: bool = True) -> Tuple[float, float]:
        if prefer_metric and self.has_metric_coords:
            return (float(self.pitch_x), float(self.pitch_y))
        return (float(self.center_px[0]), float(self.center_px[1]))

    @property
    def has_metric_coords(self) -> bool:
        return (self.pitch_x is not None and self.pitch_y is not None
                and math.isfinite(float(self.pitch_x)) and math.isfinite(float(self.pitch_y)))


@dataclass
class PossessionSnapshot:
    """Frame-level possession snapshot mirroring Member 1's PossessionInfo."""

    player_id: int
    team_id: int
    team_name: str
    distance_px: float
    confidence: float


@dataclass
class FrameTrackingRecord:
    """Unified per-frame input consumed by Member 4 modules."""

    match_id: str
    frame_id: int
    timestamp: float  # seconds
    fps: float = 25.0
    players: Dict[int, PlayerTrackState] = field(default_factory=dict)
    ball: Optional[BallTrackState] = None
    possession: Optional[PossessionSnapshot] = None
    calibration_confidence: Optional[float] = None
    scene_cut: bool = False
    frame_width: Optional[int] = None
    frame_height: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        raw["players"] = {str(k): v for k, v in raw["players"].items()}
        return raw

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FrameTrackingRecord":
        players_raw = data.get("players", {})
        players: Dict[int, PlayerTrackState] = {}
        for k, v in players_raw.items():
            tid = int(k)
            players[tid] = PlayerTrackState(
                track_id=int(v["track_id"]),
                team_id=int(v["team_id"]),
                role=str(v.get("role", "player")),
                bbox=tuple(v.get("bbox", (0.0, 0.0, 0.0, 0.0))),
                confidence=float(v.get("confidence", 1.0)),
                foot_px=tuple(v.get("foot_px", (0.0, 0.0))),
                pitch_x=v.get("pitch_x"),
                pitch_y=v.get("pitch_y"),
                calibration_confidence=v.get("calibration_confidence"),
            )

        ball_raw = data.get("ball")
        ball = (
            BallTrackState(
                bbox=tuple(ball_raw.get("bbox", (0.0, 0.0, 0.0, 0.0))),
                confidence=float(ball_raw.get("confidence", 1.0)),
                center_px=tuple(ball_raw.get("center_px", (0.0, 0.0))),
                pitch_x=ball_raw.get("pitch_x"),
                pitch_y=ball_raw.get("pitch_y"),
                calibration_confidence=ball_raw.get("calibration_confidence"),
            )
            if ball_raw is not None
            else None
        )

        poss_raw = data.get("possession")
        possession = (
            PossessionSnapshot(
                player_id=int(poss_raw["player_id"]),
                team_id=int(poss_raw["team_id"]),
                team_name=str(poss_raw.get("team_name", f"Team {int(poss_raw['team_id']) + 1}")),
                distance_px=float(poss_raw.get("distance_px", 0.0)),
                confidence=float(poss_raw.get("confidence", 1.0)),
            )
            if poss_raw is not None
            else None
        )

        return cls(
            match_id=str(data.get("match_id", "match_001")),
            frame_id=int(data["frame_id"]),
            timestamp=float(data["timestamp"]),
            fps=float(data.get("fps", 25.0)),
            players=players,
            ball=ball,
            possession=possession,
            calibration_confidence=data.get("calibration_confidence"),
            scene_cut=bool(data.get("scene_cut", False)),
            frame_width=data.get("frame_width"),
            frame_height=data.get("frame_height"),
        )


@dataclass
class PassEvent:
    """Timestamped pass event following the FootballIQ event contract."""

    event_id: str
    match_id: str
    event_type: str = "pass"
    start_frame: int = 0
    end_frame: int = 0
    start_time: float = 0.0
    end_time: float = 0.0
    actor_track_id: int = -1
    receiver_track_id: Optional[int] = None
    team_id: int = -1
    receiver_team_id: Optional[int] = None
    outcome: str = "completed"  # "completed" | "interception" | "incomplete" | "contested"
    pass_length_class: str = "short"  # "short" | "medium" | "long"
    is_progressive: bool = False
    distance_m: Optional[float] = None
    distance_px: float = 0.0
    ball_speed_mps: Optional[float] = None
    ball_speed_px_per_sec: float = 0.0
    start_pos: Tuple[float, float] = (0.0, 0.0)
    end_pos: Tuple[float, float] = (0.0, 0.0)
    coordinate_mode: str = "pixel_fallback"  # "metric_pitch" | "pixel_fallback"
    confidence: float = 0.0
    temporal_model_score: Optional[float] = None
    uncertainty_flags: List[str] = field(default_factory=list)
    participants: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OffsideEvent:
    """Experimental offside geometry estimate at a pass ball-release frame."""

    event_id: str
    match_id: str
    event_type: str = "offside_check"
    frame_id: int = 0
    timestamp: float = 0.0
    pass_event_id: Optional[str] = None
    actor_track_id: int = -1  # passer track_id
    target_track_id: int = -1  # targeted / receiving attacker track_id
    team_id: int = -1
    second_last_defender_id: Optional[int] = None
    attacking_direction: int = 1  # +1 -> attacking towards +x, -1 -> towards -x
    offside_line_x: float = 0.0
    attacker_x: float = 0.0
    ball_x: float = 0.0
    margin_m: Optional[float] = None  # > 0 means attacker ahead of offside line
    margin_px: float = 0.0
    uncertainty_m: Optional[float] = None
    uncertainty_px: float = 0.0
    decision: str = "ambiguous_uncertain"  # "onside" | "offside" | "ambiguous_uncertain"
    confidence: float = 0.0
    coordinate_mode: str = "pixel_fallback"  # "metric_pitch" | "pixel_fallback"
    uncertainty_flags: List[str] = field(default_factory=list)
    participants: List[int] = field(default_factory=list)
    disclaimer: str = (
        "Experimental broadcast-geometry estimate only; NOT an official VAR decision."
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def save_tracking_jsonl(records: Iterable[FrameTrackingRecord], path: str | Path) -> None:
    """Persist FrameTrackingRecords to a JSONL file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.to_dict()) + "\n")


def load_tracking_jsonl(path: str | Path) -> List[FrameTrackingRecord]:
    """Load FrameTrackingRecords from a JSONL file."""
    src = Path(path)
    records: List[FrameTrackingRecord] = []
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(FrameTrackingRecord.from_dict(json.loads(line)))
    return records


def save_events_json(events: Iterable[Any], path: str | Path) -> None:
    """Persist PassEvent / OffsideEvent objects to pretty JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = [e.to_dict() if hasattr(e, "to_dict") else e for e in events]
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
