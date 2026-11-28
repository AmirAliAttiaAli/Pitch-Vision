"""
FootballIQ / Pitch-Vision — Member 4: Event Detection, Passing Networks & Offside Geometry.

Provides:
- Shared JSON/dataclass contracts compatible with Member 1 (tracking/possession),
  Member 3 (2D pitch calibration), and Member 5 (tactical intelligence).
- Pass-spotting engine (geometric ball-trajectory rules + optional PyTorch TCN/BiLSTM).
- Passing-network generator with graph centrality metrics and 2D pitch plots.
- Experimental calibrated offside geometry estimator with explicit uncertainty bounds.
- Event-level Precision / Recall / F1 evaluation suite.
"""

from football_analytics.schemas import (
    BallTrackState,
    FrameTrackingRecord,
    OffsideEvent,
    PassEvent,
    PlayerTrackState,
    PossessionSnapshot,
)

__all__ = [
    "BallTrackState",
    "FrameTrackingRecord",
    "OffsideEvent",
    "PassEvent",
    "PlayerTrackState",
    "PossessionSnapshot",
]
