"""
Temporal Sequence Modelling for Pass Event Spotting (Member 4).

Provides:
1. `TemporalPassFeatureExtractor`: builds fixed-length per-frame kinematic and
   relational feature tensors (T, F) around any candidate pass window.
2. PyTorch architectures (`TCNPassClassifier`, `BiLSTMPassClassifier`) ready to
   train on annotated match events (e.g., SoccerNet / Metrica / manual labels).
3. `TemporalPassScorer`: unified inference wrapper that uses a trained PyTorch
   checkpoint when available, or falls back to an uncalibrated NumPy kinematic
   sequence scorer so the pipeline runs out of the box without trained weights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import numpy as np

from football_analytics.schemas import FrameTrackingRecord

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


FEATURE_NAMES: Tuple[str, ...] = (
    "ball_visible",
    "ball_vx",
    "ball_vy",
    "ball_speed",
    "ball_accel",
    "dist_ball_to_sender",
    "dist_ball_to_receiver",
    "sender_has_possession",
    "receiver_has_possession",
    "any_possession",
)


@dataclass
class TemporalFeatureConfig:
    window_length: int = 32  # fixed number of resampled frames fed to TCN/LSTM
    pad_frames_before: int = 6
    pad_frames_after: int = 6
    metric_scale: float = 20.0  # normalization divisor for metric coordinates (meters)
    pixel_scale: float = 250.0  # normalization divisor for pixel fallback


class TemporalPassFeatureExtractor:
    """Extracts fixed-length (T, 10) spatio-temporal feature sequences for pass windows."""

    def __init__(self, config: Optional[TemporalFeatureConfig] = None):
        self.config = config or TemporalFeatureConfig()

    def extract_window(
        self,
        records: Sequence[FrameTrackingRecord],
        start_idx: int,
        end_idx: int,
        sender_id: int,
        receiver_id: Optional[int] = None,
    ) -> np.ndarray:
        """
        Build a (window_length, len(FEATURE_NAMES)) float32 feature array around
        [start_idx - pad_before, end_idx + pad_after].
        """
        cfg = self.config
        n = len(records)
        lo = max(0, start_idx - cfg.pad_frames_before)
        hi = min(n - 1, end_idx + cfg.pad_frames_after)
        for k in range(lo + 1, min(start_idx + 1, n)):
            if records[k].scene_cut:
                lo = k
        for k in range(end_idx + 1, hi + 1):
            if records[k].scene_cut:
                hi = k - 1
                break
        slice_recs = records[lo : hi + 1]
        if not slice_recs:
            return np.zeros((cfg.window_length, len(FEATURE_NAMES)), dtype=np.float32)

        # Check if metric coordinates exist in this window
        spatial_states = [s for r in slice_recs for s in
                          [r.ball, r.players.get(sender_id), r.players.get(receiver_id)]
                          if s is not None]
        use_metric = bool(spatial_states) and all(s.has_metric_coords for s in spatial_states)
        scale = cfg.metric_scale if use_metric else cfg.pixel_scale

        raw_feats: List[List[float]] = []
        prev_ball_pos: Optional[Tuple[float, float]] = None
        prev_speed = 0.0
        prev_t: Optional[float] = None

        for rec in slice_recs:
            dt = (rec.timestamp - prev_t) if (prev_t is not None and rec.timestamp > prev_t) else (1.0 / max(rec.fps, 1.0))
            ball_vis = 1.0 if rec.ball is not None else 0.0

            vx = 0.0
            vy = 0.0
            speed = 0.0
            accel = 0.0
            d_sender = 1.0
            d_receiver = 1.0

            if rec.ball is not None:
                bpos = rec.ball.position(prefer_metric=use_metric)
                if prev_ball_pos is not None:
                    safe_dt = max(dt, 1e-3)
                    vx = (bpos[0] - prev_ball_pos[0]) / (safe_dt * scale)
                    vy = (bpos[1] - prev_ball_pos[1]) / (safe_dt * scale)
                    speed = math.hypot(vx, vy)
                    accel = (speed - prev_speed) / safe_dt
                prev_ball_pos = bpos
                prev_speed = speed

                if sender_id in rec.players:
                    spos = rec.players[sender_id].position(prefer_metric=use_metric)
                    d_sender = min(3.0, math.hypot(bpos[0] - spos[0], bpos[1] - spos[1]) / scale)
                if receiver_id is not None and receiver_id in rec.players:
                    rpos = rec.players[receiver_id].position(prefer_metric=use_metric)
                    d_receiver = min(3.0, math.hypot(bpos[0] - rpos[0], bpos[1] - rpos[1]) / scale)

            sender_poss = 1.0 if (rec.possession and rec.possession.player_id == sender_id) else 0.0
            recv_poss = (
                1.0
                if (receiver_id is not None and rec.possession and rec.possession.player_id == receiver_id)
                else 0.0
            )
            any_poss = 1.0 if rec.possession is not None else 0.0
            if rec.ball is None:
                # Do not divide displacement across an occlusion by one frame's dt.
                prev_ball_pos = None
                prev_speed = 0.0

            raw_feats.append(
                [
                    ball_vis,
                    float(np.clip(vx, -5.0, 5.0)),
                    float(np.clip(vy, -5.0, 5.0)),
                    float(np.clip(speed, 0.0, 5.0)),
                    float(np.clip(accel, -10.0, 10.0)),
                    d_sender,
                    d_receiver,
                    sender_poss,
                    recv_poss,
                    any_poss,
                ]
            )
            prev_t = rec.timestamp

        arr = np.asarray(raw_feats, dtype=np.float32)
        return self._resample_sequence(arr, cfg.window_length)

    @staticmethod
    def _resample_sequence(seq: np.ndarray, target_len: int) -> np.ndarray:
        """Linearly resample a (L, F) sequence to (target_len, F)."""
        src_len, n_feat = seq.shape
        if src_len == target_len:
            return seq
        if src_len == 1:
            return np.repeat(seq, target_len, axis=0)
        x_old = np.linspace(0.0, 1.0, src_len)
        x_new = np.linspace(0.0, 1.0, target_len)
        out = np.empty((target_len, n_feat), dtype=np.float32)
        for j in range(n_feat):
            out[:, j] = np.interp(x_new, x_old, seq[:, j])
        return out


if TORCH_AVAILABLE:

    class TCNPassClassifier(nn.Module):
        """Lightweight dilated 1D-CNN / Temporal Convolutional Network for pass spotting."""

        def __init__(
            self,
            in_features: int = len(FEATURE_NAMES),
            hidden_channels: int = 64,
            num_classes: int = 2,
            dropout: float = 0.2,
        ):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(in_features, hidden_channels, kernel_size=3, padding=1, dilation=1),
                nn.BatchNorm1d(hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, padding=2, dilation=2),
                nn.BatchNorm1d(hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, padding=4, dilation=4),
                nn.BatchNorm1d(hidden_channels),
                nn.ReLU(),
            )
            self.head = nn.Linear(hidden_channels, num_classes)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            # x: (B, T, F) -> Conv1d expects (B, F, T)
            h = self.net(x.transpose(1, 2))
            pooled = h.mean(dim=-1)
            return self.head(pooled)

    class BiLSTMPassClassifier(nn.Module):
        """Bidirectional LSTM sequence classifier for pass-event verification."""

        def __init__(
            self,
            in_features: int = len(FEATURE_NAMES),
            hidden_size: int = 64,
            num_layers: int = 2,
            num_classes: int = 2,
            dropout: float = 0.2,
        ):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=in_features,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.head = nn.Linear(hidden_size * 2, num_classes)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            out, _ = self.lstm(x)
            pooled = out.mean(dim=1)
            return self.head(pooled)


class TemporalPassScorer:
    """
    Scores candidate pass windows with a probability in [0, 1].

    - If `checkpoint_path` is provided and PyTorch is installed, loads the trained
      TCN or BiLSTM model for inference.
    - Otherwise, evaluates a transparent kinematic sequence heuristic over the
      extracted (T, 10) feature tensor (sender release -> ball speed impulse ->
      receiver approach).
    """

    def __init__(
        self,
        arch: str = "tcn",
        checkpoint_path: Optional[str | Path] = None,
        device: str = "cpu",
        feature_extractor: Optional[TemporalPassFeatureExtractor] = None,
    ):
        self.arch = arch.lower()
        self.device = device
        self.feature_extractor = feature_extractor or TemporalPassFeatureExtractor()
        self.model = None
        if self.arch not in ("tcn", "bilstm"):
            raise ValueError("arch must be 'tcn' or 'bilstm'.")
        if checkpoint_path is not None:
            ckpt = Path(checkpoint_path)
            if not ckpt.is_file():
                raise FileNotFoundError(f"Temporal checkpoint not found: {ckpt}")
            if not TORCH_AVAILABLE:
                raise RuntimeError("PyTorch is required to load the requested temporal checkpoint.")
            if ckpt.exists():
                if self.arch == "bilstm":
                    self.model = BiLSTMPassClassifier()
                else:
                    self.model = TCNPassClassifier()
                try:
                    state = torch.load(ckpt, map_location=device, weights_only=True)
                except TypeError:
                    state = torch.load(ckpt, map_location=device)
                self.model.load_state_dict(state)
                self.model.to(device)
                self.model.eval()

    def score_window(
        self,
        records: Sequence[FrameTrackingRecord],
        start_idx: int,
        end_idx: int,
        sender_id: int,
        receiver_id: Optional[int] = None,
    ) -> float:
        feats = self.feature_extractor.extract_window(
            records, start_idx, end_idx, sender_id, receiver_id
        )

        if self.model is not None and TORCH_AVAILABLE:
            with torch.no_grad():
                tensor = torch.from_numpy(feats).unsqueeze(0).to(self.device)
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=-1)[0]
                return float(probs[1].item())

        # Pure NumPy kinematic sequence scoring fallback:
        # 1. Ball visibility across window
        vis = float(np.mean(feats[:, 0]))
        # 2. Peak ball speed impulse during flight
        peak_speed = float(np.max(feats[:, 3]))
        speed_term = min(1.0, peak_speed / 0.6)
        # 3. Sender distance grows from start to end; receiver distance shrinks
        d_sender_delta = float(feats[-1, 5] - feats[0, 5])
        d_recv_delta = float(feats[0, 6] - feats[-1, 6])
        transfer_term = 1.0 / (1.0 + math.exp(-3.0 * (d_sender_delta + d_recv_delta)))

        score = 0.25 * vis + 0.35 * speed_term + 0.40 * transfer_term
        return float(np.clip(score, 0.05, 0.99))
