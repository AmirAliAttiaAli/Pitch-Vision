"""
Training & Evaluation Script for Member 4 Temporal Sequence Models (TCN / BiLSTM).

Builds positive (ground-truth pass) and hard-negative (dribble / non-pass)
spatio-temporal feature windows `(T=32, F=10)` from `tracking_records.jsonl`
and ground-truth pass annotations, trains `TCNPassClassifier` or
`BiLSTMPassClassifier` with disjoint chronological train/val tracking slices,
saves the `.pt` checkpoint, and reports Precision / Recall / F1.

Usage:
    python -m football_analytics.passing.train_temporal_model \
        --tracking-jsonl outputs/member4_events/tracking_records.jsonl \
        --ground-truth-passes annotations/passes_gt.json \
        --arch tcn \
        --epochs 25 \
        --output-dir outputs/temporal_model
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import numpy as np

from football_analytics.passing.temporal_model import (
    TORCH_AVAILABLE,
    TemporalPassFeatureExtractor,
)
from football_analytics.schemas import FrameTrackingRecord, load_tracking_jsonl


def build_training_dataset(
    records: Sequence[FrameTrackingRecord],
    ground_truth_passes: Sequence[Dict],
    *,
    extractor: TemporalPassFeatureExtractor | None = None,
    negatives_per_positive: int = 2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create (X, y) arrays where X has shape (N, T, 10) and y in {0, 1}.
    Positive windows come from ground-truth passes; negative windows are sampled
    from non-pass intervals (dribbles / holds / random intervals outside GT passes).
    """
    ext = extractor or TemporalPassFeatureExtractor()
    rng = np.random.default_rng(seed)

    if not records:
        return np.zeros((0, ext.config.window_length, 10), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    if len({r.match_id for r in records}) != 1:
        raise ValueError("Build each match's training dataset separately.")
    if any(b.timestamp <= a.timestamp for a, b in zip(records, records[1:])):
        raise ValueError("Training timestamps must be strictly increasing.")

    frame_to_idx = {r.frame_id: idx for idx, r in enumerate(records)}
    times = np.array([r.timestamp for r in records], dtype=np.float64)

    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    positive_intervals: List[Tuple[int, int]] = []
    reserved_intervals: List[Tuple[int, int]] = []
    # Even annotations crossing a partition/cut must not become negative examples.
    for gt in ground_truth_passes:
        if gt.get("match_id", records[0].match_id) != records[0].match_id:
            continue
        start_time = gt.get("start_time")
        end_time = gt.get("end_time")
        start_frame = gt.get("start_frame")
        end_frame = gt.get("end_frame")
        if start_time is not None:
            start = float(start_time)
            end = float(start_time if end_time is None else end_time)
            if end < times[0] or start > times[-1]:
                continue
            a = int(np.argmin(np.abs(times - start)))
            b = int(np.argmin(np.abs(times - end)))
        elif start_frame is not None:
            start = int(start_frame)
            end = int(start_frame if end_frame is None else end_frame)
            if end < records[0].frame_id or start > records[-1].frame_id:
                continue
            a = min(range(len(records)), key=lambda i: abs(records[i].frame_id - start))
            b = min(range(len(records)), key=lambda i: abs(records[i].frame_id - end))
        else:
            continue
        reserved_intervals.append((min(a, b), max(a, b)))

    for gt in ground_truth_passes:
        if gt.get("match_id", records[0].match_id) != records[0].match_id:
            continue
        start_time = gt.get("start_time")
        end_time = gt.get("end_time")
        start_frame = gt.get("start_frame")
        end_frame = gt.get("end_frame")
        # Do not clamp out-of-split labels to the first/last available frame.
        if start_time is not None and not times[0] <= float(start_time) <= times[-1]:
            continue
        if end_time is not None and not times[0] <= float(end_time) <= times[-1]:
            continue
        if start_time is None and (start_frame is None or int(start_frame) not in frame_to_idx):
            continue
        if end_time is None and end_frame is not None and int(end_frame) not in frame_to_idx:
            continue
        if start_frame is not None and int(start_frame) in frame_to_idx:
            s_idx = frame_to_idx[int(start_frame)]
        else:
            s_idx = int(np.argmin(np.abs(times - float(start_time))))

        if end_frame is not None and int(end_frame) in frame_to_idx:
            e_idx = frame_to_idx[int(end_frame)]
        elif end_time is not None:
            e_idx = int(np.argmin(np.abs(times - float(end_time))))
        else:
            e_idx = min(len(records) - 1, s_idx + 15)

        if e_idx <= s_idx:
            continue
        if any(r.scene_cut for r in records[s_idx + 1:e_idx + 1]):
            continue

        raw_sender = gt.get("actor_track_id")
        sender = int(raw_sender) if raw_sender is not None else -1
        receiver = gt.get("receiver_track_id")
        receiver_id = int(receiver) if receiver is not None else None

        feat = ext.extract_window(records, s_idx, e_idx, sender_id=sender, receiver_id=receiver_id)
        X_list.append(feat)
        y_list.append(1)
        positive_intervals.append((s_idx, e_idx))

    # Sample negative windows that do not overlap any positive pass interval
    target_neg = len(X_list) * negatives_per_positive
    attempts = 0
    neg_added = 0
    n = len(records)
    while neg_added < target_neg and attempts < target_neg * 20 and n > 12:
        attempts += 1
        s_idx = int(rng.integers(0, n - 10))
        win_len = int(rng.integers(6, min(25, n - s_idx)))
        e_idx = s_idx + win_len
        lo = max(0, s_idx - ext.config.pad_frames_before)
        hi = min(n - 1, e_idx + ext.config.pad_frames_after)
        overlaps = any(not (hi < a or lo > b) for a, b in positive_intervals + reserved_intervals)
        if overlaps:
            continue
        if any(r.scene_cut for r in records[lo + 1:hi + 1]):
            continue
        rec = records[s_idx]
        sender = rec.possession.player_id if rec.possession else (next(iter(rec.players), -1))
        end_possession = records[e_idx].possession
        receiver = end_possession.player_id if end_possession else None
        feat = ext.extract_window(records, s_idx, e_idx, sender_id=sender, receiver_id=receiver)
        X_list.append(feat)
        y_list.append(0)
        neg_added += 1

    if not X_list:
        return np.zeros((0, ext.config.window_length, 10), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    return X, y


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    arch: str = "tcn",
    epochs: int = 25,
    batch_size: int = 16,
    lr: float = 1e-3,
    output_dir: Path = Path("outputs/temporal_model"),
) -> Dict[str, object]:
    """Train a PyTorch TCN or BiLSTM pass classifier and save the best checkpoint."""
    if epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("epochs, batch_size and lr must be positive.")
    if arch.lower() not in ("tcn", "bilstm"):
        raise ValueError("arch must be 'tcn' or 'bilstm'.")
    for name, X, y in (("training", X_train, y_train), ("validation", X_val, y_val)):
        if len(X) != len(y) or X.ndim != 3 or len(X) == 0:
            raise ValueError(f"Invalid or empty {name} dataset; add labelled intervals.")
        if set(np.unique(y)) != {0, 1}:
            raise ValueError(f"The {name} dataset needs both pass and non-pass examples.")
        if not np.isfinite(X).all():
            raise ValueError(f"The {name} features must be finite.")
    if not TORCH_AVAILABLE:
        raise RuntimeError(
            "PyTorch is required to train the temporal sequence model. "
            "Run this script in your Pitch-Vision environment where torch is installed."
        )

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    from football_analytics.passing.temporal_model import (
        BiLSTMPassClassifier,
        TCNPassClassifier,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = BiLSTMPassClassifier() if arch.lower() == "bilstm" else TCNPassClassifier()
    model.to(device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=min(batch_size, max(1, len(X_train))),
        shuffle=True,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_f1 = -1.0
    best_metrics: Dict[str, float] = {}
    ckpt_path = output_dir / f"pass_{arch.lower()}_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(yb)

        model.eval()
        with torch.no_grad():
            xv = torch.from_numpy(X_val).to(device)
            preds = torch.argmax(model(xv), dim=-1).cpu().numpy()

        tp = int(np.sum((preds == 1) & (y_val == 1)))
        fp = int(np.sum((preds == 1) & (y_val == 0)))
        fn = int(np.sum((preds == 0) & (y_val == 1)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        if f1 >= best_f1:
            best_f1 = f1
            best_metrics = {
                "best_epoch": epoch,
                "train_loss": round(total_loss / max(1, len(X_train)), 4),
                "val_precision": round(prec, 4),
                "val_recall": round(rec, 4),
                "val_f1": round(f1, 4),
                "val_tp": tp,
                "val_fp": fp,
                "val_fn": fn,
            }
            torch.save(model.state_dict(), ckpt_path)

    report = {
        "architecture": arch.lower(),
        "device": device,
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "checkpoint": str(ckpt_path),
        "metrics": best_metrics,
    }
    (output_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Member 4 TCN/BiLSTM Pass Classifier")
    parser.add_argument("--tracking-jsonl", type=Path, required=True)
    parser.add_argument("--ground-truth-passes", type=Path, required=True)
    parser.add_argument("--arch", type=str, default="tcn", choices=["tcn", "bilstm"])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.25)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/temporal_model"))
    args = parser.parse_args()

    records = load_tracking_jsonl(args.tracking_jsonl)
    gt_passes = json.loads(args.ground_truth_passes.read_text(encoding="utf-8"))
    if len(records) < 2 or not 0 < args.val_ratio < 1:
        parser.error("Need at least two records and 0 < --val-ratio < 1.")
    if len({r.match_id for r in records}) != 1:
        parser.error("This CLI expects one match; use separate held-out matches for final evaluation.")

    # Split records BEFORE feature extraction so padded windows stay in each partition.
    split_idx = max(1, int(len(records) * (1.0 - args.val_ratio)))
    train_recs = records[:split_idx]
    val_recs = records[split_idx:]
    # Dataset construction drops labels outside or crossing each tracking slice.
    X_train, y_train = build_training_dataset(train_recs, gt_passes)
    X_val, y_val = build_training_dataset(val_recs, gt_passes)

    report = train_model(
        X_train,
        y_train,
        X_val,
        y_val,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        output_dir=args.output_dir,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
