"""
Metrica Sports Open Sample-Data Loader for Member 4 Benchmarking (Section 6).

Converts Metrica Sports 2D tracking CSVs (`Home` + `Away`) and event CSV
(`RawEventsData.csv`) into Member 4 `FrameTrackingRecord`s (in meters on a
105m x 68m FIFA pitch) and ground-truth pass dictionaries so Member 4 can
benchmark pass spotting, passing networks, and offside geometry on real metric
tracking data independently of Member 3's broadcast pitch calibration.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from football_analytics.schemas import (
    BallTrackState,
    FrameTrackingRecord,
    PlayerTrackState,
    PossessionSnapshot,
)


def _safe_float(val: str) -> Optional[float]:
    val = (val or "").strip()
    if not val or val.lower() == "nan":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _parse_metrica_tracking_csv(
    csv_path: Path,
    team_id: int,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
    max_frames: Optional[int] = None,
) -> Dict[int, Tuple[float, Dict[int, Tuple[float, float]], Optional[Tuple[float, float]]]]:
    """
    Parse a Metrica Sports raw tracking CSV (3 header rows).
    Returns: frame_id -> (timestamp_sec, {track_id: (x_m, y_m)}, ball_xy_m_or_None)
    """
    out: Dict[int, Tuple[float, Dict[int, Tuple[float, float]], Optional[Tuple[float, float]]]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        _row0 = next(reader, None)  # Team header
        _row1 = next(reader, None)  # Jersey / Player IDs
        header = next(reader, None)  # Period, Frame, Time [s], Player1, '', ..., Ball, ''
        if not header:
            return out

        # Identify (x_col, y_col) pairs for players and ball
        player_cols: List[Tuple[int, int, int]] = []  # (track_id, x_idx, y_idx)
        ball_cols: Optional[Tuple[int, int]] = None
        col = 3
        id_offset = 0 if team_id == 0 else 100
        while col + 1 < len(header):
            name = (header[col] or "").strip()
            if name.lower() == "ball":
                ball_cols = (col, col + 1)
            elif name:
                digits = "".join(ch for ch in name if ch.isdigit())
                pid = (int(digits) if digits else col) + id_offset
                player_cols.append((pid, col, col + 1))
            col += 2

        count = 0
        for row in reader:
            if not row or len(row) < 3:
                continue
            frame_f = _safe_float(row[1])
            time_f = _safe_float(row[2])
            if frame_f is None or time_f is None:
                continue
            frame_id = int(frame_f)

            players_xy: Dict[int, Tuple[float, float]] = {}
            for pid, xi, yi in player_cols:
                if yi < len(row):
                    x = _safe_float(row[xi])
                    y = _safe_float(row[yi])
                    if x is not None and y is not None:
                        players_xy[pid] = (x * pitch_length_m, y * pitch_width_m)

            ball_xy = None
            if ball_cols and ball_cols[1] < len(row):
                bx = _safe_float(row[ball_cols[0]])
                by = _safe_float(row[ball_cols[1]])
                if bx is not None and by is not None:
                    ball_xy = (bx * pitch_length_m, by * pitch_width_m)

            out[frame_id] = (time_f, players_xy, ball_xy)
            count += 1
            if max_frames is not None and count >= max_frames:
                break

    return out


def load_metrica_tracking(
    home_csv: Path,
    away_csv: Path,
    *,
    match_id: str = "metrica_sample",
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
    fps: float = 25.0,
    possession_radius_m: float = 2.0,
    max_frames: Optional[int] = None,
) -> List[FrameTrackingRecord]:
    """Load Metrica Home & Away CSVs into calibrated `FrameTrackingRecord`s."""
    home = _parse_metrica_tracking_csv(home_csv, 0, pitch_length_m, pitch_width_m, max_frames)
    away = _parse_metrica_tracking_csv(away_csv, 1, pitch_length_m, pitch_width_m, max_frames)

    all_frames = sorted(set(home.keys()) | set(away.keys()))
    records: List[FrameTrackingRecord] = []

    for fid in all_frames:
        h_entry = home.get(fid)
        a_entry = away.get(fid)
        timestamp = (h_entry[0] if h_entry else (a_entry[0] if a_entry else fid / fps))

        players: Dict[int, PlayerTrackState] = {}
        if h_entry:
            for pid, (x, y) in h_entry[1].items():
                players[pid] = PlayerTrackState(
                    track_id=pid,
                    team_id=0,
                    role="player",
                    foot_px=(x * 10.0, y * 10.0),
                    pitch_x=x,
                    pitch_y=y,
                    calibration_confidence=0.98,
                )
        if a_entry:
            for pid, (x, y) in a_entry[1].items():
                players[pid] = PlayerTrackState(
                    track_id=pid,
                    team_id=1,
                    role="player",
                    foot_px=(x * 10.0, y * 10.0),
                    pitch_x=x,
                    pitch_y=y,
                    calibration_confidence=0.98,
                )

        ball_xy = (h_entry[2] if (h_entry and h_entry[2] is not None) else (a_entry[2] if a_entry else None))
        ball = (
            BallTrackState(
                center_px=(ball_xy[0] * 10.0, ball_xy[1] * 10.0),
                pitch_x=ball_xy[0],
                pitch_y=ball_xy[1],
                calibration_confidence=0.98,
            )
            if ball_xy is not None
            else None
        )

        # Infer frame-level possession by nearest player within possession_radius_m
        poss = None
        if ball is not None and players:
            best_pid = None
            best_d = possession_radius_m
            for pid, p in players.items():
                if p.pitch_x is None or p.pitch_y is None:
                    continue
                d = math.hypot(ball.pitch_x - p.pitch_x, ball.pitch_y - p.pitch_y)
                if d <= best_d:
                    best_d = d
                    best_pid = pid
            if best_pid is not None:
                p = players[best_pid]
                poss = PossessionSnapshot(
                    player_id=best_pid,
                    team_id=p.team_id,
                    team_name="Team A" if p.team_id == 0 else "Team B",
                    distance_px=best_d * 10.0,
                    confidence=0.95,
                )

        records.append(
            FrameTrackingRecord(
                match_id=match_id,
                frame_id=fid,
                timestamp=timestamp,
                fps=fps,
                players=players,
                ball=ball,
                possession=poss,
                calibration_confidence=0.98,
            )
        )

    return records


def load_metrica_pass_ground_truth(events_csv: Path) -> List[Dict]:
    """Load Metrica Sports RawEventsData.csv PASS rows into Member 4 ground-truth dicts."""
    gt: List[Dict] = []
    with events_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ev_type = (row.get("Type") or "").strip().upper()
            if ev_type != "PASS":
                continue
            team_str = (row.get("Team") or "").strip().lower()
            team_id = 0 if team_str == "home" else 1
            start_f = _safe_float(row.get("Start Frame", ""))
            end_f = _safe_float(row.get("End Frame", ""))
            start_t = _safe_float(row.get("Start Time [s]", ""))
            end_t = _safe_float(row.get("End Time [s]", ""))
            from_str = (row.get("From") or "").strip()
            to_str = (row.get("To") or "").strip()

            offset = 0 if team_id == 0 else 100
            from_digits = "".join(ch for ch in from_str if ch.isdigit())
            to_digits = "".join(ch for ch in to_str if ch.isdigit())

            gt.append(
                {
                    "event_type": "pass",
                    "team_id": team_id,
                    "start_frame": int(start_f) if start_f is not None else 0,
                    "end_frame": int(end_f) if end_f is not None else 0,
                    "start_time": float(start_t) if start_t is not None else 0.0,
                    "end_time": float(end_t) if end_t is not None else 0.0,
                    "actor_track_id": (int(from_digits) + offset) if from_digits else -1,
                    "receiver_track_id": (int(to_digits) + offset) if to_digits else None,
                    "outcome": "completed" if to_digits else "incomplete",
                }
            )
    return gt
