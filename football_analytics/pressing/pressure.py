"""Detect closing-down episodes from calibrated tracking and known possession."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.pressing"

from ..tactical_data.preprocessing import Pitch
from ..territory.metrics import PERIOD, valid_positions

EVENT_COLUMNS = PERIOD + [
    "pressing_team_id", "defender_id", "possession_team_id", "carrier_id",
    "start_s", "end_s", "duration_s", "x_m", "y_m", "min_distance_m",
    "peak_closing_speed_mps", "mean_defender_speed_mps", "mean_carrier_speed_mps",
    "trigger_event_id", "backward_pass_trigger", "touchline_pass_trigger", "outcome", "outcome_time_s",
]
Player = tuple[str, str]


@dataclass(frozen=True)
class PressureConfig:
    """Baseline thresholds in metres, seconds and metres per second."""

    distance_m: float = 5.0
    closing_speed_mps: float = 1.0
    defender_approach_mps: float = 0.5
    min_duration_s: float = 0.30
    max_gap_s: float = 0.15
    trigger_lookback_s: float = 2.0
    outcome_horizon_s: float = 3.0
    backward_distance_m: float = 3.0
    touchline_margin_m: float = 8.0
    touchline_movement_m: float = 3.0

    def __post_init__(self) -> None:
        if not all(np.isfinite(value) and value > 0 for value in vars(self).values()):
            raise ValueError("Pressure thresholds must be finite and positive.")


@dataclass(frozen=True)
class _Frame:
    time: float
    positions: dict[Player, np.ndarray]
    carrier: Player | None
    possession_team: str | None
    cut: bool


def _snapshots(tracking: pd.DataFrame, pitch: Pitch) -> list[_Frame]:
    """Build ordered player snapshots and recover carrier labels from ball rows."""
    frames = []
    for _, group in tracking.groupby("frame_id", observed=True, sort=False):
        if group["timestamp_s"].nunique(dropna=False) != 1:
            raise ValueError("Each frame must have one timestamp.")
        balls = group.loc[group["entity_type"].eq("ball")]
        if len(balls) > 1:
            raise ValueError("Each frame must have at most one ball row.")
        valid = valid_positions(group, pitch)
        players = group.loc[group["entity_type"].eq("player") & valid
                            & group["team_id"].notna() & group["player_id"].notna()]
        if "role" in players:
            players = players.loc[~players["role"].astype("string").str.casefold().eq("referee").fillna(False)]
        if players.duplicated(["team_id", "player_id"]).any():
            raise ValueError("Each player may appear only once per team and frame.")
        positions = {(str(row.team_id), str(row.player_id)): np.array([row.x_m, row.y_m], dtype=float)
                     for row in players.itertuples(index=False) if str(row.team_id) != "-1"}
        ball = balls.iloc[0] if len(balls) and valid_positions(balls, pitch).iloc[0] else None
        possession = None
        carrier = None
        if ball is not None and pd.notna(ball["possession_team_id"]) and str(ball["possession_team_id"]) != "-1":
            possession = str(ball["possession_team_id"])
            if pd.notna(ball["possession_player_id"]):
                key = (possession, str(ball["possession_player_id"]))
                if key in positions:
                    carrier = key
        cut = bool(group["scene_cut"].fillna(False).any()) if "scene_cut" in group else False
        frames.append(_Frame(float(group["timestamp_s"].iloc[0]), positions, carrier, possession, cut))
    frames.sort(key=lambda frame: frame.time)
    times = np.array([frame.time for frame in frames])
    if not (np.isfinite(times) & (times >= 0)).all() or not (np.diff(times) > 0).all():
        raise ValueError("Each period needs finite, unique, non-negative tracking timestamps.")
    return frames


def _pass_features(
    passes: pd.DataFrame, directions: Mapping[tuple[str, str, int, str], int],
    pitch: Pitch, config: PressureConfig,
) -> list[dict]:
    """Describe completed passes that move backward or toward a touchline."""
    features = []
    for row in passes.itertuples(index=False):
        if (pd.isna(row.team_id) or str(row.event_type).casefold() != "pass"
                or str(row.outcome).casefold() not in {"complete", "completed"}):
            continue
        coords = (row.x_m, row.y_m, row.end_x_m, row.end_y_m)
        if any(pd.isna(value) for value in (*coords, row.timestamp_s, row.end_timestamp_s)):
            continue
        if not (all(np.isfinite(value) for value in (*coords, row.timestamp_s, row.end_timestamp_s))
                and 0 <= row.timestamp_s <= row.end_timestamp_s
                and 0 <= row.x_m <= pitch.length and 0 <= row.end_x_m <= pitch.length
                and 0 <= row.y_m <= pitch.width and 0 <= row.end_y_m <= pitch.width):
            continue
        direction = directions.get((row.source, row.match_id, row.period, str(row.team_id)))
        backward = direction is not None and direction * (row.end_x_m - row.x_m) <= -config.backward_distance_m
        initial_width = min(row.y_m, pitch.width - row.y_m)
        final_width = min(row.end_y_m, pitch.width - row.end_y_m)
        touchline = final_width <= config.touchline_margin_m and initial_width - final_width >= config.touchline_movement_m
        if backward or touchline:
            receiver = getattr(row, "receiver_id", None)
            features.append(dict(
                event_id=row.event_id, team=str(row.team_id), receiver=None if pd.isna(receiver) else str(receiver),
                start=row.timestamp_s, end=row.end_timestamp_s, backward=backward, touchline=touchline,
            ))
    return sorted(features, key=lambda row: row["end"])


def _finish_episode(
    episode: dict, frames: list[_Frame], end_index: int, passes: list[dict], config: PressureConfig,
) -> dict | None:
    """Discard brief approaches and attach an observable follow-up outcome."""
    end_time = frames[end_index].time
    duration = end_time - episode["start_s"]
    if duration + 1e-9 < config.min_duration_s:
        return None
    episode["end_s"], episode["duration_s"] = end_time, duration
    for column in ("mean_defender_speed_mps", "mean_carrier_speed_mps"):
        episode[column] /= duration
    horizon = end_time + config.outcome_horizon_s
    coverage_end = end_time
    recovery_time = None
    for index in range(end_index + 1, len(frames)):
        frame = frames[index]
        if frame.cut or frame.time - frames[index - 1].time > config.max_gap_s + 1e-9:
            break
        if frame.possession_team is None:
            break
        coverage_end = min(frame.time, horizon)
        if frame.time <= horizon + 1e-9 and frame.possession_team != episode["possession_team_id"]:
            if frame.possession_team == episode["pressing_team_id"]:
                recovery_time = frame.time
            break
        if frame.time >= horizon:
            break
    backwards = next((p for p in passes if p["backward"] and p["team"] == episode["possession_team_id"]
                      and end_time <= p["start"] <= p["end"] <= coverage_end + 1e-9), None)
    if backwards is not None and (recovery_time is None or backwards["end"] < recovery_time):
        episode.update(outcome="backward_pass", outcome_time_s=backwards["end"])
    elif recovery_time is not None:
        episode.update(outcome="recovery", outcome_time_s=recovery_time)
    else:
        episode.update(outcome="no_outcome" if coverage_end >= horizon - 1e-9 else "unobserved",
                       outcome_time_s=np.nan)
    return episode


def _find_episodes(frames: list[_Frame], passes: list[dict], config: PressureConfig) -> list[dict]:
    """Track one episode per defender and carrier during contiguous closing intervals."""
    results = []
    active = {}
    segment_start = frames[0].time if frames else 0.0
    for index in range(1, len(frames)):
        previous, current = frames[index - 1], frames[index]
        dt = current.time - previous.time
        if current.cut or dt > config.max_gap_s + 1e-9:
            segment_start = current.time
        continuing = {}
        carrier = current.carrier
        if carrier is not None and carrier == previous.carrier and previous.time >= segment_start:
            old_carrier, new_carrier = previous.positions[carrier], current.positions[carrier]
            for defender, new_defender in current.positions.items():
                if defender[0] == carrier[0] or defender not in previous.positions:
                    continue
                old_defender = previous.positions[defender]
                before = np.linalg.norm(old_defender - old_carrier)
                after = np.linalg.norm(new_defender - new_carrier)
                closing = (before - after) / dt
                if max(before, after) > config.distance_m + 1e-9 or closing + 1e-9 < config.closing_speed_mps:
                    continue
                defender_velocity = (new_defender - old_defender) / dt
                approach = defender_velocity @ ((old_carrier - old_defender) / before)
                if approach + 1e-9 < config.defender_approach_mps:
                    continue
                key = (defender, carrier)
                episode = active.pop(key, None)
                if episode is None:
                    trigger = next((p for p in reversed(passes) if p["team"] == carrier[0]
                                    and (p["receiver"] is None or p["receiver"] == carrier[1])
                                    and p["start"] >= segment_start
                                    and previous.time - config.trigger_lookback_s <= p["end"] <= previous.time), None)
                    episode = dict(
                        pressing_team_id=defender[0], defender_id=defender[1],
                        possession_team_id=carrier[0], carrier_id=carrier[1], start_s=previous.time,
                        x_m=old_carrier[0], y_m=old_carrier[1], min_distance_m=after,
                        peak_closing_speed_mps=closing, mean_defender_speed_mps=0.0,
                        mean_carrier_speed_mps=0.0,
                        trigger_event_id=trigger["event_id"] if trigger else None,
                        backward_pass_trigger=bool(trigger and trigger["backward"]),
                        touchline_pass_trigger=bool(trigger and trigger["touchline"]),
                    )
                episode["min_distance_m"] = min(episode["min_distance_m"], after)
                episode["peak_closing_speed_mps"] = max(episode["peak_closing_speed_mps"], closing)
                carrier_velocity = (new_carrier - old_carrier) / dt
                episode["mean_defender_speed_mps"] += np.linalg.norm(defender_velocity) * dt
                episode["mean_carrier_speed_mps"] += np.linalg.norm(carrier_velocity) * dt
                continuing[key] = episode
        for episode in active.values():
            result = _finish_episode(episode, frames, index - 1, passes, config)
            if result is not None:
                results.append(result)
        active = continuing
    for episode in active.values():
        result = _finish_episode(episode, frames, len(frames) - 1, passes, config)
        if result is not None:
            results.append(result)
    return results


def detect_pressure(
    tracking: pd.DataFrame, passes: pd.DataFrame | None = None,
    *, directions: Mapping[tuple[str, str, int, str], int] | None = None,
    pitch: Pitch = Pitch(), config: PressureConfig = PressureConfig(),
) -> pd.DataFrame:
    """Estimate pressure episodes from a Task 1 fixed-pitch tracking table."""
    required = set(PERIOD + ["frame_id", "timestamp_s", "entity_type", "coordinate_frame",
                             "x_m", "y_m", "team_id", "player_id", "possession_team_id", "possession_player_id"])
    if missing := required.difference(tracking.columns):
        raise ValueError(f"Missing pressure tracking columns: {sorted(missing)}")
    if not tracking["coordinate_frame"].eq("fixed_pitch").fillna(False).all():
        raise ValueError("Pressure detection requires fixed-pitch coordinates in metres.")
    if tracking[PERIOD + ["frame_id"]].isna().any().any():
        raise ValueError("Pressure detection requires complete period and frame keys.")
    directions = {} if directions is None else directions
    if any(direction not in (-1, 1) for direction in directions.values()):
        raise ValueError("Directions must be +1 or -1.")
    pass_groups = {}
    if passes is not None and not passes.empty:
        required_pass = set(PERIOD + ["event_id", "event_type", "outcome", "team_id", "coordinate_frame",
                                      "timestamp_s", "end_timestamp_s", "x_m", "y_m", "end_x_m", "end_y_m"])
        if missing := required_pass.difference(passes.columns):
            raise ValueError(f"Missing pressure pass columns: {sorted(missing)}")
        if not passes["coordinate_frame"].eq("fixed_pitch").fillna(False).all():
            raise ValueError("Pressure pass triggers require fixed-pitch pass endpoints.")
        pass_groups = {key: _pass_features(group, directions, pitch, config)
                       for key, group in passes.groupby(PERIOD, observed=True, sort=False)}
    rows = []
    for key, group in tracking.groupby(PERIOD, observed=True, sort=False):
        for episode in _find_episodes(_snapshots(group, pitch), pass_groups.get(key, []), config):
            rows.append(dict(zip(PERIOD, key)) | episode)
    return pd.DataFrame(rows, columns=EVENT_COLUMNS).sort_values(
        PERIOD + ["start_s", "pressing_team_id", "defender_id"], ignore_index=True,
    )
