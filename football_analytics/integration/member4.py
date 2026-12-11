"""Read the teammate's exported video records without importing their checkout."""

from collections import Counter
import json
from math import isfinite, nextafter, inf
from pathlib import Path

import pandas as pd

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.integration"

from ..tactical_data.preprocessing import Pitch
from .schema import AnalysisInput, EVENT_COLUMNS, TRACKING_COLUMNS


def _id(value) -> str | None:
    return None if value is None or str(value) == "-1" else str(value)


def _metric_pair(x, y, pitch: Pitch) -> tuple[float | None, float | None]:
    if (isinstance(x, (int, float)) and isinstance(y, (int, float))
            and 0 <= x <= pitch.length and 0 <= y <= pitch.width):
        return x, y
    return None, None


def _network_context(directory: Path, common: dict, team_ids: set[str], passes: list[dict]) -> dict:
    path = directory / "passing_networks.json"
    teams = {}
    if path.is_file():
        networks = json.loads(path.read_text(encoding="utf-8"))
        completed = Counter((str(event["team_id"]), str(event["player_id"]), str(event["receiver_id"]))
                            for event in passes if event["outcome"] == "completed")
        for team, graph in networks.items():
            if graph["match_id"] != common["match_id"] or str(graph["team_id"]) != team:
                raise ValueError("Passing network identity does not match the video export.")
            if team not in team_ids:
                continue
            links = []
            for edge in graph["edges"]:
                sender, receiver = str(edge["source_id"]), str(edge["target_id"])
                if completed[(team, sender, receiver)] != edge["weight"]:
                    raise ValueError("Passing link count does not match the completed pass candidates.")
                links.append({"from_player": sender, "to_player": receiver, "completed_passes": edge["weight"]})
            if links:
                teams[team] = {"passing_links": links}
    return {"schema_version": 1, "source": common["source"], "match_id": common["match_id"], "teams": teams}


def read_member4_clip(
    directory: Path, *, period: int, team_0_direction: int | None = None,
    duration_s: float | None = None, pitch: Pitch = Pitch(),
) -> tuple[AnalysisInput, dict]:
    """Adapt one continuous video excerpt and audit calibration, roles and possession."""
    with (directory / "tracking_records.jsonl").open(encoding="utf-8-sig") as file:
        records = [json.loads(line) for line in file if line.strip()]
    if not records:
        raise ValueError("Member 4 export contains no tracking records.")
    common = {"source": "footballiq_video", "match_id": str(records[0]["match_id"]),
              "period": period, "clock": "period_elapsed"}
    roles, outcomes = Counter(), Counter()
    frames, passes = [], []
    metric_player_frames = metric_ball_frames = possession_frames = 0
    last_frame, last_time = -1, -1.0
    fps = float(records[0]["fps"])
    if not isfinite(fps) or fps <= 0:
        raise ValueError("Member 4 export requires a positive source frame rate.")
    for record in records:
        frame, time = record["frame_id"], record["timestamp"]
        if (str(record["match_id"]) != common["match_id"] or record["fps"] != fps
                or type(frame) is not int or frame <= last_frame or not isfinite(time) or time <= last_time):
            raise ValueError("Member 4 export must contain one clip on a single ordered clock.")
        last_frame, last_time = frame, time
        keys = dict(common, frame_id=frame, timestamp_s=time, coordinate_frame="fixed_pitch",
                    scene_cut=record.get("scene_cut", False), is_replay=record.get("is_replay", False),
                    valid=record.get("valid", True))
        possession = record.get("possession") or {}
        ball = record.get("ball") or {}
        x, y = _metric_pair(ball.get("pitch_x"), ball.get("pitch_y"), pitch)
        owner, carrier = _id(possession.get("team_id")), _id(possession.get("player_id"))
        possession_frames += owner is not None
        metric_ball_frames += x is not None
        frames.append(dict(keys, entity_type="ball", x_m=x, y_m=y, team_id=None, player_id=None,
                           possession_team_id=owner, possession_player_id=carrier,
                           calibration_confidence=ball.get("calibration_confidence")))
        has_player = False
        for player in record["players"].values():
            role = str(player.get("role", "unknown")).casefold()
            roles[role] += 1
            team, track = _id(player.get("team_id")), _id(player.get("track_id"))
            official = role == "referee"
            x, y = _metric_pair(player.get("pitch_x"), player.get("pitch_y"), pitch)
            has_player |= not official and team is not None and x is not None
            frames.append(dict(keys, entity_type="official" if official else "player",
                               team_id=None if official else team, player_id=track, role=role,
                               x_m=x, y_m=y, possession_team_id=None, possession_player_id=None,
                               confidence=player.get("confidence"),
                               calibration_confidence=player.get("calibration_confidence")))
        metric_player_frames += has_player
    raw_passes = json.loads((directory / "pass_events.json").read_text(encoding="utf-8"))
    for event in raw_passes:
        if str(event["match_id"]) != common["match_id"] or str(event["event_type"]).casefold() != "pass":
            raise ValueError("Expected pass candidates belonging to the supplied clip.")
        outcome = str(event["outcome"]).casefold()
        outcomes[outcome] += 1
        metric = event["coordinate_mode"] == "metric_pitch"
        coordinates = {}
        for prefix, field in (("", "start_pos"), ("end_", "end_pos")):
            point = event.get(field) or [None, None]
            x, y = _metric_pair(*point, pitch) if metric else (None, None)
            coordinates.update({prefix + "x_m": x, prefix + "y_m": y})
        passes.append(dict(common, event_id=str(event["event_id"]), event_type="pass", subtype=None,
                           coordinate_frame="fixed_pitch" if metric else "pixel_only",
                           team_id=_id(event["team_id"]), possession_team_id=_id(event["team_id"]),
                           player_id=_id(event["actor_track_id"]), receiver_id=_id(event["receiver_track_id"]),
                           frame_id=event["start_frame"], end_frame_id=event["end_frame"],
                           timestamp_s=event["start_time"], end_timestamp_s=event["end_time"],
                           outcome=outcome, confidence=event.get("confidence"), is_candidate=True, **coordinates))
    tracking = pd.DataFrame(frames) if metric_player_frames else None
    events = pd.DataFrame(passes) if passes else pd.DataFrame(columns=EVENT_COLUMNS)
    observed_teams = set(events["team_id"].dropna())
    if tracking is not None:
        observed_teams.update(tracking["team_id"].dropna())
    names = {team: {"0": "Team A", "1": "Team B"}.get(team, team) for team in observed_teams}
    directions = {} if team_0_direction is None else {
        (common["source"], common["match_id"], period, "0"): team_0_direction,
        (common["source"], common["match_id"], period, "1"): -team_0_direction,
    }
    context = _network_context(directory, common, observed_teams, passes)
    notes = (
        "This excerpt is a pipeline smoke test. Pass candidates and team labels come from the upstream detector.",
        "The passing network uses tracker IDs and heuristic outcomes. It has no independent labels for this clip.",
    )
    end = nextafter(last_time + 1 / fps, inf) if duration_s is None else duration_s
    if not isfinite(end) or end <= last_time:
        raise ValueError("Clip duration must include the last sampled frame.")
    data = AnalysisInput(common["source"], common["match_id"], "clip", {period: (0, end)},
                         tracking=tracking, events=events, directions=directions, team_names=names,
                         team_context=context, pitch=pitch, notes=notes)
    audit = {
        "source_fps": fps, "first_source_frame": records[0]["frame_id"], "last_source_frame": last_frame,
        "sampled_frames": len(records), "duration_s": end,
        "frames_with_metric_players": metric_player_frames, "frames_with_metric_ball": metric_ball_frames,
        "frames_with_possession_label": possession_frames, "detection_rows_by_role": dict(sorted(roles.items())),
        "pass_candidates_by_outcome": dict(sorted(outcomes.items())),
    }
    return data, audit
