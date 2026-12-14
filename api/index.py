"""
FootballIQ / Pitch-Vision FastAPI Backend (Vercel Python + Supabase PostgreSQL).

Exposes REST endpoints under `/api/*` wired directly to Member 4's
`football_analytics` engine and persists analyzed matches, pass events,
offside geometry checks, and passing networks to Supabase.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from football_analytics.evaluation.event_evaluator import (
    evaluate_offside_events,
    evaluate_pass_events,
)
from football_analytics.offside.offside_estimator import OffsideConfig, OffsideEstimator
from football_analytics.passing.pass_detector import PassDetector, PassDetectorConfig
from football_analytics.passing.passing_network import PassingNetworkBuilder
from football_analytics.passing.temporal_model import TemporalPassScorer
from football_analytics.schemas import (
    BallTrackState,
    FrameTrackingRecord,
    PlayerTrackState,
    PossessionSnapshot,
)

app = FastAPI(
    title="FootballIQ / Pitch-Vision API",
    version="1.0.0",
    description="Member 4 Football Tactical Analytics & Event Detection API backed by Supabase.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _supabase_config() -> tuple[str, str]:
    url = (
        os.getenv("SUPABASE_URL")
        or os.getenv("NEXT_PUBLIC_SUPABASE_URL")
        or ""
    ).rstrip("/")
    key = (
        os.getenv("SUPABASE_SERVICE_ROLE_KEY")
        or os.getenv("SUPABASE_ANON_KEY")
        or os.getenv("NEXT_PUBLIC_SUPABASE_ANON_KEY")
        or os.getenv("NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY")
        or ""
    )
    if not url or not key:
        raise HTTPException(
            status_code=500,
            detail="Supabase environment variables (SUPABASE_URL / SUPABASE_ANON_KEY) are not configured.",
        )
    return url, key


def _sb_headers(key: str, *, prefer: Optional[str] = None) -> Dict[str, str]:
    headers = {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    if prefer:
        headers["Prefer"] = prefer
    return headers


def _sb_request(
    method: str,
    path: str,
    *,
    params: Optional[Dict[str, str]] = None,
    payload: Any = None,
    prefer: Optional[str] = None,
) -> Any:
    base_url, key = _supabase_config()
    endpoint = f"{base_url}/rest/v1/{path.lstrip('/')}"
    try:
        with httpx.Client(timeout=20.0) as client:
            resp = client.request(
                method,
                endpoint,
                headers=_sb_headers(key, prefer=prefer),
                params=params,
                json=payload,
            )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Supabase connection error: {exc}") from exc

    if resp.status_code >= 400:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase error ({resp.status_code}): {resp.text[:400]}",
        )
    if not resp.text.strip():
        return None
    return resp.json()


class AnalyzeRequest(BaseModel):
    match_id: Optional[str] = Field(default=None, description="Optional unique match slug")
    title: str = Field(default="Uploaded Tracking Clip", min_length=1, max_length=160)
    source_type: str = Field(default="tracking_jsonl")
    team_a_name: str = Field(default="Team A", min_length=1, max_length=60)
    team_b_name: str = Field(default="Team B", min_length=1, max_length=60)
    team_0_direction: int = Field(default=1)
    tracking_jsonl: Optional[str] = None
    records: Optional[List[Dict[str, Any]]] = None
    ground_truth_passes: Optional[List[Dict[str, Any]]] = None
    ground_truth_offside: Optional[List[Dict[str, Any]]] = None


class SampleAnalyzeRequest(BaseModel):
    title: str = Field(default="Live Calibrated Tactical Simulation", min_length=1, max_length=160)
    team_a_name: str = Field(default="Home XI (Team A)", min_length=1, max_length=60)
    team_b_name: str = Field(default="Away XI (Team B)", min_length=1, max_length=60)
    striker_x: float = Field(default=87.5, ge=55.0, le=102.0)
    defender_line_x: float = Field(default=84.0, ge=55.0, le=98.0)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip().lower()).strip("_")
    return slug[:48] or f"match_{int(time.time())}"


def _build_offside_snapshot(
    rec: Optional[FrameTrackingRecord], use_metric: bool
) -> Optional[Dict[str, Any]]:
    if rec is None:
        return None
    players = [
        {
            "track_id": pid,
            "team_id": pl.team_id,
            "role": pl.role,
            "x": round(pl.position(prefer_metric=use_metric)[0], 2),
            "y": round(pl.position(prefer_metric=use_metric)[1], 2),
        }
        for pid, pl in rec.players.items()
        if (not use_metric or pl.has_metric_coords)
    ]
    ball = None
    if rec.ball is not None and (not use_metric or rec.ball.has_metric_coords):
        bx, by = rec.ball.position(prefer_metric=use_metric)
        ball = {"x": round(bx, 2), "y": round(by, 2)}
    return {"players": players, "ball": ball}


def _run_and_persist(
    *,
    match_id: str,
    title: str,
    source_type: str,
    team_a_name: str,
    team_b_name: str,
    team_0_direction: int,
    records: List[FrameTrackingRecord],
    ground_truth_passes: Optional[List[Dict[str, Any]]] = None,
    ground_truth_offside: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    if len(records) < 3:
        raise HTTPException(status_code=400, detail="At least 3 chronological tracking frames are required.")
    if team_0_direction not in (-1, 1):
        raise HTTPException(status_code=400, detail="team_0_direction must be 1 or -1.")

    for r in records:
        r.match_id = match_id

    directions = {0: team_0_direction, 1: -team_0_direction}
    scorer = TemporalPassScorer()
    detector = PassDetector(
        PassDetectorConfig(attacking_direction_by_team=directions),
        temporal_scorer=scorer,
    )
    try:
        passes = detector.detect_passes(records)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    builder = PassingNetworkBuilder(team_names={0: team_a_name, 1: team_b_name})
    networks = builder.build_all_teams(passes, records=records)

    off_estimator = OffsideEstimator(OffsideConfig(attacking_direction_by_team=directions))
    offsides = off_estimator.evaluate_passes(records, passes)

    rec_by_frame = {r.frame_id: r for r in records}
    coord_mode = (
        "metric_pitch"
        if any(p.coordinate_mode == "metric_pitch" for p in passes)
        or any(pl.has_metric_coords for r in records for pl in r.players.values())
        else "pixel_fallback"
    )
    scene_cuts = [r.frame_id for r in records if r.scene_cut]

    summary = {
        "frames_processed": len(records),
        "ball_detected_frames": sum(1 for r in records if r.ball is not None),
        "possession_frames": sum(1 for r in records if r.possession is not None),
        "passes_detected": len(passes),
        "completed_passes": sum(1 for e in passes if e.outcome == "completed"),
        "interceptions": sum(1 for e in passes if e.outcome == "interception"),
        "incomplete_passes": sum(1 for e in passes if e.outcome == "incomplete"),
        "progressive_passes": sum(1 for e in passes if e.is_progressive),
        "offside_checks": len(offsides),
        "offside_decisions": {
            "offside": sum(1 for e in offsides if e.decision == "offside"),
            "onside": sum(1 for e in offsides if e.decision == "onside"),
            "ambiguous_uncertain": sum(
                1 for e in offsides if e.decision == "ambiguous_uncertain"
            ),
        },
        "temporal_scorer": "kinematic_heuristic",
    }

    evaluation = None
    if ground_truth_passes is not None or ground_truth_offside is not None:
        pass_eval = (
            evaluate_pass_events(passes, ground_truth_passes)
            if ground_truth_passes is not None
            else None
        )
        off_eval = (
            asdict(evaluate_offside_events(offsides, ground_truth_offside))
            if ground_truth_offside is not None
            else None
        )
        evaluation = {
            "pass_evaluation": pass_eval,
            "offside_evaluation": off_eval,
        }

    # Replace any existing match with same ID cleanly
    _sb_request("DELETE", "matches", params={"id": f"eq.{match_id}"})

    match_row = {
        "id": match_id,
        "title": title,
        "source_type": source_type,
        "coordinate_mode": coord_mode,
        "fps": float(records[0].fps),
        "frames_processed": len(records),
        "scene_cuts": scene_cuts,
        "team_a_name": team_a_name,
        "team_b_name": team_b_name,
        "summary": summary,
        "evaluation": evaluation,
    }
    inserted_matches = _sb_request(
        "POST", "matches", payload=match_row, prefer="return=representation"
    )
    saved_match = inserted_matches[0] if inserted_matches else match_row

    pass_rows = []
    for p in passes:
        d = p.to_dict()
        pass_rows.append(
            {
                "match_id": match_id,
                "event_id": d["event_id"],
                "start_frame": d["start_frame"],
                "end_frame": d["end_frame"],
                "start_time": d["start_time"],
                "end_time": d["end_time"],
                "actor_track_id": d["actor_track_id"],
                "receiver_track_id": d["receiver_track_id"],
                "team_id": d["team_id"],
                "receiver_team_id": d["receiver_team_id"],
                "outcome": d["outcome"],
                "pass_length_class": d["pass_length_class"],
                "is_progressive": d["is_progressive"],
                "distance_m": d["distance_m"],
                "distance_px": d["distance_px"],
                "ball_speed_mps": d["ball_speed_mps"],
                "ball_speed_px_per_sec": d["ball_speed_px_per_sec"],
                "start_pos": list(d["start_pos"]),
                "end_pos": list(d["end_pos"]),
                "coordinate_mode": d["coordinate_mode"],
                "confidence": d["confidence"],
                "temporal_model_score": d["temporal_model_score"],
                "uncertainty_flags": d["uncertainty_flags"],
                "participants": d["participants"],
            }
        )
    if pass_rows:
        _sb_request("POST", "pass_events", payload=pass_rows)

    offside_rows = []
    for o in offsides:
        d = o.to_dict()
        snap = _build_offside_snapshot(
            rec_by_frame.get(o.frame_id), o.coordinate_mode == "metric_pitch"
        )
        offside_rows.append(
            {
                "match_id": match_id,
                "event_id": d["event_id"],
                "frame_id": d["frame_id"],
                "timestamp": d["timestamp"],
                "pass_event_id": d["pass_event_id"],
                "actor_track_id": d["actor_track_id"],
                "target_track_id": d["target_track_id"],
                "team_id": d["team_id"],
                "second_last_defender_id": d["second_last_defender_id"],
                "attacking_direction": d["attacking_direction"],
                "offside_line_x": d["offside_line_x"],
                "attacker_x": d["attacker_x"],
                "ball_x": d["ball_x"],
                "margin_m": d["margin_m"],
                "margin_px": d["margin_px"],
                "uncertainty_m": d["uncertainty_m"],
                "uncertainty_px": d["uncertainty_px"],
                "decision": d["decision"],
                "confidence": d["confidence"],
                "coordinate_mode": d["coordinate_mode"],
                "uncertainty_flags": d["uncertainty_flags"],
                "snapshot": snap,
            }
        )
    if offside_rows:
        _sb_request("POST", "offside_events", payload=offside_rows)

    net_rows = []
    for tid, net in networks.items():
        nd = net.to_dict()
        net_rows.append(
            {
                "match_id": match_id,
                "team_id": tid,
                "team_name": nd["team_name"],
                "coordinate_mode": nd["coordinate_mode"],
                "summary": nd["summary"],
                "nodes": nd["nodes"],
                "edges": nd["edges"],
            }
        )
    if net_rows:
        _sb_request("POST", "passing_networks", payload=net_rows)

    return {
        "match": saved_match,
        "pass_events": pass_rows,
        "offside_events": offside_rows,
        "passing_networks": net_rows,
    }


def _generate_simulated_match(
    match_id: str, striker_x: float, defender_line_x: float, fps: float = 25.0
) -> List[FrameTrackingRecord]:
    base_players = {
        10: (0, 38.0, 34.0),
        8: (0, 56.0, 26.0),
        7: (0, 62.0, 48.0),
        9: (0, striker_x, 36.0),
        11: (0, defender_line_x + 0.18, 20.0),
        1: (1, 100.0, 34.0),
        4: (1, defender_line_x, 35.0),
        5: (1, defender_line_x - 8.0, 22.0),
        6: (1, 66.0, 44.0),
        99: (-1, 58.0, 38.0),
    }
    records: List[FrameTrackingRecord] = []
    for f in range(180):
        poss_pid: Optional[int] = None
        if f <= 10:
            ball_xy, poss_pid = (38.0, 34.0), 10
        elif f < 25:
            t = (f - 10) / 15.0
            ball_xy = (38.0 + 18.0 * t, 34.0 - 8.0 * t)
        elif f <= 35:
            ball_xy, poss_pid = (56.0, 26.0), 8
        elif f < 52:
            t = (f - 35) / 17.0
            ball_xy = (56.0 + 6.0 * t, 26.0 + 22.0 * t)
        elif f <= 62:
            ball_xy, poss_pid = (62.0, 48.0), 7
        elif f < 90:
            t = (f - 62) / 28.0
            ball_xy = (62.0 + (striker_x - 62.0) * t, 48.0 - 12.0 * t)
        elif f <= 100:
            ball_xy, poss_pid = (striker_x, 36.0), 9
        elif f < 118:
            t = (f - 100) / 18.0
            ball_xy = (striker_x + (defender_line_x - striker_x) * t, 36.0 - 1.0 * t)
        elif f <= 128:
            ball_xy, poss_pid = (defender_line_x, 35.0), 4
        elif f < 146:
            t = (f - 128) / 18.0
            ball_xy = (defender_line_x + (66.0 - defender_line_x) * t, 35.0 + 9.0 * t)
        elif f <= 152:
            ball_xy, poss_pid = (66.0, 44.0), 6
        elif f <= 156:
            ball_xy, poss_pid = (38.0, 34.0), 10
        elif f < 175:
            t = (f - 156) / 19.0
            ball_xy = (38.0 + (defender_line_x + 0.18 - 38.0) * t, 34.0 - 14.0 * t)
        else:
            ball_xy, poss_pid = (defender_line_x + 0.18, 20.0), 11

        players = {
            tid: PlayerTrackState(
                track_id=tid,
                team_id=team_id,
                role="referee" if team_id == -1 else "player",
                bbox=(x * 12 - 14, y * 10 - 55, x * 12 + 14, y * 10),
                confidence=0.93,
                foot_px=(x * 12.0, y * 10.0),
                pitch_x=x,
                pitch_y=y,
                calibration_confidence=0.92,
            )
            for tid, (team_id, x, y) in base_players.items()
        }
        ball = BallTrackState(
            bbox=(ball_xy[0] * 12 - 5, ball_xy[1] * 10 - 5, ball_xy[0] * 12 + 5, ball_xy[1] * 10 + 5),
            confidence=0.90,
            center_px=(ball_xy[0] * 12.0, ball_xy[1] * 10.0),
            pitch_x=ball_xy[0],
            pitch_y=ball_xy[1],
            calibration_confidence=0.92,
        )
        poss = None
        if poss_pid is not None:
            t_id = base_players[poss_pid][0]
            poss = PossessionSnapshot(
                player_id=poss_pid,
                team_id=t_id,
                team_name="Team A" if t_id == 0 else "Team B",
                distance_px=10.0,
                confidence=0.92,
            )
        records.append(
            FrameTrackingRecord(
                match_id=match_id,
                frame_id=f,
                timestamp=f / fps,
                fps=fps,
                players=players,
                ball=ball,
                possession=poss,
                calibration_confidence=0.92,
                scene_cut=(f == 153),
                frame_width=1280,
                frame_height=720,
            )
        )
    return records


@app.get("/api/health")
def health() -> Dict[str, Any]:
    try:
        rows = _sb_request("GET", "matches", params={"select": "id", "limit": "1"})
        db_ok = True
        sample_count = len(rows or [])
    except HTTPException as exc:
        return {"status": "degraded", "database_connected": False, "error": exc.detail}
    return {
        "status": "ok",
        "service": "footballiq-member4-api",
        "database_connected": db_ok,
        "has_seeded_matches": sample_count > 0,
    }


@app.get("/api/matches")
def list_matches() -> Dict[str, Any]:
    rows = _sb_request(
        "GET",
        "matches",
        params={"select": "*", "order": "created_at.desc"},
    )
    return {"matches": rows or []}


@app.get("/api/matches/{match_id}")
def get_match(match_id: str) -> Dict[str, Any]:
    matches = _sb_request(
        "GET", "matches", params={"id": f"eq.{match_id}", "select": "*", "limit": "1"}
    )
    if not matches:
        raise HTTPException(status_code=404, detail=f"Match '{match_id}' not found.")

    pass_events = _sb_request(
        "GET",
        "pass_events",
        params={"match_id": f"eq.{match_id}", "select": "*", "order": "start_frame.asc"},
    )
    offside_events = _sb_request(
        "GET",
        "offside_events",
        params={"match_id": f"eq.{match_id}", "select": "*", "order": "frame_id.asc"},
    )
    passing_networks = _sb_request(
        "GET",
        "passing_networks",
        params={"match_id": f"eq.{match_id}", "select": "*", "order": "team_id.asc"},
    )
    return {
        "match": matches[0],
        "pass_events": pass_events or [],
        "offside_events": offside_events or [],
        "passing_networks": passing_networks or [],
    }


@app.delete("/api/matches/{match_id}")
def delete_match(match_id: str) -> Dict[str, Any]:
    _sb_request("DELETE", "matches", params={"id": f"eq.{match_id}"})
    return {"deleted": True, "match_id": match_id}


@app.post("/api/analyze")
def analyze_tracking(req: AnalyzeRequest) -> Dict[str, Any]:
    raw_records: List[Dict[str, Any]] = []
    if req.records is not None:
        raw_records = req.records
    elif req.tracking_jsonl:
        for idx, line in enumerate(req.tracking_jsonl.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw_records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid JSONL at line {idx}: {exc}"
                ) from exc
    else:
        raise HTTPException(
            status_code=400, detail="Provide either 'tracking_jsonl' or 'records'."
        )

    try:
        records = [FrameTrackingRecord.from_dict(item) for item in raw_records]
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid FrameTrackingRecord payload: {exc}"
        ) from exc

    match_id = _slugify(req.match_id or f"{req.title}_{int(time.time())}")
    return _run_and_persist(
        match_id=match_id,
        title=req.title,
        source_type=req.source_type,
        team_a_name=req.team_a_name,
        team_b_name=req.team_b_name,
        team_0_direction=req.team_0_direction,
        records=records,
        ground_truth_passes=req.ground_truth_passes,
        ground_truth_offside=req.ground_truth_offside,
    )


@app.post("/api/analyze/sample")
def analyze_sample(req: SampleAnalyzeRequest) -> Dict[str, Any]:
    match_id = _slugify(f"sim_{int(time.time())}")
    records = _generate_simulated_match(
        match_id=match_id,
        striker_x=req.striker_x,
        defender_line_x=req.defender_line_x,
    )
    return _run_and_persist(
        match_id=match_id,
        title=req.title,
        source_type="calibrated_metric",
        team_a_name=req.team_a_name,
        team_b_name=req.team_b_name,
        team_0_direction=1,
        records=records,
    )
