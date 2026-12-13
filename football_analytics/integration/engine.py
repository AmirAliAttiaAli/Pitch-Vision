"""Run the existing tactical modules from a shared match or clip input."""

from dataclasses import dataclass

import pandas as pd

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.integration"

from ..defensive_shape.metrics import calculate_frame_shapes
from ..expected_goals.model import XGModel, predict_xg
from ..expected_threat.model import XTModel, score_xt
from ..match_phases.adapters import event_metrics, pressure_metrics, tracking_metrics
from ..match_phases.aggregation import OBSERVATION_COLUMNS, PERIOD, MatchPhases, aggregate_match, metric_rows
from ..pressing.ppda import calculate_ppda
from ..pressing.pressure import PressureConfig, detect_pressure
from ..tactical_data.preprocessing import with_attacking_coordinates
from ..tactical_report import ReportInput, build_report
from ..territory.control import pitch_control
from ..territory.metrics import spatial_occupancy, valid_positions
from .schema import AnalysisInput, validate_input


@dataclass(frozen=True)
class AnalysisResult:
    """Intermediate tables, temporal summaries, report and run diagnostics."""

    tables: dict[str, pd.DataFrame]
    phases: MatchPhases
    report: dict | None
    diagnostics: dict


def _usable(rows: pd.DataFrame) -> pd.Series:
    keep = pd.Series(True, index=rows.index)
    for flag in ("replay", "is_replay"):
        if flag in rows:
            keep &= ~rows[flag].astype("boolean").fillna(False)
    if "valid" in rows:
        keep &= rows["valid"].astype("boolean").fillna(True)
    return keep


def _orient_events(events: pd.DataFrame, data: AnalysisInput) -> pd.DataFrame:
    events = events.loc[_usable(events)].reset_index(drop=True).copy()
    if "end_timestamp_s" not in events:
        events["end_timestamp_s"] = float("nan")
    fixed = events["coordinate_frame"].eq("fixed_pitch")
    relative = events["coordinate_frame"].eq("provider_relative")
    for x, y in (("x_m", "y_m"), ("end_x_m", "end_y_m")):
        for column in (x, y):
            events[column] = pd.to_numeric(events.get(column, pd.Series(float("nan"), index=events.index)),
                                           errors="raise").astype(float)
        valid = events[x].between(0, data.pitch.length) & events[y].between(0, data.pitch.width)
        events.loc[~valid, [x, y]] = float("nan")
    oriented = with_attacking_coordinates(events.loc[fixed], data.directions, pitch=data.pitch)
    for coordinate in ("x_m", "y_m", "end_x_m", "end_y_m"):
        name = "end_attack_" + coordinate[4:] if coordinate.startswith("end_") else "attack_" + coordinate
        events[name] = events[coordinate].where(relative)
        events.loc[fixed, name] = oriented[name]
    return events


def _tracking_outputs(data: AnalysisInput, events: pd.DataFrame | None,
                      pressure_config: PressureConfig) -> tuple[dict, list[str], pd.DataFrame]:
    tracking = data.tracking.copy()
    for column in ("x_m", "y_m"):
        tracking[column] = pd.to_numeric(tracking[column], errors="raise").astype(float)
    frames = [*PERIOD, "frame_id"]
    valid_rows = _usable(tracking)
    valid_frames = valid_rows.groupby([tracking[key] for key in frames]).transform("all")
    tracking["valid"] = valid_frames
    usable = tracking.loc[valid_frames]
    shape = calculate_frame_shapes(usable, directions=data.directions, pitch=data.pitch)
    occupancy = spatial_occupancy(usable, pitch=data.pitch)
    # Keep invalid frames as empty snapshots so pressure episodes cannot bridge them.
    pressure_tracking = tracking.assign(visible=tracking.get("visible", pd.Series(True, index=tracking.index))
                                        .astype("boolean").fillna(True) & valid_frames)
    passes = None if events is None else events.loc[events["coordinate_frame"].eq("fixed_pitch")]
    episodes = detect_pressure(pressure_tracking, passes, directions=data.directions,
                               pitch=data.pitch, config=pressure_config)
    control = []
    if "full_pitch_visible" in usable:
        for key, frame in usable.groupby(frames, observed=True, sort=False):
            if not frame["full_pitch_visible"].astype("boolean").fillna(False).all():
                continue
            players = frame.loc[frame["entity_type"].eq("player") & valid_positions(frame, data.pitch)]
            counts = players.groupby("team_id", observed=True)["player_id"].nunique()
            if len(counts) != 2 or not counts.ge(7).all():
                continue
            _, totals = pitch_control(frame, visible_bounds=(0, 0, data.pitch.length, data.pitch.width),
                                      pitch=data.pitch, min_players_per_team=7)
            control.append(totals.loc[totals["team_id"].notna()].assign(**dict(zip(frames, key))))
    control_frames = pd.concat(control, ignore_index=True) if control else None
    rows = tracking_metrics(tracking, data.directions, shape_frames=shape, control=control_frames,
                            pitch=data.pitch, max_gap_s=pressure_config.max_gap_s)
    tables = {"tracking": tracking, "defensive_shape_frames": shape, "spatial_occupancy": occupancy,
              "pressure_episodes": episodes}
    if control_frames is not None:
        tables["pitch_control_frames"] = control_frames
    notices = [] if control else ["Pitch control requires confirmed full-pitch visibility and enough players on both teams."]
    return tables, notices, pd.concat([rows, pressure_metrics(episodes)], ignore_index=True)


def analyze_match(
    data: AnalysisInput, *, xg_model: XGModel | None = None, xt_model: XTModel | None = None,
    pressure_config: PressureConfig = PressureConfig(),
) -> AnalysisResult:
    """Compute only the metrics supported by the supplied coordinate and event feeds."""
    validate_input(data)
    if ((xg_model is not None and xg_model.pitch != data.pitch)
            or (xt_model is not None and xt_model.grid.pitch != data.pitch)):
        raise ValueError("Model and input pitch dimensions must agree.")
    tables, observations, notices = {}, [], list(data.notes)
    events = None if data.events is None or data.events.empty else _orient_events(data.events, data)
    if data.tracking is None or data.tracking.empty:
        notices.append("Calibrated tracking is unavailable. Shape, pitch control and tracking-based pressure are unavailable.")
    else:
        outputs, messages, rows = _tracking_outputs(data, events, pressure_config)
        tables.update(outputs)
        observations.append(rows)
        notices.extend(messages)
        if data.tracking.loc[data.tracking["entity_type"].eq("ball"), "possession_team_id"].isna().all():
            notices.append("No tracked ball ownership was supplied for possession-based analysis.")
    capabilities = data.capabilities
    if "complete_ppda_feed" not in capabilities:
        notices.append("PPDA requires a complete feed of passes and defensive actions in the observed periods.")
    if "shots" not in capabilities or xg_model is None:
        notices.append("xG requires a shot feed with pitch coordinates and the saved model.")
    if "passes_and_carries" not in capabilities or xt_model is None:
        notices.append("xT requires a movement-event feed with pitch start and end coordinates and the saved model.")
    if events is None or events.empty:
        notices.append("No usable events were supplied in the selected scope.")
    if events is not None and not events.empty:
        tables["events"] = events
        ledger = scored_xg = scored_xt = None
        if "complete_ppda_feed" in capabilities:
            candidates = events["event_type"].astype("string").str.casefold().isin(
                ["pass", "interception", "tackle", "foul committed", "dribbled past", "duel"]
            )
            if events.loc[candidates, ["attack_x_m", "team_id"]].isna().any().any():
                notices.append("PPDA was withheld because some candidate actions lack oriented locations or team IDs.")
            else:
                ppda = calculate_ppda(events, periods=tuple(data.bounds), pitch=data.pitch)
                ledger = ppda.counted_events
                tables.update(ppda_match=ppda.match, ppda_periods=ppda.periods, ppda_ledger=ledger)
        if "shots" in capabilities and xg_model is not None:
            scored_xg = tables["scored_xg"] = predict_xg(events, xg_model)
        if "passes_and_carries" in capabilities and xt_model is not None:
            scored_xt = tables["scored_xt"] = score_xt(events, xt_model)
        observations.append(event_metrics(events, ppda_counted=ledger, scored_xg=scored_xg,
                                          scored_xt=scored_xt, pitch=data.pitch))
        if "is_candidate" in events:
            candidates = events.loc[events["is_candidate"].fillna(False) & events["event_type"].eq("pass")]
            observations.append(metric_rows(candidates, "pass_candidates", 1.0))
    rows = (pd.concat(observations, ignore_index=True) if observations
            else pd.DataFrame(columns=OBSERVATION_COLUMNS))
    phases = aggregate_match(rows, data.bounds)
    report = None
    if not phases.match.empty:
        report = build_report(ReportInput.from_phases(phases, team_names=data.team_names, context=data.team_context))
        report["match"]["scope"] = data.scope
        report["method"]["notes"].extend(notices)
    diagnostics = {
        "schema_version": 1, "source": data.source, "match_id": data.match_id, "scope": data.scope,
        "period_bounds": {str(key): list(value) for key, value in data.bounds.items()},
        "capabilities": sorted(capabilities), "notes": notices,
        "available_metrics": sorted(phases.match["metric"].unique()),
        "output_rows": {table: len(frame) for table, frame in tables.items()},
    }
    return AnalysisResult(tables | {"observations": rows}, phases, report, diagnostics)
