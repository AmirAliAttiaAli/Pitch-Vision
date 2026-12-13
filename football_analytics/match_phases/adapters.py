"""Map the existing tracking, event and model outputs to temporal metric rows."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.match_phases"

from ..defensive_shape.metrics import METRICS
from ..tactical_data.preprocessing import Pitch, with_attacking_coordinates
from ..territory.metrics import Zones, valid_positions
from .aggregation import OBSERVATION_COLUMNS, PERIOD, metric_rows

FRAME = PERIOD + ["frame_id"]
EVENT = PERIOD[:2] + ["event_id"]


def _combine(parts: list[pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=OBSERVATION_COLUMNS)


def _phase(team: pd.Series, possession: pd.Series) -> np.ndarray:
    team, possession = team.astype("string"), possession.astype("string")
    known = team.notna() & possession.notna() & possession.ne("-1").fillna(False)
    in_possession = known & team.eq(possession).fillna(False)
    return np.select([in_possession.to_numpy(dtype=bool), known.to_numpy(dtype=bool)],
                     ["in_possession", "out_of_possession"], default="unknown")


def _clean(data: pd.DataFrame) -> pd.DataFrame:
    """Keep rows with no explicit replay or validity failure."""
    usable = pd.Series(True, index=data.index)
    for column in ("replay", "is_replay"):
        if column in data:
            usable &= ~data[column].astype("boolean").fillna(False)
    if "valid" in data:
        usable &= data["valid"].astype("boolean").fillna(True)
    return data.loc[usable].copy()


def tracking_metrics(
    tracking: pd.DataFrame, directions: Mapping[tuple[str, str, int, str], int],
    *, shape_frames: pd.DataFrame | None = None, control: pd.DataFrame | None = None,
    pitch: Pitch = Pitch(), max_gap_s: float = 0.15,
) -> pd.DataFrame:
    """Use valid same-shot frame intervals for shape, possession and territory."""
    if not np.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("max_gap_s must be finite and positive.")
    if not tracking["coordinate_frame"].eq("fixed_pitch").fillna(False).all():
        raise ValueError("Temporal tracking metrics require fixed-pitch coordinates.")
    if tracking[FRAME + ["timestamp_s"]].isna().any().any():
        raise ValueError("Tracking requires complete frame keys and timestamps.")
    rows = tracking.reset_index(drop=True).copy()
    rows["usable_frame"] = rows.index.isin(_clean(rows).index)
    rows["cut"] = rows["scene_cut"].astype("boolean").fillna(False) if "scene_cut" in rows else False
    frames = rows.groupby(FRAME, observed=True).agg(
        timestamp_s=("timestamp_s", "first"), timestamp_count=("timestamp_s", "nunique"),
        usable_frame=("usable_frame", "all"), cut=("cut", "any"),
    ).reset_index()
    if frames["timestamp_count"].gt(1).any() or frames.duplicated(PERIOD + ["timestamp_s"]).any():
        raise ValueError("Each frame in a period must have one unique timestamp.")
    if not np.isfinite(frames["timestamp_s"]).all() or frames["timestamp_s"].lt(0).any():
        raise ValueError("Tracking timestamps must be finite and non-negative.")
    frames = frames.sort_values(PERIOD + ["timestamp_s"])
    following = frames.groupby(PERIOD, observed=True)[["timestamp_s", "usable_frame", "cut"]].shift(-1)
    gap = following["timestamp_s"] - frames["timestamp_s"]
    keep = (frames["usable_frame"] & following["usable_frame"].astype("boolean").fillna(False)
            & ~following["cut"].astype("boolean").fillna(False) & gap.gt(0) & gap.le(max_gap_s + 1e-9))
    frames["end_s"] = following["timestamp_s"]
    intervals = frames.loc[keep, FRAME + ["timestamp_s", "end_s"]].copy()

    ball = rows.loc[rows["entity_type"].eq("ball")].copy()
    if ball.duplicated(FRAME).any():
        raise ValueError("Each tracking frame can have only one ball record.")
    ball["owner"] = ball.get("possession_team_id", pd.Series(pd.NA, index=ball.index)).astype("string")
    ball["owner"] = ball["owner"].where(ball["owner"].ne("-1").fillna(False) & valid_positions(ball, pitch))
    ball = ball[FRAME + ["coordinate_frame", "x_m", "y_m", "owner"]]
    intervals = intervals.merge(ball, on=FRAME, how="left", validate="one_to_one")
    known = intervals.loc[intervals["owner"].notna()].copy()
    known["team_id"] = known["owner"]
    known["phase"] = "in_possession"
    oriented = with_attacking_coordinates(known, directions, pitch=pitch)
    zone = Zones().classify(oriented["attack_x_m"], pitch)
    zoned = known.loc[zone.notna()].copy()
    attacking = zone.loc[zoned.index].eq("attacking").astype(float)

    teams = rows.loc[rows["entity_type"].eq("player") & rows["team_id"].notna(), PERIOD + ["team_id"]].drop_duplicates()
    teams = teams.loc[teams["team_id"].astype(str).ne("-1")]
    team_intervals = intervals.merge(teams, on=PERIOD, how="inner")
    team_intervals["phase"] = _phase(team_intervals["team_id"], team_intervals["owner"])
    labelled = team_intervals.loc[team_intervals["phase"].ne("unknown")]
    parts = [
        metric_rows(team_intervals, "tracking_seconds", 1.0),
        metric_rows(labelled, "possession_seconds", labelled["phase"].eq("in_possession").astype(float)),
        metric_rows(zoned, "attacking_third_possession_pct", 100 * attacking, denominator=1.0),
        metric_rows(zoned, "attacking_third_seconds", attacking),
    ]
    for table, columns in ((shape_frames, [*METRICS, "coverage"]), (control, ["control_pct"])):
        if table is None:
            continue
        usable = _clean(table).drop(columns=["timestamp_s", "end_s"], errors="ignore").merge(
            intervals[FRAME + ["timestamp_s", "end_s", "owner"]], on=FRAME, how="inner", validate="many_to_one"
        )
        usable["phase"] = _phase(usable["team_id"], usable["owner"])
        for column in columns:
            if column in usable:
                name = "player_coverage_pct" if column == "coverage" else column
                value = 100 * usable[column] if column == "coverage" else usable[column]
                parts.append(metric_rows(usable, name, value, denominator=1.0))
    return _combine(parts)


def event_metrics(
    events: pd.DataFrame,
    *, ppda_counted: pd.DataFrame | None = None, scored_xg: pd.DataFrame | None = None,
    scored_xt: pd.DataFrame | None = None, pitch: Pitch = Pitch(),
) -> pd.DataFrame:
    """Adapt field tilt actions, PPDA components and model values using event identities."""
    feed = _clean(events).reset_index(drop=True)
    for column in ("team_id", "possession_team_id"):
        feed[column] = feed.get(column, pd.Series(pd.NA, index=feed.index)).astype("string")
    if feed.duplicated(EVENT).any():
        raise ValueError("Temporal event metrics require unique event IDs within each match.")
    feed["phase"] = _phase(feed["team_id"], feed["possession_team_id"])
    parts = [metric_rows(feed, "event_feed_observations", 1.0)]
    x = feed.get("attack_x_m")
    if (x is None and "coordinate_frame" in feed and "x_m" in feed
            and feed["source"].eq("statsbomb").all()
            and feed["coordinate_frame"].eq("provider_relative").fillna(False).all()):
        x = feed["x_m"]
    if x is not None:
        kind = feed["event_type"].astype("string").str.casefold()
        qualifies = kind.isin(["pass", "carry", "dribble", "shot"]) & Zones().classify(x, pitch).eq("attacking")
        own = feed.loc[qualifies & feed["team_id"].notna(), PERIOD + ["team_id", "timestamp_s"]]
        teams = feed.loc[feed["team_id"].notna(), PERIOD + ["team_id"]].drop_duplicates()
        each_team = own.rename(columns={"team_id": "actor"}).merge(teams, on=PERIOD, how="inner")
        numerator = 100 * each_team["actor"].eq(each_team["team_id"]).astype(float)
        parts.append(metric_rows(each_team, "field_tilt_pct", numerator, denominator=1.0))
    if ppda_counted is not None:
        # calculate_ppda runs on one match and its ledger stores provider event IDs.
        if (len(feed[PERIOD[:3]].drop_duplicates()) > 1 or feed["event_id"].duplicated().any()):
            raise ValueError("The PPDA ledger requires a single event feed.")
        counted = ppda_counted[["event_id", "pressing_team_id", "count_as"]].merge(
            feed[EVENT + ["clock", "period", "timestamp_s", "possession_team_id"]],
            on="event_id", how="inner", validate="many_to_one",
        ).rename(columns={"pressing_team_id": "team_id"})
        counted["phase"] = _phase(counted["team_id"], counted["possession_team_id"])
        passes = counted["count_as"].eq("opposition_passes")
        actions = counted["count_as"].eq("defensive_actions")
        counted = counted.loc[passes | actions]
        parts.append(metric_rows(counted, "ppda", passes.astype(float), denominator=actions.astype(float)))
        parts.append(metric_rows(counted, "ppda_opposition_passes", passes.astype(float)))
        parts.append(metric_rows(counted, "ppda_defensive_actions", actions.astype(float)))
    metadata = feed[PERIOD + ["event_id", "team_id", "timestamp_s", "phase"]]
    for table, column, metric in ((scored_xg, "xg", "xg"), (scored_xt, "xt_added", "net_xt")):
        if table is not None:
            if metric == "net_xt" and "is_move" in table:
                table = table.loc[table["is_move"]]
            scored = metadata.merge(table[EVENT + [column]], on=EVENT, how="inner", validate="one_to_one")
            parts.append(metric_rows(scored, metric, scored[column]))
            parts.append(metric_rows(scored, f"{metric}_scored_actions", scored[column].notna().astype(float)))
            parts.append(metric_rows(scored, f"{metric}_eligible_actions", 1.0))
    return _combine(parts)


def pressure_metrics(episodes: pd.DataFrame) -> pd.DataFrame:
    """Attribute pressure episode counts and observed recoveries to episode onset."""
    rows = _clean(episodes).rename(columns={"pressing_team_id": "team_id", "start_s": "timestamp_s"})
    rows["end_s"] = np.nan
    rows["phase"] = "out_of_possession"
    known = rows.loc[rows["outcome"].notna() & rows["outcome"].ne("unobserved")]
    return _combine([
        metric_rows(rows, "pressure_episodes", 1.0),
        metric_rows(known, "pressure_recovery_pct", 100 * known["outcome"].eq("recovery").astype(float),
                    denominator=1.0),
    ])
