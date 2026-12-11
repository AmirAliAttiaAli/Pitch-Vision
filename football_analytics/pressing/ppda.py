"""Count opposition passes and defensive actions in one pressing zone."""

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


@dataclass(frozen=True)
class PPDAResult:
    """Counts and ratios by match, period and window, with the contributing events."""

    match: pd.DataFrame
    periods: pd.DataFrame
    windows: pd.DataFrame
    counted_events: pd.DataFrame


def _counts(counted: pd.DataFrame, keys: list[str], index: pd.Index) -> pd.DataFrame:
    """Sum qualifying events and retain slices with zero counts."""
    columns = ["opposition_passes", "defensive_actions"]
    result = (counted.groupby(keys + ["count_as"], observed=True).size()
              .unstack("count_as").reindex(index=index, columns=columns)
              .fillna(0).astype(int))
    result.columns.name = None
    result["ppda"] = result["opposition_passes"] / result["defensive_actions"].replace(0, np.nan)
    return result.reset_index()


def calculate_ppda(
    events: pd.DataFrame,
    *,
    pitch: Pitch = Pitch(),
    zone_start: float = 0.40,
    window_s: float = 300.0,
    periods: tuple[int, ...] = (1, 2),
) -> PPDAResult:
    """Calculate PPDA for both teams in a match using period-relative clocks.

    Supply the full event table. Use either standardized StatsBomb coordinates
    or explicit actor-oriented coordinates in `attack_x_m`.
    """
    if not np.isfinite(zone_start) or not 0 <= zone_start < 1:
        raise ValueError("zone_start must be a fraction in [0, 1).")
    if not np.isfinite(window_s) or window_s <= 0:
        raise ValueError("window_s must be finite and positive.")
    required = {"source", "match_id", "event_id", "team_id", "period", "clock",
                "timestamp_s", "event_type", "subtype", "outcome"}
    missing = required.difference(events.columns)
    if missing:
        raise ValueError(f"Missing PPDA columns: {sorted(missing)}")
    if len(events[["source", "match_id"]].drop_duplicates()) != 1:
        raise ValueError("PPDA expects one match from one source.")
    if events[["source", "match_id", "event_id"]].isna().any().any() or events["event_id"].duplicated().any():
        raise ValueError("PPDA requires unique event IDs within the match.")
    teams = sorted(events["team_id"].dropna().astype(str).unique())
    if len(teams) != 2:
        raise ValueError("Provide match events from both teams.")

    selected = events.loc[events["period"].isin(periods)].copy()
    if selected.empty or not selected["clock"].eq("period_elapsed").fillna(False).all():
        raise ValueError("Selected periods need events on a period-relative clock.")
    timestamps = selected["timestamp_s"].to_numpy(dtype=float, na_value=np.nan)
    if not (np.isfinite(timestamps) & (timestamps >= 0)).all():
        raise ValueError("Selected events need finite non-negative timestamps.")
    selected["window_index"] = np.floor(np.nextafter(timestamps / window_s, np.inf)).astype(int)
    selected["team_id"] = selected["team_id"].astype("string")

    if "attack_x_m" in selected:
        x = selected["attack_x_m"]
    elif (selected["source"].eq("statsbomb").all()
          and selected["coordinate_frame"].eq("provider_relative").fillna(False).all()):
        x = selected["x_m"]
    else:
        raise ValueError("Provide actor-oriented attack_x_m for this event feed.")
    kind = selected["event_type"].astype("string").str.casefold().fillna("")
    subtype = selected["subtype"].astype("string").str.casefold().fillna("")
    outcome = selected["outcome"].astype("string").str.casefold().fillna("")
    passes = (kind.eq("pass") & outcome.isin(["complete", "completed"])
              & x.between(0, (1 - zone_start) * pitch.length) & selected["team_id"].notna())
    actions = (
        kind.isin(["interception", "tackle", "foul committed", "dribbled past"])
        | (kind.eq("duel") & subtype.eq("tackle"))
        | (kind.eq("pass") & subtype.eq("interception"))
    )
    actions &= x.between(zone_start * pitch.length, pitch.length) & selected["team_id"].notna()
    opponents = {teams[0]: teams[1], teams[1]: teams[0]}
    columns = ["event_id", "team_id", "period", "timestamp_s", "event_type", "subtype", "window_index"]
    counted = pd.concat([
        selected.loc[passes, columns].assign(
            count_as="opposition_passes", pressing_team_id=selected.loc[passes, "team_id"].map(opponents),
            attack_x_m=x.loc[passes],
        ),
        selected.loc[actions, columns].assign(
            count_as="defensive_actions", pressing_team_id=selected.loc[actions, "team_id"],
            attack_x_m=x.loc[actions],
        ),
    ], ignore_index=True).sort_values(["period", "timestamp_s"], kind="stable", ignore_index=True)

    team_key = "pressing_team_id"
    match = _counts(counted, [team_key], pd.Index(teams, name=team_key))
    last_windows = selected.groupby("period", observed=True)["window_index"].max().sort_index()
    period_index = pd.MultiIndex.from_product([last_windows.index, teams], names=["period", team_key])
    by_period = _counts(counted, ["period", team_key], period_index)
    window_index = pd.MultiIndex.from_tuples(
        [(period, window, team) for period, last in last_windows.items()
         for window in range(last + 1) for team in teams],
        names=["period", "window_index", team_key],
    )
    windows = _counts(counted, ["period", "window_index", team_key], window_index)
    windows["start_s"] = windows["window_index"] * window_s
    windows["end_s"] = windows["start_s"] + window_s
    for table in (match, by_period, windows):
        table.rename(columns={team_key: "team_id"}, inplace=True)
    return PPDAResult(match, by_period, windows, counted)
