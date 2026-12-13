"""Aggregate event counts, event ratios and time-weighted metrics."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

PERIOD = ["source", "match_id", "clock", "period"]
KEYS = ["team_id", "metric"]
PHASES = {"in_possession", "out_of_possession", "unknown"}
OBSERVATION_COLUMNS = PERIOD + KEYS + [
    "timestamp_s", "end_s", "phase", "numerator", "denominator",
]
SUMMARY_COLUMNS = KEYS + [
    "phase", "numerator", "denominator", "value", "observations",
    "covered_s", "coverage_pct", "span_s",
]


@dataclass(frozen=True)
class MatchPhases:
    """Results recomputed from the same observations at each time scale."""

    match: pd.DataFrame
    periods: pd.DataFrame
    intervals: pd.DataFrame
    rolling: pd.DataFrame
    possession_phases: pd.DataFrame


def metric_rows(
    data: pd.DataFrame, metric: str, numerator: float | pd.Series,
    *, denominator: float | pd.Series | None = None,
) -> pd.DataFrame:
    """Adapt a metric to common evidence rows, dropping unavailable observations."""
    rows = data[PERIOD + ["team_id", "timestamp_s"]].copy()
    rows["metric"] = metric
    rows["phase"] = data["phase"] if "phase" in data else "unknown"
    rows["end_s"] = data["end_s"] if "end_s" in data else np.nan
    rows["numerator"] = numerator
    rows["denominator"] = np.nan if denominator is None else denominator
    usable = rows["numerator"].notna() & rows["team_id"].notna()
    if denominator is not None:
        usable &= rows["denominator"].notna()
    return rows.loc[usable, OBSERVATION_COLUMNS].reset_index(drop=True)


def _window(rows: pd.DataFrame, start: float, end: float) -> pd.DataFrame:
    """Clip duration observations and select point events in a half-open window."""
    instant = rows["end_s"].isna()
    overlap = np.minimum(rows["end_s"], end) - np.maximum(rows["timestamp_s"], start)
    selected = (instant & rows["timestamp_s"].ge(start) & rows["timestamp_s"].lt(end)) | overlap.gt(0)
    clipped = rows.loc[selected].copy()
    weight = overlap.loc[selected].fillna(1)
    clipped["covered_s"] = overlap.loc[selected]
    clipped["numerator"] *= weight
    clipped["denominator"] *= weight
    return clipped


def _summarize(rows: pd.DataFrame, span: float, *, by_phase: bool = False) -> pd.DataFrame:
    """Sum evidence, then divide once per ratio using its combined denominator."""
    keys = KEYS + (["phase"] if by_phase else [])
    groups = rows.groupby(keys, observed=True, sort=True)
    result = groups[["numerator", "denominator", "covered_s"]].sum(min_count=1)
    result["observations"] = groups.size()
    ratio = result["numerator"] / result["denominator"].replace(0, np.nan)
    result["value"] = result["numerator"].where(result["denominator"].isna(), ratio)
    result["span_s"] = span
    result["coverage_pct"] = 100 * result["covered_s"] / span
    if not by_phase:
        result["phase"] = "all"
    return result.reset_index()[SUMMARY_COLUMNS]


def _validate(
    observations: pd.DataFrame, bounds: Mapping[int, tuple[float, float]],
) -> pd.DataFrame:
    if missing := set(OBSERVATION_COLUMNS).difference(observations.columns):
        raise ValueError(f"Missing temporal observation columns: {sorted(missing)}")
    if not bounds or any(not (np.isfinite(a) and np.isfinite(b) and 0 <= a < b) for a, b in bounds.values()):
        raise ValueError("Supply finite start and end times for each period.")
    rows = observations[OBSERVATION_COLUMNS].copy()
    if (rows[PERIOD + KEYS].isna().any().any()
            or len(rows[PERIOD[:3]].drop_duplicates()) > 1 or not rows["period"].isin(bounds).all()):
        raise ValueError("Supply observations from one source, match and clock with known periods.")
    if not rows["phase"].isin(PHASES).all():
        raise ValueError("Invalid possession phase.")
    for column in ("timestamp_s", "numerator", "end_s", "denominator"):
        rows[column] = pd.to_numeric(rows[column], errors="raise").astype(float)
    timed = rows["end_s"].notna()
    ratios = rows["denominator"].notna()
    if (not np.isfinite(rows[["timestamp_s", "numerator"]].to_numpy()).all()
            or rows["timestamp_s"].lt(0).any()
            or not np.isfinite(rows.loc[timed, "end_s"]).all()
            or not rows.loc[timed, "end_s"].gt(rows.loc[timed, "timestamp_s"]).all()
            or not np.isfinite(rows.loc[ratios, "denominator"]).all()
            or rows.loc[ratios, "denominator"].lt(0).any()):
        raise ValueError("Invalid temporal evidence values or observation bounds.")
    if ratios.groupby(rows["metric"]).nunique().gt(1).any() or timed.groupby(rows["metric"]).nunique().gt(1).any():
        raise ValueError("Each metric must use a consistent reducer and timing convention.")
    ordered = rows.loc[timed].sort_values("timestamp_s")
    previous_end = ordered.groupby(["period", *KEYS], observed=True)["end_s"].shift()
    if (ordered["timestamp_s"] < previous_end - 1e-9).any():
        raise ValueError("Duration observations cannot overlap within one team, metric and period.")
    return rows


def aggregate_match(
    observations: pd.DataFrame,
    period_bounds: Mapping[int, tuple[float, float]],
    *,
    interval_sizes: tuple[float, ...] = (300, 900),
    rolling_s: float = 300,
    step_s: float = 60,
) -> MatchPhases:
    """Build match, period, fixed-window, rolling and possession-phase summaries."""
    if not all(np.isfinite(value) and value > 0 for value in (*interval_sizes, rolling_s, step_s)):
        raise ValueError("Temporal windows and steps must be finite and positive.")
    rows = _validate(observations, period_bounds)
    intervals, rolling, periods, clipped = [], [], [], []
    span = 0.0
    for period, (start, end) in sorted(period_bounds.items()):
        data = rows.loc[rows["period"].eq(period)]
        whole = _window(data, start, end)
        clipped.append(whole)
        span += end - start
        periods.append(_summarize(whole, end - start).assign(period=period, start_s=start, end_s=end))
        for size in dict.fromkeys(interval_sizes):
            for left in np.arange(start, end, size):
                right = min(left + size, end)
                intervals.append(_summarize(_window(data, left, right), right - left)
                                 .assign(period=period, start_s=left, end_s=right, window_s=size))
        for right in np.arange(start + rolling_s, end + 1e-9, step_s):
            right = min(right, end)
            left = right - rolling_s
            rolling.append(_summarize(_window(data, left, right), rolling_s)
                           .assign(period=period, start_s=left, end_s=right, window_s=rolling_s,
                                   period_start_s=start, step_s=step_s))
    full = pd.concat(clipped, ignore_index=True)
    window_columns = SUMMARY_COLUMNS + ["period", "start_s", "end_s", "window_s"]
    summaries = [
        _summarize(full, span), pd.concat(periods, ignore_index=True),
        pd.concat(intervals, ignore_index=True) if intervals else pd.DataFrame(columns=window_columns),
        (pd.concat(rolling, ignore_index=True) if rolling else
         pd.DataFrame(columns=window_columns + ["period_start_s", "step_s"])),
        _summarize(full, span, by_phase=True),
    ]
    identity = rows.iloc[0][PERIOD[:3]].to_dict() if len(rows) else dict.fromkeys(PERIOD[:3])
    return MatchPhases(*(table.assign(**identity) for table in summaries))


def detect_changes(
    intervals: pd.DataFrame, *, thresholds: Mapping[str, float],
    min_observations: int = 2, min_coverage_pct: float = 50,
) -> pd.DataFrame:
    """Flag adjacent fixed windows with a documented minimum absolute change."""
    if (not all(np.isfinite(value) and value > 0 for value in thresholds.values())
            or min_observations < 1 or not 0 <= min_coverage_pct <= 100):
        raise ValueError("Change thresholds and coverage limits are invalid.")
    keys = ["period", "window_s", *KEYS]
    data = intervals.loc[intervals["metric"].isin(thresholds)].sort_values(keys + ["start_s"]).copy()
    good = (data["value"].notna() & data["observations"].ge(min_observations)
            & (data["coverage_pct"].isna() | data["coverage_pct"].ge(min_coverage_pct)))
    data["reliable_value"] = data["value"].where(good)
    grouped = data.groupby(keys, observed=True)
    data["previous_value"] = grouped["reliable_value"].shift()
    data["change"] = data["reliable_value"] - data["previous_value"]
    adjacent = np.isclose(data["start_s"], grouped["end_s"].shift(), rtol=0, atol=1e-8)
    full_windows = np.isclose(data["span_s"], data["window_s"]) & np.isclose(
        grouped["span_s"].shift(), data["window_s"]
    )
    data["threshold"] = data["metric"].map(thresholds)
    return data.loc[adjacent & full_windows & data["change"].abs().ge(data["threshold"])].drop(
        columns="reliable_value"
    ).reset_index(drop=True)
