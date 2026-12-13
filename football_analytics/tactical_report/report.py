"""Select supported observations and render them as football report sentences."""

from dataclasses import dataclass

import pandas as pd

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.tactical_report"

from ..match_phases.aggregation import detect_changes
from .schema import ReportInput, validate_context, validate_tables


@dataclass(frozen=True)
class Metric:
    label: str
    section: str
    unit: str
    change: float
    minimum: int
    rate: bool = False
    tracked: bool = False


SECTIONS = ("Defensive shape", "Pressing", "Territory", "Chance creation and progression",
            "Half-by-half comparison", "Possession phases", "Changes within a half", "Team context")
METRICS = {
    "stretch_index_m": Metric("Stretch index", SECTIONS[0], "m", 3, 2, tracked=True),
    "defensive_line_height_m": Metric("Defensive-line height", SECTIONS[0], "m", 5, 2, tracked=True),
    "width_m": Metric("Team width", SECTIONS[0], "m", 5, 2, tracked=True),
    "ppda": Metric("PPDA", SECTIONS[1], "", 5, 5, rate=True),
    "pressure_episodes": Metric("Detected pressure episodes", SECTIONS[1], "", 3, 1, tracked=True),
    "pressure_recovery_pct": Metric("Recovery share of observed pressure outcomes", SECTIONS[1], "%", 15, 5, rate=True),
    "field_tilt_pct": Metric("Field tilt", SECTIONS[2], "%", 20, 10, rate=True),
    "attacking_third_possession_pct": Metric("Share of observed possession in the attacking third", SECTIONS[2],
                                             "%", 10, 2, tracked=True),
    "control_pct": Metric("Estimated pitch control in the visible area", SECTIONS[2], "%", 10, 2, tracked=True),
    "xg": Metric("Non-penalty xG", SECTIONS[3], "", 0.25, 2),
    "net_xt": Metric("Net xT from scored passes and carries", SECTIONS[3], "", 0.15, 5),
}
PHASE_METRICS = ("stretch_index_m", "defensive_line_height_m", "width_m", "control_pct")
MIN_TRACKING_COVERAGE = 50
MIN_PHASE_SECONDS = 60


def _record(row: pd.Series) -> dict:
    """Preserve unrounded source evidence and turn unavailable values into JSON nulls."""
    return {column: None if pd.isna(value) else value for column, value in row.to_dict().items()}


def _value(number: float, metric: Metric) -> str:
    if metric.label == "Detected pressure episodes":
        return f"{number:.0f}"
    return f"{number:.2f}{'%' if metric.unit == '%' else ' ' + metric.unit if metric.unit else ''}"


def _claim(section: str, text: str, evidence: list[dict], **details) -> dict:
    return {"section": section, "text": text, "evidence": evidence, **details}


def _sample(metrics: dict, name: str, row: pd.Series) -> tuple[list[dict], str, bool]:
    """Describe the sample and decide if it can support a comparison."""
    metric = METRICS[name]
    rows = [_record(row)]
    enough = row.observations >= metric.minimum
    if name in ("xg", "net_xt"):
        eligible = metrics.get(f"{name}_eligible_actions")
        scored = metrics.get(f"{name}_scored_actions")
        if eligible is not None and scored is not None:
            rows.extend((_record(eligible), _record(scored)))
            enough &= 0 < scored.value <= eligible.value and scored.value == row.observations
            if name == "xg":
                enough &= pd.notna(eligible.value) and scored.value >= 0.8 * eligible.value
                return rows, f"xG estimated for {scored.value:.0f} of {eligible.value:.0f} eligible shots", enough
            return rows, f"xT estimated for {scored.value:.0f} of {eligible.value:.0f} attempted moves", enough
        return rows, f"{row.observations:.0f} scored observations", False
    if metric.rate:
        enough &= pd.notna(row.denominator) and row.denominator >= metric.minimum
        if name == "ppda":
            return rows, f"{row.numerator:.0f} opposition passes ÷ {row.denominator:.0f} defensive actions", enough
        if name == "field_tilt_pct":
            return rows, f"{row.numerator / 100:.0f} of {row.denominator:.0f} combined attacking-third actions", enough
        return rows, f"{row.denominator:.0f} qualifying observations", enough
    if metric.tracked:
        coverage = metrics.get("tracking_seconds") if name == "pressure_episodes" else row
        if coverage is None or pd.isna(coverage.coverage_pct):
            return rows, "tracking coverage unavailable", False
        if name == "pressure_episodes":
            rows.append(_record(coverage))
        return rows, f"{coverage.coverage_pct:.1f}% of match or window time covered", (
            enough and coverage.coverage_pct >= MIN_TRACKING_COVERAGE
        )
    return rows, f"{row.observations:.0f} observations", enough


def _metrics(frame: pd.DataFrame) -> dict:
    return {row.metric: row for _, row in frame.iterrows()}


def _match_claims(metrics: dict) -> list[dict]:
    claims = []
    for name, metric in METRICS.items():
        row = metrics.get(name)
        if row is None:
            continue
        evidence, sample, supported = _sample(metrics, name, row)
        if pd.isna(row.value):
            if name == "ppda":
                claims.append(_claim(metric.section, f"PPDA was undefined ({sample}).", evidence,
                                     metric=name, support="limited"))
            continue
        claims.append(_claim(metric.section, f"{metric.label} was {_value(row.value, metric)} ({sample}).",
                             evidence, metric=name, support="sufficient" if supported else "limited"))
    return claims


def _pair(name: str, first: dict, second: dict) -> tuple[list[dict], float] | None:
    before, after = first.get(name), second.get(name)
    if before is None or after is None or pd.isna(before.value) or pd.isna(after.value):
        return None
    one, _, first_ok = _sample(first, name, before)
    two, _, second_ok = _sample(second, name, after)
    if first_ok and second_ok:
        return one + two, float(after.value - before.value)
    return None


def _half_claims(frame: pd.DataFrame) -> list[dict]:
    first = _metrics(frame.loc[frame["period"].eq(1)])
    second = _metrics(frame.loc[frame["period"].eq(2)])
    claims = []
    for name, metric in METRICS.items():
        result = _pair(name, first, second)
        if result is None:
            continue
        evidence, change = result
        if abs(change) < metric.change:
            continue
        direction = "rose" if change > 0 else "fell"
        before, after = first[name], second[name]
        wording = (
            f"{metric.label} {direction} from {_value(before.value, metric)} in the first half "
            f"to {_value(after.value, metric)} in the second half."
        )
        claims.append(_claim(SECTIONS[4], wording, evidence, metric=name, change=change,
                             threshold=metric.change, support="sufficient"))
    return claims


def _phase_claims(frame: pd.DataFrame) -> list[dict]:
    first = _metrics(frame.loc[frame["phase"].eq("in_possession")])
    second = _metrics(frame.loc[frame["phase"].eq("out_of_possession")])
    claims = []
    for name in PHASE_METRICS:
        inside, outside = first.get(name), second.get(name)
        if inside is None or outside is None or not all(
            row.covered_s >= MIN_PHASE_SECONDS and pd.notna(row.value) for row in (inside, outside)
        ):
            continue
        metric = METRICS[name]
        text = (f"{metric.label} averaged {_value(inside.value, metric)} in possession "
                f"and {_value(outside.value, metric)} out of possession "
                f"over {inside.covered_s:.0f} and {outside.covered_s:.0f} observed seconds, respectively.")
        claims.append(_claim(SECTIONS[5], text, [_record(inside), _record(outside)], metric=name,
                             change=float(outside.value - inside.value), support="sufficient"))
    return claims


def _window_claims(frame: pd.DataFrame) -> list[dict]:
    thresholds = {name: metric.change for name, metric in METRICS.items()}
    changes = detect_changes(frame, thresholds=thresholds)
    candidates = []
    windows = {key: _metrics(window) for key, window in frame.groupby(["period", "window_s", "start_s"])}
    for row in changes.itertuples(index=False):
        current = windows[(row.period, row.window_s, row.start_s)]
        previous_rows = frame.loc[frame["period"].eq(row.period) & frame["window_s"].eq(row.window_s)
                                  & frame["end_s"].sub(row.start_s).abs().le(1e-8)]
        previous = _metrics(previous_rows)
        result = _pair(row.metric, previous, current)
        if result is None:
            continue
        evidence, change = result
        metric = METRICS[row.metric]
        label = f"period {row.period:.0f}, minutes {previous[row.metric].start_s / 60:g}–{row.start_s / 60:g}"
        later = f"{row.start_s / 60:g}–{row.end_s / 60:g}"
        text = (f"{metric.label} went from {_value(row.previous_value, metric)} to {_value(row.value, metric)} "
                f"across consecutive windows ({label} and {later} on that period’s clock).")
        candidates.append((abs(change) / row.threshold, _claim(
            SECTIONS[6], text, evidence, metric=row.metric, change=change, threshold=row.threshold,
            support="sufficient"
        )))
    claims, used = [], set()
    for _, claim in sorted(candidates, key=lambda candidate: -candidate[0]):
        if claim["metric"] not in used:
            claims.append(claim)
            used.add(claim["metric"])
        if len(claims) == 3:
            break
    return claims


def _context_claims(context: dict) -> list[dict]:
    claims = []
    if formation := context.get("formation"):
        label, count, total = (formation[key] for key in ("label", "observed_frames", "sampled_frames"))
        text = f"The formation feed identified {label} in {count} of {total} sampled frames."
        claims.append(_claim(SECTIONS[7], text, [{"formation": dict(formation)}],
                             support="sufficient" if count / total >= 0.5 and total >= 20 else "limited"))
    if links := context.get("passing_links"):
        maximum = max(link["completed_passes"] for link in links)
        leading = [link for link in links if link["completed_passes"] == maximum]
        if len(leading) == 1:
            link = leading[0]
            unit = "pass" if maximum == 1 else "passes"
            text = (f"The most frequent supplied completed-pass link was {link['from_player']} to "
                    f"{link['to_player']} ({maximum} {unit}).")
        else:
            text = f"{len(leading)} supplied directed links shared the highest count of {maximum} completed passes."
        claims.append(_claim(SECTIONS[7], text, [{"passing_links": links}], support="sufficient"))
    return claims


def build_report(data: ReportInput) -> dict:
    """Build one versioned report with team-level claims and their source evidence."""
    identity, tables = validate_tables(data)
    team_ids = set(tables["match"]["team_id"])
    if any(not set(table["team_id"]).issubset(team_ids) for table in tables.values()):
        raise ValueError("Every team in the period, window and phase tables needs match-level evidence.")
    context = validate_context(data.context, identity, team_ids)
    teams = []
    for team_id in sorted(team_ids):
        match, periods, intervals, phases = (table.loc[table["team_id"].eq(team_id)] for table in tables.values())
        metrics = _metrics(match)
        claims = (_match_claims(metrics) + _half_claims(periods) + _phase_claims(phases)
                  + _window_claims(intervals) + _context_claims(context.get(team_id, {})))
        if "pass_candidates" in metrics:
            count = metrics["pass_candidates"]
            noun = "pass candidate" if count.value == 1 else "pass candidates"
            claims.append(_claim(SECTIONS[7], f"The event detector supplied {count.value:.0f} {noun}.",
                                 [_record(count)], metric="pass_candidates", support="limited"))
        teams.append({
            "team_id": team_id, "team_name": str(data.team_names.get(team_id, team_id)),
            "claims": claims,
            "sections_without_claims": [section for section in SECTIONS
                                        if all(claim["section"] != section for claim in claims)],
        })
    return {
        "schema_version": 1, "match": identity, "teams": teams,
        "method": {
            "tracking_comparison_min_coverage_pct": MIN_TRACKING_COVERAGE,
            "possession_comparison_min_seconds_per_phase": MIN_PHASE_SECONDS,
            "change_thresholds": {name: metric.change for name, metric in METRICS.items()},
            "notes": [
                "Evidence labels use sample-size and coverage rules. Change thresholds flag descriptive differences.",
                "Lower PPDA means fewer opposition passes per defensive action in the configured pressing zone.",
                "Non-penalty xG measures shot quality. Net xT sums the change in threat for successful, scored moves.",
                "Attempted moves include actions excluded by the xT scoring rules. Half totals include stoppage time.",
            ],
        },
    }


def _markdown(text: str) -> str:
    text = " ".join(text.split())
    for token in ("\\", "`", "*", "_", "[", "]", "<", ">", "&", "|", "!", "#"):
        text = text.replace(token, "\\" + token)
    return text


def render_markdown(report: dict) -> str:
    """Render the same claims in a human-readable report without recomputing evidence."""
    match = report["match"]
    scope = "clip" if match.get("scope") == "clip" else "match"
    lines = [f"# Tactical {scope} report · {_markdown(match['match_id'])}", "",
             f"Source {_markdown(match['source'])}.", ""]
    for team in report["teams"]:
        lines.extend((f"## {_markdown(team['team_name'])}", ""))
        for section in SECTIONS:
            claims = [claim for claim in team["claims"] if claim["section"] == section]
            if claims:
                lines.extend((f"### {section}", ""))
                for claim in claims:
                    suffix = " *(Limited evidence)*" if claim["support"] == "limited" else ""
                    lines.append(f"- {_markdown(claim['text'])}{suffix}")
                lines.append("")
        if missing := team["sections_without_claims"]:
            lines.extend(("**Sections without supported statements**", "", ", ".join(missing) + ".", ""))
    lines.extend(("## Reading the report", ""))
    lines.extend(f"- {note}" for note in report["method"]["notes"])
    return "\n".join(lines) + "\n"
