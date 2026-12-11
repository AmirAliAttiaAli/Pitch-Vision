# Task 8 — Temporal aggregation and match-phase analysis

Task 8 groups timestamped tactical observations so you can compare halves, look for changes within a half, and see how a team behaves with and without the ball. It uses the metrics from Tasks 2–7. The temporal calculations use grouping, overlap and arithmetic.

## Research and mathematics

| Concept | How it works here |
| --- | --- |
| Time series and match segmentation | Sort the observations by time and keep a separate clock for each match period. A period can include stoppage time. A window never crosses halftime. |
| Fixed windows | Group observations into consecutive five- and fifteen-minute windows by default. An event on a boundary starts the next window. The last window of a period can be shorter. |
| Rolling windows and smoothing | Recalculate the previous five minutes once per minute by default. Adjacent windows share observations, which can smooth noise and also make one incident visible at several consecutive points. |
| Possession phases | Compare observations where the team owns the ball with those where its opponent owns it. Keep unknown ownership in its own group. These labels describe possession. Tactical categories such as build-up and counter-attack have richer definitions. |
| Tactical trend detection | Compare full, adjacent fixed windows of the same length, in the same period, for the same team and metric. Flag the change when both windows meet evidence requirements and the absolute difference reaches the metric's threshold. |

For xG, net xT and counts, add the observed values. If three shots score 0.10, 0.25 and 0.05 xG, their total is 0.40. Net xT includes positive and negative values and uses the successful moves scored by Task 7.

For ratios, pool numerators and denominators before dividing. If two windows have 20 passes and 4 defensive actions, then 30 passes and 2 actions, combined PPDA is `(20 + 30) / (4 + 2) = 8.33`. Field tilt uses the same approach with each team's attacking-third actions divided by both teams' combined actions. Pressing recovery percentage uses only episodes with observed outcomes.

For tracking averages, multiply a frame metric by the seconds it represents inside the window, sum those products, and divide by valid seconds. If the line is 40 m high for 2 seconds and 50 m for 1 second, the average is `(40 × 2 + 50 × 1) / 3 = 43.33 m`. A tracking interval that overlaps a window boundary contributes only its overlap to each window.

Further reading on [rolling windows and missing observations](https://pandas.pydata.org/docs/user_guide/window.html) and [FIFA's tactical phase definitions](https://www.fifatrainingcentre.com/en/game/performance-analysis/football-language-analysis/the-fifa-football-language.php).

## Files and entry points

| File | Role |
| --- | --- |
| `adapters.py` | `tracking_metrics` joins defensive shape and optional pitch control to valid consecutive frames, labels possession, and measures time in the attacking third. `event_metrics` restores model timestamps via event IDs and builds PPDA and field-tilt counts. `pressure_metrics` converts pressure episodes into onset counts and recovery evidence. |
| `aggregation.py` | `metric_rows` builds a shared observation table. `aggregate_match` clips observations to the relevant windows and returns match, period, fixed, rolling and possession phase tables. `detect_changes` reports rule-based changes with both values, the difference and the threshold. |
| `plots.py` | `plot_trends` draws one panel per metric and period. Missing rolling values leave gaps. |
| `run.py` | `main` loads one StatsBomb match and the saved xG/xT models, then exports six CSVs and a four-metric timeline when rolling data is available. |
| `tests/test_match_phases.py` | Tests clock boundaries, ratio pooling, time weighting, coverage, possession labels, replay exclusions, pressure outcomes, change rules and chart gaps. |

## Run the event example

From the repo root, with Pandas, NumPy, Matplotlib and the Task 6 model dependencies installed:

```powershell
python football_analytics/match_phases/run.py
Invoke-Item "artifacts/match_phases/tactical_timeline.png"
```

The default run reads `.venv/task6-data/3788765.json` and the saved models in
`Model/xg` and `Model/xt`. It writes reports to `artifacts/match_phases` and
uses the local `matches.json` for team names when available. Pass a match file
to analyze another match, `--match-index` to supply its team names, and
`--report-dir` to choose where reports go. The event-only example covers
PPDA, field tilt, xG and net xT. Tracking tests use controlled fixtures with
known answers.

## Integration and coverage

- In the team pipeline, pass each adapter the canonical frames or events and corresponding tactical outputs. Tasks 2 and 3 supply shape and pitch control keyed by source, match, clock, period and frame ID. Task 5 supplies pressure episodes. Task 4 supplies the PPDA ledger. Tasks 6 and 7 supply individual predictions keyed by source, match and event ID. The upstream video and event pipelines need to preserve these IDs, a common clock, and any known validity, replay, scene-cut and ownership flags.
- Concatenate the compatible observation tables and call `aggregate_match(rows, bounds)` with actual period bounds in the same clock. Harmonize source identity, team IDs and timestamps before combining inputs from different providers. Keep streams separate when this alignment is unavailable.
- The tracking adapter skips intervals crossing a flagged scene cut, touching a flagged invalid or replay frame, or exceeding the configurable gap limit of 0.15 seconds. It also requires a valid visible ball position for ownership and ball territory. Replay and invalid flags depend on the upstream pipeline. Pressure counts use episode onset and recovery summaries exclude unobserved outcomes.
- Each summary preserves `numerator`, `denominator`, `observations` and `span_s`. Duration metrics also expose `covered_s` and `coverage_pct`. Coverage divides by the entire window or match, including for an individual possession phase. For point events, use event and scored-action counts. The xG counts cover eligible shots and the net xT counts cover attempted passes and carries from the model output. Some attempted moves are intentionally unscored. A missing value or row means insufficient observed evidence. An observed zero is retained, and a ratio with a zero denominator is undefined.
- Possession summaries group the entire match. Field tilt uses actions by both teams for its denominator and is recorded under `unknown` in the phase table. To compare territory by possession phase, use tracked attacking-third possession and pitch control when available.
- The event example flags PPDA changes of 5, field tilt changes of 20 percentage points, xG changes of 0.25 and net xT changes of 0.15. The default rule requires at least two observations in both windows and at least 50% coverage for duration metrics. These thresholds are configurable descriptive rules. A flag alone provides no evidence about the cause of the change.
