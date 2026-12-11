# Task 9 — Automated tactical summaries

Task 9 turns Task 8 tables into a readable Markdown report and a structured JSON report. Both use the same team-level observations. Each JSON observation includes the source values, period or window, and sample or coverage used to produce it.

## Research to know

| Topic | What it means here |
| --- | --- |
| Data-to-text generation | Convert rows of match data into sentences. The report does not need a generative model because metric names, values and interpretations are defined in advance. |
| Content selection and document planning | Decide which comparisons deserve a sentence, then group those sentences into defensive shape, pressing, territory, chance creation, possession phases and team context. |
| Templates and language generation | Choose words such as “rose” or “fell” from the sign of the measured change. Put the rounded numbers into a fixed sentence. Keep full precision in JSON. |
| Factual consistency | Check that each value matches its numerator and denominator, check match and team identity, and attach the original evidence to every observation. Mark thin samples and leave unsupported sections without observations. |
| Tactical interpretation | PPDA is passes allowed per qualifying defensive action in a configured zone. Field tilt is a share of attacking-third actions. xG summarizes shot quality, and net xT summarizes changes in threat from the moves scored upstream. Each sentence stays within what its metric measures. |

The four stages of a data-to-text system are signal analysis, interpretation, document planning, and wording. Tasks 1–8 prepare and summarize the data. Task 9 selects and phrases the observations. [Reiter, *An Architecture for Data-to-Text Systems*](https://aclanthology.org/W07-2315/)

## Mathematics and selection rules

- For a half or fixed-window comparison, calculate `change = later_value - earlier_value`. Compare its absolute value with the metric's threshold, using the unrounded values. For example, a PPDA drop from 14.50 to 7.81 is about 6.69, which exceeds the rule of 5. The template reports that it fell. The report can describe a measurement without attributing it to a tactical decision.
- For ratios, the sample comes from the qualifying denominator. PPDA comparisons require at least five defensive actions on each side of the comparison. Field tilt requires at least ten combined qualifying actions. Tracking comparisons require at least 50% time coverage. Possession comparisons require at least 60 observed seconds in each phase.
- xG comparisons require at least two scored observations per half or window and xG estimates for at least 80% of eligible shots. xT comparisons require at least five scored moves. Its attempted-move count includes incomplete actions that the xT model intentionally leaves unscored.
- For changes within a half, reuse Task 8's adjacent, full-window rule. Rank qualifying changes by `abs(change) / threshold`, which compares changes against each metric's own threshold. Report up to three changes per team, with one per metric.
- Evidence labels describe sample support. Thresholds are descriptive heuristics. There is no statistical significance test or causal inference. Half totals include stoppage time. The half-to-half comparison uses periods 1 and 2.

## Files and integration

| File | Entry points |
| --- | --- |
| `schema.py` | `ReportInput.from_phases` accepts a Task 8 result in memory. `ReportInput.from_csv` reads the four Task 8 CSVs. `validate_tables` checks shape, identity and arithmetic. `validate_context` checks optional team feeds. |
| `report.py` | `build_report` selects observations and assembles evidence. Its helpers produce match summaries, half comparisons, possession comparisons, significant window changes, and optional team context. `render_markdown` displays the same claims as the JSON. |
| `run.py` | `main` is the command-line entry point. It exports `tactical_report.md` and `tactical_report.json`. |
| `tests/test_tactical_report.py` | Exercises report selection, missing and sparse evidence, arithmetic and provenance checks, CSV/JSON types, and optional team context. |

Tasks 2–7 feed Task 8. Pass its `MatchPhases` object to `build_report(ReportInput.from_phases(phases))` or use its exported `match.csv`, `periods.csv`, `fixed_windows.csv` and `possession_phases.csv`. This module uses Pandas and the Python standard library. It needs no trained language model or API.

The JSON root contains `schema_version`, `match`, `teams` and `method`. Each team contains its ID, display name, claims and sections without claims. Each claim contains its section, sentence, sample-support label, and evidence. Comparisons also include the unrounded change and, where relevant, the threshold. Missing values serialize as JSON null.

### Formation and passing network

When those project members supply their outputs, a caller can pass them through `ReportInput.context` or the CLI's `--context` flag. The input uses the same source, match ID and string team IDs as Task 8:

```json
{
  "schema_version": 1,
  "source": "footballiq",
  "match_id": "example",
  "teams": {
    "0": {
      "formation": {"label": "4-3-3", "observed_frames": 90, "sampled_frames": 120},
      "passing_links": [
        {"from_player": "7", "to_player": "10", "completed_passes": 12}
      ]
    }
  }
}
```

Formation observations describe sampled frames. Passing observations describe the supplied directed links and explicitly handle tied counts. The held-out StatsBomb example provides events. Defensive shape, tracked possession comparisons and teammate context were checked with controlled fixtures. They require the corresponding feeds in an end-to-end video run.

## Run from the repo root

```powershell
python football_analytics/tactical_report/run.py
```

The default run reads `artifacts/match_phases` and writes
`tactical_report.md` and `tactical_report.json` under
`artifacts/tactical_report`. Run `football_analytics/match_phases/run.py`
first if you need to generate the CSVs. Pass a directory to read other
match-phase CSVs, use `--report-dir` to change the output location, or
supply team names with `--team "773=Switzerland"` and `--team "909=Turkey"`.
Use the JSON to trace each statement back to its values and sample.
