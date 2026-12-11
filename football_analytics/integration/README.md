# Task 10 — Evaluation and integration

The integration engine connects Member 5's tracking, event, model and report modules. Use `analyze_match(AnalysisInput(...))` from Python or the CLI from a checkout. An input can describe a complete match or a clip. All observations in a run share one source, match ID, coordinate convention per feed, and period-relative clock.

## Research and methods

| Topic | Application |
| --- | --- |
| Unit and integration testing | Verify a calculation against a number worked out by hand. Then send the same data through the adapters, temporal summaries, and report export. |
| Ground truth | Use labels produced independently of the algorithm. The pressure fixture has a known defender and interval by construction. Real broadcast precision and recall need a separate human annotation of the clip. |
| Precision, recall and F1 | Pressure precision is matched detections divided by all detections. Recall is matched detections divided by annotated episodes. F1 combines them as `2 × precision × recall / (precision + recall)`. The evaluator matches episodes one-to-one using overlap divided by union, separately for each defender and period. |
| Model evaluation | Test on matches kept out of model fitting. xG predicts a shot's goal probability. xT is evaluated against the outcome of the remaining possession sequence from an action's start cell. Brier score averages squared probability errors. Log loss penalizes confident mistakes. ROC AUC measures how often positives rank above negatives. |
| Sensitivity and failure cases | Remove players, move a coordinate, inject a cut, or mark a replay. Compare coverage, metric availability and measured values with the unchanged input. A successful run can still have incomplete or unreliable inputs. |
| Contracts and reproducibility | Fix the identifiers, clock, units, and schema version at the adapter boundary. Save models and split metadata together so evaluation can be rerun with the original holdout. |

[Scikit-learn prediction metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)

## Files

| File | Purpose |
| --- | --- |
| `schema.py` | `AnalysisInput` defines the backend request. `validate_input` checks identity, clocks and coordinate frames. `read_input`, `read_table` and `write_table` handle the versioned manifest and table formats. |
| `member4.py` | `read_member4_clip` maps the upstream JSONL and pass JSON into canonical records and audits role labels, calibration and possession. It checks the supplied network link counts against the pass candidates. |
| `engine.py` | `analyze_match` applies validity and feed checks, runs the existing tactical modules, then returns intermediate tables, match-phase metrics, a report and diagnostics. |
| `run.py` | `main` accepts one of the supported input types. `export_result` writes the tables and an output index, plus the report when observations support one. |
| `evaluation.py` | `evaluate_saved_models` reloads the saved xG and xT models and their original held-out matches. The CLI optionally also evaluates independently labelled pressure episodes. |
| `tests/test_tactical_integration.py` | Verifies the video adapter, calibrated data path, evidence, sensitivity to missing or inaccurate data, and JSON and Parquet round trips. |
| `EVALUATION.md` | Summarizes the evidence, results and remaining video validation. |

## Data contract for the team

- **Member 1** supplies source frame IDs, period-relative seconds, player tracks, roles, team labels and explicit ball ownership. Use the same IDs in events. Unknown ownership stays null.
- **Member 3** supplies calibrated player and ball coordinates in metres. With Member 4's video runner, pass `--homography-json` keyed by the original video frame ID. The same moving camera can need a different transform each frame. Supply cut/replay flags and whether full-pitch visibility is confirmed. Pitch control currently requires confirmed full-pitch visibility and at least seven positioned players per side. It is geometric control by proximity.
- **Member 4** supplies time-aligned passes, shots and any defensive event types. Use a complete event feed to enable PPDA. Shots, passes and carries with oriented pitch geometry enable model estimates. The clip adapter keeps pass candidates as provisional and accepts the directed passing network. The optional Task 9 team-context format also accepts formation evidence.
- **Member 6** can consume `analyze_match` directly or use `analysis_summary.json` as the output index. It records the run scope, capabilities, available metrics and saved table paths. The tactical report JSON comes with evidence for each generated observation.

This example uses a version 1 manifest.

```json
{
  "schema_version": 1,
  "source": "footballiq",
  "match_id": "sample",
  "scope": "clip",
  "pitch_m": [105, 68],
  "period_bounds": {"1": [0, 30]},
  "directions": [
    {"period": 1, "team_id": "0", "direction": 1},
    {"period": 1, "team_id": "1", "direction": -1}
  ],
  "tracking": "tracking.json",
  "events": "events.parquet",
  "capabilities": ["shots", "passes_and_carries"],
  "team_names": {"0": "Team A", "1": "Team B"}
}
```

JSON tables contain `columns` and `records`. Parquet is optional and uses PyArrow. Both retain columns for empty tables. Tracking and event tables share `source`, `match_id`, `period`, `clock`, `timestamp_s`, `team_id`, and `coordinate_frame`. Use `clock = "period_elapsed"`. Tracking requires `frame_id`, `entity_type`, `player_id`, `x_m`, `y_m`, `possession_team_id`, and `possession_player_id`. Event tables require `event_id`, `player_id`, `event_type`, `subtype`, `outcome`, `possession_team_id`, `x_m` and `y_m`. Supply `end_x_m`, `end_y_m`, and `end_timestamp_s` for pass geometry and pressure-trigger analysis when available. Use null coordinates for pixel-only events.

## Reproduce the checks

Run from the repo root in the analytics Python environment. Use trusted local model files. Install the same model dependency versions recorded in the training metadata when loading the xG joblib pipeline.

```powershell
python -m unittest discover -s tests

python football_analytics/integration/run.py
python football_analytics/integration/evaluation.py
```

The default analysis uses the sample match `3788765.json` and the saved
reference models in `Model/xg` and `Model/xt`. Evaluation uses the held-out
matches from `.venv/task6-data`. Both write under `artifacts/integration`.
Pass a source option to analyze your own input and choose any models with
`--xg-model` and `--xt-model`. Set `--output-dir` for analysis or `--output`
for evaluation to change the output location.

The team-video reproduction below uses the isolated Member 4 checkout and Python environment created during evaluation. It runs the upstream checkout in its own directory so it can find its detector weights, then switches back before importing Member 5.

```powershell
$repo = (Get-Location).Path
$run = Join-Path $env:TEMP "footballiq-video"
$rawVideo = Join-Path $repo ".venv/member4-review/Test Data/test_video_1.mp4"
$videoPython = Join-Path $repo ".venv/member4-video/Scripts/python.exe"
Push-Location (Join-Path $repo ".venv/task10-member4-current")
try {
    $env:YOLO_CONFIG_DIR = Join-Path $repo ".venv/member4-review/.ultralytics"
    $env:MPLBACKEND = "Agg"
    & $videoPython .\run_event_detection_pipeline.py --video $rawVideo --process-step 3 `
      --render-video --match-id team-test-video-1 --output-dir "$run/member4"
} finally {
    Pop-Location
}
python -m football_analytics.integration.run --member4-dir "$run/member4" `
  --period 1 --duration-s 21.0666666667 --output-dir "$run/analysis"
Invoke-Item "$run/member4/test_video_1_member4_events.mp4"
```

Supply `--duration-s` for the exact clip length and `--team-0-direction` when the attack direction for that period is known. The Member 4 runner starts the clock at the first frame of the supplied video. For a multi-period production run, align each segment to its actual period clock and combine the calibrated tables in one manifest. Use `--format parquet` to export Parquet tables.
