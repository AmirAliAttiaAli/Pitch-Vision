# Task 6 · Expected goals

Expected goals (xG) is the estimated probability of a shot becoming a goal.
A shot worth 0.20 xG has a predicted scoring probability of 20%. Summing
these probabilities gives team or player xG. Three chances worth 0.10, 0.20
and 0.35 sum to 0.65 xG. The estimate applies to non-penalty attempts from
regular play and extra time. [Research on shot-level xG features](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2024.1348983/full)

## Math and training

- **Distance and angle.** In actor-oriented pitch coordinates the shot
  travels toward x = pitch length. Let `d` be the distance along x to the
  goal line, `y` the signed lateral offset from the goal centre, and `w`
  the 7.32 m goal width. The centre distance is
  `sqrt(d² + y²)`. The angle between the vectors to the two posts is
  `atan2(w*d, d² + y² - (w/2)²)`. At an 11 m central shot location this
  is about 37°. The model keeps geometry in metres and radians.
- **Labels and context.** The target is 1 for Goal and 0 for a recognized
  non-goal shot outcome. Penalties and shootouts are excluded. Body part and
  shot type are one-hot encoded, which gives each known category its own
  indicator. Missing categories become `unknown`. An unseen category
  produces all zeros in that feature's indicator columns. Shots with
  missing geometry or unknown outcomes are excluded from training.
  Inference keeps eligible unlocated shots with null probabilities and can
  score shots with an unknown outcome.
- **Logistic regression** computes a weighted sum of the features and
  transforms it into a probability using `1 / (1 + exp(-score))`.
  **XGBoost** adds a sequence of shallow trees that make incremental
  corrections to the scoring estimate. Both models receive the same features.
- **Leakage and imbalance.** Every shot from one match stays in the same
  split. Features and categorical encoding are fitted with the training
  set. The run preserves the natural goal rate without reweighting or
  resampling. The model uses shot location, body part, and shot type as
  inputs. The outcome is the target. Shooter IDs identify aggregate rows.
  Shot end location and provider xG values are excluded from features.
- **Selection and calibration.** Validation log loss selects the model before
  the held-out test is scored. Log loss penalizes confident wrong predictions.
  Brier score measures the mean squared error between probabilities and
  binary outcomes. Lower is better for both. ROC-AUC measures how well
  the model ranks goals above non-goals. A reliability plot compares the
  mean prediction and the observed goal rate within probability bins.
  This run evaluates calibration without fitting a separate calibration model.
  [Probability calibration in scikit-learn](https://scikit-learn.org/stable/auto_examples/calibration/plot_calibration_curve.html)

## Code and reproducibility

| File | Purpose |
| --- | --- |
| `model.py` | `shot_geometry` calculates distance and angle. `prepare_shots` extracts the eligible shots and features. `split_by_match` creates match-disjoint partitions. `train_xg` fits both pipelines and selects on validation loss. `predict_xg` scores new events. `aggregate_xg` totals team and player probabilities. |
| `plots.py` | `plot_shot_map` sizes shot markers by predicted xG. `plot_calibration` compares goal frequencies with both models' held-out predictions. |
| `train.py` | Runs the comparison from StatsBomb JSON files and saves the selected model, metrics, held-out predictions, aggregates, and figures. |
| `tests/test_expected_goals.py` | Verifies geometry, filtering, match-disjoint splits, probability bounds, aggregate counts, and model serialization. |

Use pandas, NumPy, scikit-learn, XGBoost, joblib and Matplotlib. With the
[StatsBomb Euro 2020 event files](https://github.com/hudl/open-data/blob/master/data/matches/55/43.json)
in `.venv/task6-data`, run from the repository root.

```powershell
python football_analytics/expected_goals/train.py
python -m unittest discover -s tests
```

Training writes the model and training metadata to `artifacts/xg/model` and
the held-out results and plots to `artifacts/xg/reports`. Pass an events
directory to use another dataset. Set `--model-dir` and `--report-dir` to
override the output locations. An optional `matches.json` in the events
directory provides team names for the shot map.

The run defaults to seed 42 and records match IDs and library versions in
`training_report.json`. The example below loads the saved reference model
from `Model/xg` to score another standardized StatsBomb event table.

```python
import joblib
from football_analytics.expected_goals.model import aggregate_xg, predict_xg
from football_analytics.tactical_data.loaders import load_statsbomb_events

model = joblib.load("Model/xg/xg.joblib")
events = load_statsbomb_events("path/to/match.json", pitch=model.pitch)
scored = predict_xg(events, model)
print(aggregate_xg(scored))
print(aggregate_xg(scored, by_player=True))
```

## Video integration

Task 1 supplies standardized historical events. The eventual video adapter
needs a shot event with its source, match, period, event ID and metric start
position oriented toward the shooting team's attacking goal. Member 3 supplies
calibration. The event pipeline needs to identify shots and their release
locations. If body part and shot type remain unavailable from video, the
pipeline can accept them as missing categories. Measure performance at that
missingness level before using the probabilities in a video report. The
historical evaluation covers one international tournament.

## Euro 2020 results

The run used 1,234 non-penalty shots from all 51 matches. The train,
validation and held-out test sets had 30, 10 and 11 matches, respectively.
The held-out set contained 277 shots and 29 goals. Logistic regression was
selected by validation log loss (0.2977 versus 0.3046). On the held-out
matches it gave log loss 0.3267, Brier score 0.0916, and ROC-AUC 0.6642.
XGBoost gave 0.3430, 0.0957, and 0.6514, respectively. The shot map shows
held-out match 3788765, Switzerland versus Turkey. Reloading the saved
model reproduced the exported shot probabilities for that match.
