# FootballIQ tactical intelligence evaluation

## Result

The video-to-report handoff ran on the team's raw 21.07-second clip. The event and calibrated-tracking paths were also tested with independent inputs. A combined, calibrated broadcast run remains open because the team's clip has no matching Member 3 calibration export, complete event feed or independent event annotations.

| Check | Evidence | Result |
| --- | --- | --- |
| Defensive geometry | Hand-checked square and labelled defenders | A 4 m × 4 m square produced 4 m width, 4 m depth, 16 m² area and a stretch index of √8 m. |
| Full tracking integration | Eight calibrated frames with known positions | Home width was 60 m. Moving one edge player inwards by 4 m yielded 56 m. An out-of-bounds coordinate removed that player from the sample and withheld the shape result when the outfield count fell below seven. |
| Limited view and temporal breaks | Explicit full-visibility, scene-cut and replay flags | Pitch control was available for the full view and withheld for the limited view. A cut or replay inside the known close-down stopped it from being reported as a continuous episode. |
| PPDA | Two manually specified qualifying opposition passes and one defensive action | The expected ratio of 2.0 survived the event adapter, aggregation, JSON and Parquet exports, and report evidence. |
| Pressure detection | One independently specified fixture interval, 0.1–0.5 s | 1 true positive, 0 false positives and 0 false negatives. Precision, recall and F1 were each 1.00 for this fixture. The clip has no independent labels for estimating video accuracy. |
| Evidence validation | Switzerland–Turkey, StatsBomb match 3788765 | The integration path reproduced the earlier PPDA, field tilt, xG and net xT totals. Report observations retain the exact ratios, counts and inputs that support their wording. |
| Automated tests | Python unit and integration suite with PyArrow and XGBoost available | All 63 tests passed with zero skips. |

## Broadcast and calibrated tracking

The raw team clip contains 632 frames at 30 fps. Sampling every third frame produced 211 records. The run on Member 4 commit `05c8214` exported two pass candidates, one tagged completed and one tagged interception. It provided an estimated possession team in 27 records and pitch coordinates in zero records. The annotated output decoded through its last frame. The rendered Team B completed-pass counter changed from zero to one, while Team A stayed at zero. This verifies the overlay's use of the exported candidates.

The detector checkpoint's class names are `0: ball`, `1: goalkeeper`, `2: player`, and `3: referee`. The upstream event adapter still applies numeric fallbacks `2: referee` and `3: goalkeeper` even when the model has already supplied a class name. The run exported 2,841 of 2,882 person detection rows as referees. This count is across sampled frames, including repeated detections of the same person. The clip also contains broadcast edits. A full run needs a continuous source or explicit cut and replay annotations.

On a separate 30.04-second excerpt from Metrica Sample Game 1, the calibrated pipeline used 29.96 seconds of tracking, about 99.7% coverage. Mean team widths were 32.88 m and 39.71 m. Geometric pitch control averaged 40.57% and 59.42%. The excerpt used the provider's pitch dimensions and first-period side orientation from the opening team positions. It supplied no independently labelled ball ownership. This run tested the spatial data path on synchronized match observations. [Metrica Sports Sample Data](https://github.com/metrica-sports/sample-data)

## Saved-model re-evaluation

The original model files were reloaded and evaluated on the 11 matches recorded in each holdout. No refitting was performed. Each model's recorded training and held-out match IDs were checked for overlap. The xG holdout was also disjoint from its model selection partition.

| Model and target | Held-out support | Brier score | Log loss | ROC AUC |
| --- | --- | ---: | ---: | ---: |
| Logistic xG, non-penalty shot outcome | 277 shots, 29 goals | 0.09161 | 0.32670 | 0.66421 |
| xG constant training-rate baseline | Same shots | 0.09385 | 0.33592 | — |
| Grid xT, non-penalty goal before a terminal action in the same possession | 20,499 labelled action starts, 357 positives | 0.01700 | 0.08587 | 0.68819 |
| xT constant training-rate baseline | Same labelled starts | 0.01718 | 0.09075 | — |

The xT model also produced 18,276 scored passes and carries in the holdout. Several action starts in one possession can share an outcome. The baseline scores are descriptive benchmarks, and these tests cover StatsBomb event inputs from the same tournament. Performance on events inferred from broadcast footage is unmeasured.

## Acceptance criteria for a calibrated video run

1. Export player and ball pitch coordinates for the exact source frames from Member 3, with calibration and valid-view metadata.
2. Confirm player/referee roles, team identities, attacking directions, period boundaries, replay/cut flags, and possession continuity on the clip.
3. Provide time-aligned shot and movement events for xG and xT. To validate PPDA, independently count the qualifying passes and defensive actions inside the pressing zone. Annotate pressure episodes separately from the detector output.
4. Run the pipeline with the calibrated inputs. Compare the JSON evidence with the annotations, looking at denominators and unavailable metrics as well as the headline values.
