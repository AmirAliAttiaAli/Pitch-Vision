# Member 4: event detection and integration review

Reviewed on 8 December 2026 against the current Pitch-Vision checkout and FootballIQ_DEPI_Project_Documentation.pdf. Only Member 4 files were edited; existing uncommitted changes were preserved.

## Status

The package implements pass heuristics, passing graphs, temporal model architectures and training support, experimental offside geometry, event evaluation, Metrica loaders, and optional video overlays. It is **not yet validated on real broadcast footage**. Synthetic self-comparison evaluation is a software check, not evidence of real precision/recall.

The project PDF additionally assigns formation recognition, heatmaps and selected tactical metrics to Member 4. Formation and heatmap modules are absent. Member 5 owns predictive ML/player intelligence; Member 6 owns the backend/platform. Confirm any revised team allocation before claiming all Member 4 deliverables are complete.

## Compatibility

| Component | Review result | Remaining integration requirement |
| --- | --- | --- |
| `src/detector.py` | Adapter fields match BBox, DetectedObject and FrameState, including referees and goalkeepers. | Execute with the actual detector and tracking weights. |
| `src/team_clusterer.py` | Runner uses crop_torso, fit_gmm, predict_team and is_fitted. Predictions are cached per track per frame to avoid double-counting referee votes. | Validate team labels and goalkeeper kits on the clip. |
| `src/possession_tracker.py` | PossessionInfo fields match. Runner passes the cached classifier through the existing interface. | Tune proximity and confirmation delays against manually reviewed possession. |
| Member 3 | Adapter accepts a pixel-to-meter 3x3 H or pre-mapped player/ball coordinates. No calibration implementation is present in this checkout. | Confirm axes, dimensions, units, confidence and per-frame availability with Member 3. |
| Members 5 and 6 | JSON outputs expose match/team/track IDs, times, participants, coordinate modes and uncertainty. Their implementations are absent here. | Verify downstream consumers and distinguish track IDs from real player identities. |

## Corrections made

- Preserve detected goalkeeper/player roles when team classification is unavailable; reject nonfinite homography projections.
- Cache team predictions within each frame so possession and adapter calls do not advance the clusterer's referee voting twice.
- Measure minimum flight frames using source video frame IDs rather than the sampled-record count.
- Reject nonchronological or multiple-match pass inputs and ignore unknown-team possession.
- Evaluate unresolved visible flights at clip end, and reject implausibly fast metric incomplete-pass candidates.
- Keep temporal features, trajectory checks and passing-network positions/distances in consistent units when calibration is intermittent; reset velocity after missing ball observations.
- Reject missing explicitly requested temporal checkpoints instead of silently using a heuristic. Summaries identify trained-model versus kinematic-heuristic scoring.
- Match evaluation events one-to-one with maximum cardinality, respecting known match IDs and offside target/team identity. Support offside-only reports and reject missing annotation files.
- Exclude out-of-partition labels from temporal training and check that train/validation sets have both classes. Keep negative-window padding outside annotated pass intervals.
- Check offside release geometry regardless of eventual pass direction, preserve zero calibration confidence, and return uncertain pixel-only decisions.
- Remove the unprojected vertical defender line from broadcast overlays; a proper pitch-depth line requires inverse calibration.
- Validate writer/input paths and close video readers/writers when processing raises an exception.
- Reject missing endpoint positions instead of fabricating passes from `(0, 0)`, and allow a new post-cut possession segment to start on a `scene_cut` frame while still breaking pre-cut continuity.
- Clamp metric Law 11 offside lines to the halfway line so own-half attackers never receive contradictory positive margins, preserve metric coordinate mode when fewer than two defenders are visible, align metric `margin_px` sign with attacking direction, and skip uncalibrated entities in metric offside diagrams.
- Sanitize non-finite pre-mapped pitch coordinates in the adapter, avoid overwriting player roles on unknown-team (`-1`) possession snapshots, guard nullable JSON fields in temporal dataset construction, load PyTorch checkpoints with `weights_only=True`, normalize offside evaluation decision casing, and include outcome breakdowns in Markdown reports.
- Harden FPS metadata parsing, dynamic offside badge sizing, pixel-fallback pass arrow endpoints, and zero-frame mismatch checks in the video overlay renderer and CLI runner.
- Fix real-checkpoint role mapping (`adapters.py` now trusts YOLO `class_name` before numeric `class_id` and forces `team_id = -1` for referees, matching `Model/football_detector_best.pt`'s `{0: ball, 1: goalkeeper, 2: player, 3: referee}` ordering).
- Add hard broadcast scene-cut detection (`scene_cut=True` + possession reset), temporal-continuity untracked ball recovery when ByteTrack drops fast-moving balls, and a pixel-mode speed cap (`max_pass_speed_px_per_sec`) to reject false-positive ball teleports.

The offside geometry follows the positional conditions in [IFAB Law 11](https://www.theifab.com/laws/latest/offside/). It does not implement every offence/restart exception and uses footpoints rather than all eligible body parts. Its labels describe experimental position estimates, not official refereeing decisions.

## Verification performed

- All 16 Member 4 Python files compile cleanly (`py_compile`).
- Full test suite in Python 3.13 `.venv` (NumPy, Matplotlib, OpenCV, PyTorch, Ultralytics, scikit-learn, lap 0.5.12, imageio): **38 tests discovered — 38 passed, 0 failed, 0 skipped** (including OpenCV video overlay rendering and PyTorch TCN/BiLSTM train-save-load smoke checks).
- End-to-end real football video run on `Test Data/team_detection_output_1.mp4` (`--process-step 1 --render-video`, 632 frames): GMM team clustering fitted, 2 hard scene cuts detected (frames 415 and 496), 298 ball detections recovered, 5,327 player / 346 referee / 34 goalkeeper detections classified with correct roles, 2 pixel-mode pass candidates detected, passing network PNG and H.264 overlay MP4 rendered cleanly.
- Note: `Test Data/team_detection_output_1.mp4` is an already-annotated multi-clip compilation with baked-in boxes and ad-board glare; precision/recall validation on clean raw broadcast footage with human ground-truth labels and real Member 3 homography calibration remains a team-level next step.
- Changed paths are restricted to Member 4 files; teammate source files remain unchanged.

## Run checks

Use the same working Python environment as the detection team. Analytics and tests require NumPy, Matplotlib and OpenCV. Video extraction additionally requires PyTorch, Ultralytics and scikit-learn (including their dependencies). Optional H.264 output uses imageio and imageio-ffmpeg; OpenCV mp4v is the fallback. NetworkX is needed only for to_networkx(). Trained temporal models require PyTorch.

```powershell
python -m unittest discover -s tests -v
python run_event_detection_pipeline.py --video "Test Data\team_detection_output_1.mp4" --max-frames 300 --process-step 3 --render-video --output-dir outputs\member4_events
python run_event_detection_pipeline.py --from-jsonl outputs\member4_events\tracking_records.jsonl --output-dir outputs\member4_events
```

Prefer the raw broadcast clip when available; the supplied file is named as an already annotated detection output. Start with 300 source frames, then remove --max-frames for the full clip.

Current review environment: the default Python lacks NumPy/OpenCV/PyTorch. Dependency installation could not reach PyPI because DNS resolution failed. The existing Conda ml environment has NumPy, but Windows Application Control blocks its native extension; OpenCV/PyTorch/Ultralytics are absent there. Therefore the full synthetic, video, plotting and training runs are **unverified**, not passing. The unittest suite explicitly skips NumPy-dependent cases when NumPy is absent. A skipped test is not validation; require zero skips for the full suite in a working environment.

## Calibration and direction contract

Each JSON object key is an exact **source video frame ID**, not the index of a sampled tracking record:

```json
{"120": {"H": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "calibration_confidence": 0.9}}
```

The identity H above illustrates the format only; it is not a valid real camera calibration. H must map pixel footpoints/ball centers into meters with x along pitch length and y along width, using the configured 105 by 68 meter dimensions. The CLI does not carry H forward to other frames because a broadcast camera can move. Supply an H for every processed frame that should have metric output. Python callers may instead pass pitch_coords_by_track and ball_pitch_coords to the adapter.

```powershell
python run_event_detection_pipeline.py --video "Test Data\team_detection_output_1.mp4" --homography-json homographies.json --team-0-direction -1 --output-dir outputs\member4_calibrated
```

Team labels come from clustering; Team A is not automatically the home team. --team-0-direction defaults to +1 and team 1 uses the opposite direction. Process separate halves/direction segments with the appropriate setting. The current CLI does not detect halftime or change attack direction automatically.

## Evaluation and training

```powershell
python run_event_detection_pipeline.py --from-jsonl outputs\member4_events\tracking_records.jsonl --ground-truth-passes annotations\passes_gt.json --ground-truth-offside annotations\offside_gt.json --output-dir outputs\member4_evaluated
python -m football_analytics.passing.train_temporal_model --tracking-jsonl outputs\member4_events\tracking_records.jsonl --ground-truth-passes annotations\passes_gt.json --arch tcn --epochs 25 --output-dir outputs\temporal_model
```

Pass annotations use start_time/end_time (seconds), team_id, actor_track_id and receiver_track_id, with start_frame/end_frame optional. Include match_id when evaluating multiple sources. Length, outcome and progressive breakdowns need those categories in the ground truth; unlabeled categories cannot demonstrate classifier accuracy. Offside annotations use timestamp, decision and preferably match_id, team_id and target_track_id. Pass matching defaults to a 1-second tolerance; offside matching uses 0.75 seconds. Offside binary precision/recall treats offside as the positive class; ambiguous predictions on true offsides count as missed offsides.

Training partitions one match chronologically **before** extracting padded features; labels spanning a split are omitted. This is development validation, not a held-out-match benchmark. Negative windows assume annotations cover all relevant passes. Use separate unseen matches to measure final event accuracy, and retain raw ground truth independently of detector predictions. A trained classifier currently adjusts candidate confidence; it does not recover events rejected by the rule engine or threshold away candidates by itself.

## Outputs

| File | Consumer/use |
| --- | --- |
| tracking_records.jsonl | Reusable source-frame records, ball/player positions, possession and calibration metadata |
| pass_events.json | Events, participants, outcomes, distances, coordinate mode and uncertainty |
| passing_networks.json | Per-team nodes, weighted edges, centralities and summary metrics |
| offside_events.json | Experimental release-position checks and uncertainty flags |
| event_summary.json | Counts, scoring mode, attack directions and optional evaluation summary |
| evaluation_report.json / .md | Created only when ground truth is supplied |
| passing_network_team_*.png / offside diagrams | Analysis visualizations |
| *_member4_events.mp4 | Optional annotated video |

JSON network/node keys are strings; tracking IDs and team IDs inside values are integers. Mixed-calibration networks use pixels throughout and require tracking records to recover pixel endpoints for metric events. Metrica loader pixel coordinates are synthetic display coordinates, not broadcast-camera pixels; do not overlay those records onto unrelated footage.

## Outstanding validation and limitations

1. Run the complete test suite with zero skips and both TCN/BiLSTM train-save-load smoke checks in a functioning environment.
2. Inspect a real short clip with the team; measure pass precision/recall against independent human labels. Check possession latency, ball loss, ID switches and camera movement.
3. Connect real Member 3 calibration and validate downstream JSON parsing with Members 5/6.
4. Camera cuts/replays are not automatically detected in the video runner. Supply scene_cut flags in offline records or integrate the team's scene-handling output before analyzing multi-shot footage. Sampled tracking and possession confirmation delays can affect short passes and release timing.
5. Incomplete events are heuristic candidates: shots, clearances, long ball losses and dribbles can be confused with attempted passes. Do not report them as validated pass attempts.
6. Broadcast offside estimates cannot establish that all relevant opponents are visible; missing defenders, airborne balls and footpoint-only localization remain material limitations even with an H.
7. Formation, heatmap and pressing/team-shape modules are not supplied by this package.

No commits, branch changes, pushes or PRs were performed as part of this review.
