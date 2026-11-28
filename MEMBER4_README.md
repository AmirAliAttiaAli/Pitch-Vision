# Member 4 — Event Detection: Passes, Passing Networks & Offside Geometry

This package implements all **Member 4** deliverables for **FootballIQ / Pitch-Vision** and plugs directly into Member 1's existing `src/` pipeline (`detector.py`, `team_clusterer.py`, `possession_tracker.py`, `config.py`) while remaining ready for Member 3's 2D pitch calibration (`pitch_x`, `pitch_y`, `calibration_confidence`).

## Directory Layout (Drop Directly into `Pitch-Vision/`)

```text
Pitch-Vision/
├── football_analytics/
│   ├── __init__.py
│   ├── schemas.py                      # Shared FrameTrackingRecord, PassEvent, OffsideEvent contracts
│   ├── adapters.py                     # Bridges Member 1 FrameState/PossessionInfo & Member 3 homography
│   ├── passing/
│   │   ├── pass_detector.py            # Pass-spotting engine (short/medium/long/progressive, outcomes)
│   │   ├── temporal_model.py           # Temporal feature extractor + PyTorch TCN & BiLSTM classifiers
│   │   └── passing_network.py          # Team passing graphs, Brandes betweenness, PageRank & 2D pitch plots
│   ├── offside/
│   │   └── offside_estimator.py        # Experimental IFAB Law 11 offside geometry + uncertainty bounds
│   └── evaluation/
│       └── event_evaluator.py          # Event-level Precision / Recall / F1 (pass + offside evaluation)
├── tests/
│   └── test_member4_pipeline.py        # End-to-end unit & integration test suite
└── run_event_detection_pipeline.py     # CLI runner (video mode or offline JSONL mode)
```

## Quick Start

1. **Unzip** into your local `Pitch-Vision` repository root (`F:\seif\Engineering\projects\depi_graduate-project\Pitch-Vision`).
2. **Run the verification test suite:**
   ```bash
   python -m unittest discover -s tests -v
   ```
3. **Run on a broadcast match video (using Member 1's `src/` pipeline):**
   ```bash
   python run_event_detection_pipeline.py --video "Test Data/test_video.mp4" --output-dir outputs/member4_events
   ```
   *(If `src/detector.py` exposes a different method name than `detector.process_frame(frame)`, update the two lines in `extract_tracking_from_video()` inside `run_event_detection_pipeline.py` to match `run_team_possession_pipeline.py`.)*
4. **Re-run Member 4 instantly on saved tracking data (no YOLO rerun needed):**
   ```bash
   python run_event_detection_pipeline.py --from-jsonl outputs/member4_events/tracking_records.jsonl --output-dir outputs/member4_events
   ```
5. **Plug in Member 3's pitch calibration (when ready):**
   Pass `--homography-json path/to/homographies.json` (format: `{"0": {"H": [[...]], "calibration_confidence": 0.91}}`) or populate `pitch_x`, `pitch_y`, and `calibration_confidence` directly in `tracking_records.jsonl`.
6. **Evaluate against annotated ground-truth events:**
   ```bash
   python run_event_detection_pipeline.py --from-jsonl outputs/member4_events/tracking_records.jsonl --ground-truth-passes annotations/passes_gt.json --ground-truth-offside annotations/offside_gt.json
   ```

## Commit & Push to Your Feature Branch

```bash
git checkout -b feature/event-detection
git add football_analytics/ tests/ run_event_detection_pipeline.py MEMBER4_README.md
git commit -m "Add Member 4 pass spotting, passing networks, offside geometry, and evaluation"
git push -u origin feature/event-detection
```

> **Experimental Offside Disclaimer:** Offside outputs are experimental broadcast-video geometry estimates with explicit uncertainty bounds (`onside`, `offside`, `ambiguous_uncertain`) and are **not** official VAR decisions.
