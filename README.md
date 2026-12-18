<div align="center">

# ⚽ Pitch Vision — AI-Powered Football Tactical Intelligence Platform

**End-to-end broadcast computer vision, 2D pitch calibration, passing networks, visual offside geometry, automated tactical reporting, and explainable player performance & injury-risk forecasting — unified in one coach-friendly Streamlit web app.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![YOLOv11](https://img.shields.io/badge/YOLOv11-Custom%20Detector-22C55E)](https://docs.ultralytics.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Forecasting%20%26%20Risk-1E90FF)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-A78BFA)](https://shap.readthedocs.io/)
[![Tests](https://img.shields.io/badge/Automated%20Tests-123%20Passing-16A34A)](#testing--verification)

*DEPI Graduation Project · Computer Vision · Spatial Intelligence · Tactical Analytics · Predictive ML*

</div>

---

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Project Team](#project-team)
3. [System Architecture](#system-architecture)
4. [Live Match Case Study & Key Insights (El Clásico — 94s Broadcast)](#live-match-case-study--key-insights-el-clásico--94s-broadcast)
5. [Core Modules, Benchmarks & Visual Charts](#core-modules-benchmarks--visual-charts)
   - [1. Object Detection & Scene Cuts (YOLOv11)](#1-object-detection--scene-cuts-yolov11)
   - [2. Multi-Object Tracking, Team Clustering & Live Possession](#2-multi-object-tracking-team-clustering--live-possession)
   - [3. 32-Keypoint 2D Pitch Calibration & Formations](#3-32-keypoint-2d-pitch-calibration--formations)
   - [4. Pass Spotting, Passing Networks & Visual Offside (Law 11)](#4-pass-spotting-passing-networks--visual-offside-law-11)
   - [5. Tactical Analytics, xG / xT Models & Automated Reports](#5-tactical-analytics-xg--xt-models--automated-reports)
   - [6. Predictive ML: Performance Forecasting, 30-Day Injury Risk & SHAP](#6-predictive-ml-performance-forecasting-30-day-injury-risk--shap)
6. [Repository Structure](#repository-structure)
7. [Quickstart & Deployment](#quickstart--deployment)
8. [Testing & Verification](#testing--verification)
9. [Responsible AI & Product Guardrails](#responsible-ai--product-guardrails)

---

## 🎯 Project Overview

Professional football tracking systems require expensive multi-camera optical stadium installations and hours of manual analyst tagging. **Pitch Vision** bridges that gap by turning **any standard broadcast TV clip or YouTube link** into a complete tactical and predictive dashboard in a single pass:

- **3 Flexible Video Sources:** Upload any `.mp4/.mov/.avi` clip, paste a **YouTube URL** (extracting a specific `Start → End` scene in ~15 seconds via HTTP range-seeking `ffmpeg`, or the full video), or click **Sample Match (Real Madrid vs FC Barcelona)**.
- **4 Coach-Friendly Dashboard Tabs (`app.py`):**
  1. `🎬 Match Overview` — Clean detection-only H.264 broadcast video paired beside an external **Interactive Animated 2D Tactical Pitch**, possession breakdown, 2D occupancy heatmap, and windowed team shapes.
  2. `🎯 Passing & Offside` — Detected & completed pass counts, 2D **Passing Connections Maps** (Top Hub & Density), itemized Pass Log, and Law 11 **Offside Snapshots** with camera uncertainty bands.
  3. `📋 Tactical Report` — Automated plain-language tactical summary covering defensive shape, pressing episodes, territory, and honest `(Limited evidence)` guardrails.
  4. `⭐ Player Outlook & Fitness` — Match Squad Linker powered by trained XGBoost models & **SHAP** explainability to rank top expected goal contributors (`G+A`, minutes) and flag 30-day physical injury risk across both squads.

<div align="center">
  <img src="docs/images/broadcast_detection_preview.png" alt="Pitch Vision Broadcast Detection Preview" width="90%" />
  <br />
  <sub><em>Clean detection-only broadcast frame (Real Madrid vs FC Barcelona, 720p) — player, goalkeeper, referee, and ball bounding boxes with automatic CIELAB GMM team separation.</em></sub>
</div>

---

## 👥 Project Team

| # | Team Member | GitHub |
| :---: | :--- | :--- |
| 1 | **Amir Ali** | [@AmirAliAttiaAli](https://github.com/AmirAliAttiaAli) |
| 2 | **Mohamed Ahmed** | [@MohamedAhmed580](https://github.com/MohamedAhmed580) |
| 3 | **Seif Haytham** | [@SEIF-HAYTHAM](https://github.com/SEIF-HAYTHAM) |
| 4 | **Mohamed Ehab** | [@MohamedEhab28](https://github.com/MohamedEhab28) |
| 5 | **Youssef Samir** | [@Nameless-Dev0](https://github.com/Nameless-Dev0) |
| 6 | **Amr Ahmed** | [@AmrAhmedHassan1912](https://github.com/AmrAhmedHassan1912) |

---

## 🏗️ System Architecture

All six modules are unified inside [`pipeline_runner.py`](pipeline_runner.py) using **single-pass video inference** and shared JSONL / Parquet data contracts so saved matches reload instantly with **zero video re-runs**:

```mermaid
flowchart LR
    A["Broadcast Video /<br/>YouTube Scene"] --> B["1. YOLOv11 Detection<br/>& Scene-Cut Split"]
    B --> C["2. BoT-SORT Tracking,<br/>GMM Kits & Possession"]
    C --> D["3. 32-KP Homography<br/>(105m x 68m 2D Pitch)"]
    D --> E["4. Pass Spotting,<br/>Networks & Offside ±Band"]
    D --> F["5. Defensive Shape,<br/>Pressing, xG/xT & Report"]
    G["Transfermarkt +<br/>Injuries (2020-2025)"] --> H["6. XGBoost Forecasts,<br/>30d Risk & SHAP"]
    E --> I["Saved Job Artifacts<br/>(H.264, JSONL, PNG, MD)"]
    F --> I
    H --> J["1.8 MB Compact<br/>Player Snapshots"]
    I --> K["Pitch Vision<br/>4-Tab Streamlit App"]
    J --> K
```

---

## 🔥 Live Match Case Study & Key Insights (El Clásico — 94s Broadcast)

Running **Pitch Vision** end-to-end on a 94-second YouTube broadcast clip of **Real Madrid vs FC Barcelona (2025/26, `00:26:05–00:27:39`)** produced cohesive, cross-verified tactical insights across all modules:

| Metric | Team A | Team B | Tactical Insight |
| :--- | :---: | :---: | :--- |
| **Ball Possession** | `25.2%` (10.6s) | **`74.8%` (31.3s)** | Team B controlled three-quarters of active ball time |
| **2D Pitch Calibration** | `91%` of frames mapped | `91%` of frames mapped | Reliable metric projection across 30 tactical shape windows |
| **Completed Passes** | `1` pass (`#415 → #12`) | **`13` passes (Top Hub `#4`)** | Passing volume directly corroborates the 75/25 possession split |
| **Team Width / Stretch** | `45.98 m` / `16.54 m` | **`49.34 m` / `17.84 m`** | Team B stretched wider in possession; Team A stayed compact |
| **Defensive-Line Height** | `57.52 m` *(high line)* | `28.14 m` *(build-up depth)* | Team A pressed high while Team B circulated from deep |
| **Pressing Recovery** | **`5 / 5 (100%)`** | *N/A (in possession)* | Team A recovered possession on every detected pressure episode |
| **Offside Checks (Law 11)** | `11` moments checked | `0` potential offsides | Clear `ONSIDE` call at `t=10.20s` (`-6.19m ± 0.88m` uncertainty band) |

<table>
  <tr>
    <td align="center" width="33%">
      <img src="docs/images/el_clasico_heatmap.png" alt="2D Pitch Spatial Occupancy Heatmap" />
      <br /><sub><b>2D Occupancy Heatmap</b><br />91% calibrated frames showing heavy midfield & right half-space density</sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/images/el_clasico_passing_network.png" alt="Team B Passing Network" />
      <br /><sub><b>Team B Passing Connections</b><br />13 completed passes anchored around Top Hub <code>#4</code></sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/images/el_clasico_offside_check.png" alt="Law 11 Offside Snapshot" />
      <br /><sub><b>Law 11 Visual Offside Check</b><br /><code>t=10.20s</code> · ONSIDE (<code>-6.19m ± 0.88m</code> camera band)</sub>
    </td>
  </tr>
</table>

---

## 🧩 Core Modules, Benchmarks & Visual Charts

### 1. Object Detection & Scene Cuts (YOLOv11)

- **Model:** Custom fine-tuned **YOLOv11** detector (`Model/football_detector_best.pt` / local `Model/best.pt`) trained for **58 epochs** across 4 football classes: `ball`, `goalkeeper`, `player`, and `referee`.
- **Peak Validation Performance (`football_detector_v2/results.csv`):**

| Metric | Best Epoch (Ep. 48) | Final Epoch (Ep. 58) | Peak Across Run |
| :--- | :---: | :---: | :---: |
| **mAP@50** | **`89.52%`** | `88.29%` | `89.52%` |
| **mAP@50:95** | `63.91%` | `63.97%` | **`64.75%`** (Ep. 56) |
| **Precision** | `93.19%` | `94.95%` | **`98.61%`** (Ep. 50) |
| **Recall** | **`89.39%`** | `85.12%` | `89.39%` |

- **Key Broadcast Engineering Insights:**
  - Dedicated low-confidence threshold (`0.10`) recovers tiny, motion-blurred balls that standard `0.25` detectors drop.
  - **Boot-Zone False-Positive Filter** rejects low-confidence (`< 0.50`) ball candidates located inside the bottom 32% of player bounding boxes (solving the classic "white football boot detected as ball" failure mode).
  - **Nested Person-Box Deduplication** (`IoU ≥ 0.45` or containment `≥ 0.55`) eliminates ghost double-boxes on overlapping players.
  - **Hard Scene-Cut Detection** (Frame-MAD) resets tracking state cleanly on broadcast replays and camera cuts.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="football_detector_v2/graphs/results.png" alt="YOLOv11 Training & Validation Curves" />
      <br /><sub><b>YOLOv11 58-Epoch Training Curves</b> — Steady box/cls loss convergence reaching 89.5% mAP@50</sub>
    </td>
    <td align="center" width="50%">
      <img src="football_detector_v2/graphs/confusion_matrix_normalized.png" alt="YOLOv11 Normalized Confusion Matrix" />
      <br /><sub><b>Normalized Confusion Matrix</b> — Strong player/referee/GK separation; background misses highlight small-ball difficulty</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="football_detector_v2/graphs/BoxPR_curve.png" alt="YOLOv11 Precision-Recall Curve" width="62%" />
      <br /><sub><b>Precision–Recall Curve</b> across all 4 football object classes</sub>
    </td>
  </tr>
</table>

---

### 2. Multi-Object Tracking, Team Clustering & Live Possession

- **Tuned Multi-Object Tracker (`src/football_tracker.yaml`):** Evaluated ByteTrack, BoT-SORT, and OSNet Re-ID; configured **BoT-SORT** (`match_thresh: 0.95`, `track_buffer: 45`) for stable player identity persistence across short occlusions.
- **Ball Track Cleaning (`src/detector.py`):** Combines `StaticMarkFilter` (removes stationary pitch spots/ad-board false positives), camera motion compensation (`estimate_camera_motion`), and velocity-capped track selection (`clean_ball_tracks`).
- **Unsupervised Jersey Team Clustering (`src/team_clusterer.py`):** Samples the opening frames, crops player torsos, applies an HSV grass mask, and fits a **2-component CIELAB Gaussian Mixture Model (GMM)** — separating kits automatically without manual color configuration while excluding referees via majority-vote role filtering.
- **Possession Engine (`src/possession_tracker.py`):** Assigns ball control using proximity (`95 px`) plus hysteresis (`2` frames to confirm acquisition, `3` frames to release) so possession percentages stay smooth rather than flickering on 50/50 duels.

---

### 3. 32-Keypoint 2D Pitch Calibration & Formations

- **Keypoint Detection (`src/pitch_keypoint_detector.py`):** Uses a custom **32-landmark pitch keypoint detector** (`Model/football_pitch_detection.pt`, auto-downloaded via `scripts/download_pitch_model.sh` or on-demand in `pipeline_runner.py`).
- **Metric Homography (`src/pitch_calibration.py`):** Computes a `3×3` OpenCV **RANSAC homography matrix `H`** per frame with temporal smoothing, projecting player footpoints and ball coordinates onto a standard **`105m × 68m`** pitch with per-frame `calibration_confidence`.
- **Spatial Intelligence (`src/spatial_analytics.py`):** Generates the external **Interactive Animated 2D Tactical Pitch** (Plotly `Play / Pause` + timeline scrubber), 2D spatial occupancy heatmaps, and rolling-window formation shapes.

---

### 4. Pass Spotting, Passing Networks & Visual Offside (Law 11)

- **Event Spotting (`run_event_detection_pipeline.py` & `football_analytics/`):** Detects pass candidates from possession transitions and ball trajectories, classifying length (`Short`, `Medium`, `Long`), progression, and outcome (`Completed`, `Interception`, `Incomplete`), combining transparent physics rules with temporal sequence modeling (`TCN / BiLSTM`).
- **Passing Networks:** Builds directed pass graphs per team with average player coordinates, node degree/involvement, **Top Hub**, PageRank centrality, and network density.
- **Law 11 Offside Geometry (Non-VAR Visual Estimate):** Freezes the exact pass-release frame, computes the **second-last defender line** (clamped at the halfway line per IFAB Law 11), and draws a **shaded camera uncertainty band (`±m`)** around the line. Tight calls inside the uncertainty band are honestly labeled `Ambiguous Uncertain` rather than overconfident binary guesses.

---

### 5. Tactical Analytics, xG / xT Models & Automated Reports

- **Tactical Intelligence (`football_analytics/`):** Computes frame-level defensive shape (`stretch_index_m`, `width_m`, `depth_m`, `defensive_line_height_m`), pressing episodes & recovery share, attacking-third territory & `field_tilt_pct`, and generates a plain-language **Automated Tactical Report** with strict sample-size/coverage rules (`(Limited evidence)` tags and `Sections without supported statements` to prevent hallucinated commentary on short clips).
- **Trained Expected Goals (`xG`) & Expected Threat (`xT`) Benchmarks:**

| Model | Dataset / Split | ROC-AUC | Brier Score | Log-Loss | Key Insight |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **xG Logistic Regression** *(Selected)* | 1,234 shots (Val / Test) | **`0.750`** / `0.664` | **`0.0787`** / `0.0916` | **`0.298`** / `0.327` | Better probability calibration than XGBoost on compact shot datasets |
| **xG XGBoost** | 1,234 shots (Val / Test) | `0.721` / `0.651` | `0.0834` / `0.0957` | `0.305` / `0.343` | Slightly higher variance on held-out matches |
| **16×12 Markov xT Grid** | 77,403 train / 20,499 held-out actions | **`0.688`** | **`0.0170`** *(vs 0.0172 base)* | **`0.0859`** *(vs 0.0907 base)* | Captures sharp goal-threat jump inside the central penalty box (`0.16–0.27`) |

<div align="center">
  <img src="docs/images/xt_pitch_grid.png" alt="Trained 16x12 Markov Expected Threat Pitch Grid" width="82%" />
  <br />
  <sub><em><b>16×12 Markov Expected Threat (xT) Surface</b> converged over 142 iterations on 77,403 football actions — ball progression into the central 6-yard zone raises scoring probability up to <code>0.27</code> (27%), compared to <code>0.01</code> in midfield.</em></sub>
</div>

---

### 6. Predictive ML: Performance Forecasting, 30-Day Injury Risk & SHAP

Built across 4 reproducible, human-readable Jupyter notebooks in [`experiments/notebooks/predictive/`](experiments/notebooks/predictive/) and documented in [`predictive_models/DATASET_CARD.md`](predictive_models/DATASET_CARD.md):

- **Datasets & Strict Leakage Prevention:**
  - **Transfermarkt (`davidcariboo/player-scores`):** `1.89M` raw match appearances → **`905,560`** engineered player-match rows across **`18,286`** players.
  - **European Football Injuries 2020–2025 (`sananmuzaffarov`):** `15,603` records (`94.3%` player overlap); filtered non-physical illnesses (e.g., `986` COVID-19 rows) → **`294,555`** player-match rows with **`10,824`** physical injuries across **`3,454`** players.
  - **Zero Data Leakage:** Every rolling form, workload (`28-day minutes`, `ACWR`), and injury-history feature uses strict **`.shift(1)`** past-only windows with a chronological split: **Train `< 2023-07-01`** → **Validation `2023/24`** → **Held-out Test `2024/25`**.

#### Held-Out 2024/25 Test Set Results

| Task | Model | Primary Metric | Secondary Metric | Key Insight |
| :--- | :--- | :---: | :---: | :--- |
| **Next-Match Minutes** | Historical Average Baseline | MAE `22.25 min` | — | Simple career average misses recent rotation & fitness |
| **Next-Match Minutes** | **XGBoost Regressor** *(Selected)* | **MAE `18.89 min`** (**-15.1%**) | — | Recent 5/10-game rolling minutes & rest days sharply cut error |
| **Next-Match G+A** | Historical Average Baseline | MAE `0.2588` | — | Strong baseline for sparse match-level scoring events |
| **Next-Match G+A** | PyTorch LSTM (5-match seq) | MAE `0.2721` | — | Underperforms trees on irregular match gaps & club transfers |
| **Next-Match G+A** | **XGBoost Regressor** *(Selected)* | **MAE `0.2552`** | **<50ms inference** | Best accuracy + instant cloud inference in Streamlit |
| **30-Day Injury Risk** | **Calibrated Logistic Regression** | **PR-AUC `0.1529`** | **Brier `0.1065`** | Well-calibrated workload probabilities (~45% lift over base rate) |
| **30-Day Injury Risk** | **Calibrated XGBoost + SHAP** | **PR-AUC `0.1508`** | **ROC-AUC `0.5808`** | Matches LR while enabling exact per-player **SHAP** explanations |

#### Key Predictive & Football Insights

1. **Injury History & Recency Dominate 30-Day Risk (SHAP Finding):** Across all 3,454 players, `days_since_last_injury` (`+0.23` mean |SHAP|) and `prior_injuries_count` (`+0.14`) are far stronger predictors of 30-day reinjury than single-match minutes alone — confirmed in EDA where injury rate climbs steadily with prior injury count.
2. **Tabular XGBoost Outperforms PyTorch LSTM on Match Logs:** Football appearances contain irregular seasonal breaks, transfers, and missingness; engineered rolling features + gradient boosted trees (`0.2552` MAE) beat 5-match LSTM sequences (`0.2721` MAE) while running in `<50ms` on CPU.
3. **Real El Clásico Match-Squad Triage:** Linking the trained models to **Real Madrid vs FC Barcelona** surfaces **Kylian Mbappé (`1.03` Expected G+A, `87m`)** as the standout impact threat, balanced by Barcelona's front three (**Raphinha `0.56`**, **Lamine Yamal `0.54`**, **Lewandowski `0.48`**), while the 30-day fitness watchlist flags **Vinicius Junior (`17.2%` High Risk)** and highlights **Lamine Yamal's heavy `532 min / 28d` workload (`15.1%` Medium)** as an actionable rotation cue.

#### Visual Analytics Gallery (EDA, Model Benchmarks & SHAP)

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/images/el_clasico_squad_forecasts.png" alt="El Clasico Squad Forecasts & Injury Watchlist" />
      <br /><sub><b>Live Match Squad Linker (RMA vs BAR)</b> — Expected G+A leaders & 30-day injury watchlist</sub>
    </td>
    <td align="center" width="50%">
      <img src="experiments/docs/predictive_figures/04_shap_bar.png" alt="SHAP Top 12 Injury Risk Drivers" />
      <br /><sub><b>Global SHAP Importance</b> — Injury recency (+0.23) & prior injuries (+0.14) lead 30-day risk</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="experiments/docs/predictive_figures/01_top15_injury_types.png" alt="Top 15 Football Injury Types" />
      <br /><sub><b>EDA: Top 15 Injury Types</b> — Muscular, hamstring & knee injuries dominate after filtering non-physical illnesses</sub>
    </td>
    <td align="center" width="50%">
      <img src="experiments/docs/predictive_figures/02_injury_rate_vs_prior_injuries.png" alt="Injury Rate vs Prior Injuries" />
      <br /><sub><b>EDA: Recurrence Effect</b> — 30-day injury probability rises monotonically with prior injury history</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="experiments/docs/predictive_figures/03_performance_model_comparison.png" alt="Performance Model Comparison" />
      <br /><sub><b>2024/25 Forecasting Benchmark</b> — XGBoost achieves the lowest MAE & RMSE vs Baseline and PyTorch LSTM</sub>
    </td>
    <td align="center" width="50%">
      <img src="experiments/docs/predictive_figures/03_xgb_feature_importance.png" alt="XGBoost Performance Feature Importance" />
      <br /><sub><b>Top Performance Drivers</b> — Career & rolling attacking averages + playing-time consistency drive G+A forecasts</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="experiments/docs/predictive_figures/04_pr_and_calibration_curves.png" alt="Injury Risk PR and Calibration Curves" />
      <br /><sub><b>Reliability Check</b> — Precision–Recall & calibration curves verify honest, well-calibrated probabilities</sub>
    </td>
    <td align="center" width="50%">
      <img src="experiments/docs/predictive_figures/04_shap_beeswarm.png" alt="SHAP Beeswarm Feature Impact" />
      <br /><sub><b>SHAP Beeswarm Plot</b> — Direction & magnitude of every workload and history feature on 30-day risk</sub>
    </td>
  </tr>
</table>

---

## 📁 Repository Structure

```text
Pitch-Vision/
├── app.py                              # Unified 4-tab Streamlit web application
├── pipeline_runner.py                  # Single-pass orchestrator connecting all 6 modules + YouTube loader
├── run_event_detection_pipeline.py     # CLI runner for pass spotting, passing networks & offside checks
├── run_team_possession_pipeline.py     # CLI runner for CV detection, tracking, 2D calibration & possession
├── requirements.txt                    # Python dependencies (Streamlit, PyTorch, YOLOv11, XGBoost, SHAP, yt-dlp)
├── packages.txt                        # System apt packages for Streamlit Cloud (ffmpeg, libgl1, libglib2.0-0)
├── Dockerfile                          # Containerized deployment recipe (CPU PyTorch + Streamlit)
├── .streamlit/config.toml              # Dark broadcast theme & 2 GB upload limit
│
├── src/                                # Modules 1–3: Detection, Tracking, Team Clustering & 2D Calibration
│   ├── config.py                       # Class mappings, paths & device configuration
│   ├── detector.py                     # YOLOv11 + BoT-SORT, boot-zone filter, StaticMarkFilter & ball cleaner
│   ├── football_tracker.yaml           # Tuned BoT-SORT tracker settings (match_thresh=0.95, track_buffer=45)
│   ├── team_clusterer.py               # Grass-masked CIELAB GMM jersey clustering & referee exclusion
│   ├── possession_tracker.py           # Hysteresis-based live possession tracker
│   ├── pitch_keypoint_detector.py      # 32-landmark football pitch keypoint detector
│   ├── pitch_calibration.py            # OpenCV RANSAC 3×3 homography & temporal smoothing
│   ├── pitch_visualization.py          # 2D pitch renderer
│   └── spatial_analytics.py            # Occupancy heatmap & rolling-window formation inference
│
├── football_analytics/                 # Modules 4–5: Event Engine, Tactical Metrics, xG/xT & Reporting
│   ├── schemas.py                      # Shared FrameTrackingRecord, PassEvent & OffsideEvent contracts
│   ├── adapters.py                     # CV-to-analytics schema adapters
│   ├── defensive_shape/                # Stretch index, team width, depth & defensive-line height
│   ├── pressing/                       # Pressure episodes, recovery share & PPDA (PRESSURE.md)
│   ├── territory/                      # Field tilt & attacking-third possession share
│   ├── match_phases/                   # Possession phases & interval segmentation
│   ├── expected_goals/                 # Trained xG Logistic Regression vs XGBoost pipeline
│   ├── expected_threat/                # 16×12 Markov Expected Threat (xT) solver
│   ├── tactical_report/                # Automated plain-language tactical summary generator
│   └── integration/                    # Unified Member 4 → Member 5 integration engine (EVALUATION.md)
│
├── predictive_models/                  # Module 6: Player Performance & 30-Day Injury Risk
│   ├── predict.py                      # Fast inference & SHAP driver API
│   ├── DATASET_CARD.md                 # Full Transfermarkt & Injuries dataset audit card
│   ├── performance/                    # Saved XGBoost models (xgb_goal_contrib.json, xgb_minutes.json)
│   ├── injury_risk/                    # Saved calibrated injury model (xgb_injury_30d.json)
│   └── snapshots/                      # Compact 1.8 MB latest-row Parquet snapshots (15,101 players) for cloud UI
│
├── Model/                              # Trained model weights & reports
│   ├── football_detector_best.pt       # Custom YOLOv11 detector weights (Git LFS)
│   ├── xg/                             # Saved xG joblib model & training_report.json
│   └── xt/                             # Saved 16×12 Markov xT npz grid & training_report.json
│
├── data/
│   ├── demo_job/sample_rma_bar/        # Bundled 2.3 MB pre-analyzed El Clásico match for instant cloud preview
│   └── jobs/                           # Local persisted match analysis runs (gitignored)
│
├── docs/images/                        # Curated visual previews & charts embedded in this README
├── football_detector_v2/graphs/        # YOLOv11 training curves, PR curves & confusion matrices
├── experiments/
│   ├── notebooks/predictive/           # 4 reproducible Member 6 Jupyter notebooks (EDA → Modeling → SHAP)
│   ├── docs/predictive_figures/        # 10 saved EDA, forecasting, calibration & SHAP figures
│   └── tests/                          # Predictive pipeline contract tests
├── notebooks/                          # YOLOv11 training & Member 5 tactical analytics notebooks
├── scripts/download_pitch_model.sh     # One-command downloader for 32-keypoint pitch model (140 MB)
├── deploy/nginx_pitch_vision.conf      # Reverse proxy config for VM/Docker hosting
├── Test Data/test_video.mp4            # Built-in 720p Real Madrid vs Barcelona broadcast sample clip
└── tests/                              # 123 automated unit & integration tests across modules
```

---

## 🚀 Quickstart & Deployment

### 1. Run Locally (Windows / Linux / macOS)

```bash
# 1. Clone the repository (with Git LFS for YOLOv11 weights)
git clone https://github.com/AmirAliAttiaAli/Pitch-Vision.git
cd Pitch-Vision

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Optional: pre-download the 32-keypoint 2D pitch model (also auto-downloads on first run)
bash scripts/download_pitch_model.sh

# 4. Launch the Pitch Vision Streamlit app
streamlit run app.py
```

Open **http://localhost:8501** — the bundled **Sample Match — Real Madrid vs Barcelona** loads immediately across all 4 tabs.

> **Additional Broadcast Test Videos:** Extra test match clips are hosted in our shared [Google Drive Test Videos Folder](https://drive.google.com/drive/u/0/folders/1ov9uPWIMoUm0L3W43Z1O7eemSQWHswxb).

### 2. Deploy on Streamlit Community Cloud

Pitch Vision is engineered to run smoothly within **Streamlit Community Cloud's free tier**:
- **Lazy-Loaded Vision Models:** YOLOv11 & 32-keypoint weights load only when a user starts a new video analysis (keeping idle browsing under ~350 MB RAM).
- **1.8 MB Compact Player Snapshots:** `predictive_models/snapshots/` delivers instant `<50ms` squad forecasts for 15,101 players without uploading 40+ MB of raw match logs.
- **2.3 MB Bundled Demo Match:** Visitors see all 4 tabs fully populated on first load with zero wait time.

Deploy directly from [share.streamlit.io](https://share.streamlit.io):
- **Repository:** `AmirAliAttiaAli/Pitch-Vision` · **Branch:** `main` · **Main file path:** `app.py` · **Python:** `3.11`

### 3. Run with Docker

```bash
docker build -t pitch-vision .
docker run -p 8501:8501 pitch-vision
```

---

## 🧪 Testing & Verification

Run the full automated test suite across tracking, 2D calibration, possession, events, offside geometry, tactical analytics, predictive ML, and Streamlit UI:

```bash
# Core, Member 3 (2D Calibration & Possession), Member 4 (Events & Offside) & Member 5 (Tactical) tests
python -m unittest discover -s tests

# Member 6 Predictive ML artifact & inference contract tests
python experiments/tests/test_predictive_pipeline.py

# End-to-end headless Streamlit UI smoke test
python -c "from streamlit.testing.v1 import AppTest; at = AppTest.from_file('app.py', default_timeout=60).run(); assert not at.exception; print('Streamlit AppTest OK')"
```

---

## 🛡️ Responsible AI & Product Guardrails

Pitch Vision is designed for **transparent, honest decision support**:

- **Offside Checks (Non-VAR):** Single-camera broadcast estimates include an explicit geometric **uncertainty band (`±m`)** and label marginal frames `Ambiguous Uncertain` rather than claiming VAR precision.
- **Injury Risk Scores (Non-Clinical):** 30-day risk probabilities are calibrated **workload & history triage indicators** paired with plain-language SHAP factors — **not** medical diagnoses.
- **Player Video Labels:** On-video numbers represent automatic multi-object **Tracking IDs** rather than verified jersey-number identities.
- **Tactical Formations & Short Clips:** Formations reflect rolling spatial trends over time, and short broadcast clips automatically flag sparse metrics with **`(Limited evidence)`**.

---

<div align="center">
  <sub>Built with ⚽ by the <b>Pitch Vision</b> DEPI Graduation Project Team · Licensed under <a href="LICENSE">MIT License</a></sub>
</div>
