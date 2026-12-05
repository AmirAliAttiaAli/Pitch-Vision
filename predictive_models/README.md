# Predictive ML Module (Member 6)

Player performance forecasting and experimental injury-risk modelling for **FootballIQ** (`feature/prediction` branch).

## What Was Built

### 1. Datasets & Cleaning
- **Transfermarkt (`davidcariboo/player-scores`):** 956k modern player-match appearances (2018–2025) merged with player metadata and match context (`club_games.csv`).
- **European Football Injuries (2020–2025):** 15,603 injury logs matched to Transfermarkt players (94.3% name overlap, age-disambiguated to 10,824 physical injuries across 3,454 players).
- **Cleaning & Preprocessing:** Dropped duplicates, clipped invalid minutes (`0–120`) and ages (`15–45`), parsed string durations (`"43 days"` -> `43`), imputed missing metadata, and filtered out non-physical illnesses (e.g., 986 `Corona virus` records, flu, fever) so the injury model focuses on workload-related physical injuries.
- Full dataset details are documented in [DATASET_CARD.md](DATASET_CARD.md).

### 2. Feature Engineering & Time-Aware Split
- Built strictly lagged (`.shift(1)`) rolling features per player to prevent data leakage:
  - **Form:** 3-, 5-, and 10-match rolling averages of minutes, goals, assists, goal contributions, and yellow cards, plus career-to-date expanding averages.
  - **Workload & Fatigue:** Rest days since last match, minutes and games played in the last 7 / 14 / 28 days, Acute:Chronic Workload Ratio (`acwr_7_28`), and prior injury history (`prior_injuries_count`, `prior_days_missed_total`, `days_since_last_injury`).
- **Time-Aware Split (by season):**
  - **Train:** `< 2023-07-01`
  - **Validation:** `2023/24` (`2023-07-01` to `2024-06-30`)
  - **Held-Out Test:** `2024/25` (`>= 2024-07-01`)

### 3. Notebooks & Saved Figures
All experiments and visual documentation live in `experiments/notebooks/predictive/`:
1. `01_dataset_audit_and_eda.ipynb` — Raw data inspection, distributions, missingness, and player overlap.
2. `02_feature_engineering.ipynb` — Cleaning, preprocessing, rolling workload features, and Parquet export.
3. `03_performance_forecasting.ipynb` — Historical Average Baseline, XGBoost Regressor, and PyTorch LSTM.
4. `04_injury_risk_and_shap.ipynb` — Calibrated Logistic Regression, Calibrated XGBoost Classifier, PR/Calibration curves, and SHAP explainability.

All 10 generated plots are saved as PNGs in `experiments/docs/predictive_figures/`.

---

## Final Results (Held-Out Test Season: 2024/25)

### Player Performance Forecasting (`142,292` test appearances)

**Goal Contributions (`goals + assists`):**

| Model | Val MAE | Val RMSE | Test MAE | Test RMSE |
| :--- | :---: | :---: | :---: | :---: |
| Historical Average Baseline | 0.2598 | 0.4266 | 0.2588 | 0.4261 |
| **XGBoost Regressor** | **0.2548** | **0.4169** | **0.2552** | **0.4163** |
| PyTorch LSTM (5-match seq) | 0.2717 | 0.4327 | 0.2721 | 0.4321 |

**Minutes Played:**
- **Historical Average Baseline (Test):** `MAE = 22.25` min | `RMSE = 28.35`
- **XGBoost Regressor (Test):** **`MAE = 18.89` min** | **`RMSE = 24.62`** (~15% error reduction)

### Experimental Injury-Risk Modelling (`56,436` test appearances, Base Rate = `0.1217`)

| Model | PR-AUC | ROC-AUC | Brier Score | Precision@Top20% | Recall@Top20% |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Calibrated Logistic Regression** | **0.1529** | 0.5788 | **0.1065** | 0.1631 | **0.3286** |
| **Calibrated XGBoost (30d)** | 0.1508 | **0.5808** | 0.1066 | **0.1656** | 0.2729 |

SHAP analysis confirms that recent injury recency (`days_since_last_injury`), prior injury history (`prior_injuries_count`), and accumulated match exposure are the primary drivers of predicted risk.

---

## Running Live Inference (Backend Integration)

Install dependencies:
```powershell
pip install -r predictive_models/requirements.txt
```

Run from the terminal for any player:
```powershell
python predictive_models/predict.py "Mohamed Salah"
```

Or import in Python / FastAPI:
```python
from predictive_models.predict import predict_player

result = predict_player("Mohamed Salah")
```

Returns a structured JSON dictionary containing `performance_forecast`, `injury_risk_30d` (calibrated probability, risk level, and top 3 SHAP factors), and `limitations`.

## Limitations
- Injury-risk outputs are **experimental workload-based estimates** built from public match logs and Transfermarkt injury records. They do not include internal GPS training load, wellness data, or clinical diagnostics, and must never be treated as medical advice.
- Sudden contact/impact injuries cannot be predicted from workload history alone, which naturally bounds PR-AUC and recall.
