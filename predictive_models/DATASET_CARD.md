# Dataset Card — Predictive ML (Member 6)

This document records the datasets audited and selected for **FootballIQ — Member 6 (Player Performance Forecasting & Injury-Risk Modelling)**, following the dataset preparation checklist in the project documentation.

---

## 1. Football Data from Transfermarkt (`davidcariboo/player-scores`)

- **Source:** [Kaggle — Football Data from Transfermarkt](https://www.kaggle.com/datasets/davidcariboo/player-scores) (upstream pipeline: `dcaribou/transfermarkt-datasets`)
- **Access:** Public on Kaggle (downloaded via `kagglehub`, synced locally to `datasets/predictive/raw/transfermarkt/`, gitignored).
- **Intended Use:**
  1. Primary dataset for **Player Performance Forecasting** (tabular baselines + LSTM/GRU sequential models).
  2. Match-level **Workload & Exposure Feature Engineering** (minutes played, match congestion, rest days, consecutive appearances) to join with injury records.

### Key Tables Audited

| File | Rows | Columns | Date Range | Missing Values Notes |
| --- | ---: | ---: | --- | --- |
| `appearances.csv` | 1,894,350 | 13 | 2012-07-03 to 2026-06-28 | **0% missing** across all columns (`player_id`, `game_id`, `date`, `goals`, `assists`, `minutes_played`, `yellow_cards`, `red_cards`, `competition_id`) |
| `games.csv` | 88,958 | 23 | 2006-06-09 to 2026-07-06 | `home/away_club_position` (28.5% missing, mostly cup/international games), `attendance` (12.1%), `formation` (~9.1%) |
| `club_games.csv` | 177,916 | 11 | — | `own/opponent_position` (28.5% missing), `hosting` (`Home`/`Away`) & `is_win` complete |
| `players.csv` | 50,149 | 26 | DOB: 1968–2011 | `date_of_birth` (0.1% missing), `market_value_in_eur` (17.2% missing), `foot` (11.8% missing), `position` / `sub_position` available |
| `game_lineups.csv` | 3,179,016 | 10 | 2013-07-02 to 2026-07-06 | **0% missing** (`starting_lineup` vs `substitutes`, `position`, `team_captain`) |
| `player_valuations.csv` | 656,301 | 6 | 2000-01-20 to 2026-06-12 | Historical market value snapshots |

### Known Biases & Limitations
- Match-level stats cover minutes, goals, assists, cards, and lineup status, but do **not** include optical tracking or granular event stats (shots, xG, sprints, GPS training load).
- League table positions (`own_position`, `opponent_position`) are only populated for domestic league matches, not cup or international fixtures.

---

## 2. European Football Injuries 2020–2025 (`sananmuzaffarov/european-football-injuries-2020-2025`)

- **Source:** [Kaggle — European Football Injuries (2020–2025)](https://www.kaggle.com/datasets/sananmuzaffarov/european-football-injuries-2020-2025)
- **Access:** Public on Kaggle (downloaded via `kagglehub`, synced locally to `datasets/predictive/raw/injuries/`, gitignored).
- **Intended Use:** Labelled player-level injury events for **Experimental Injury-Risk Modelling** and workload-risk feasibility analysis.

### Audit Summary
- **File:** `full_dataset_thesis - 1.csv`
- **Rows / Columns:** 15,603 injury records × 11 columns (`Season`, `Injury`, `Days`, `Games missed`, `injury_from_parsed`, `injury_until_parsed`, `player_name`, `player_age`, `player_position`, `club`, `league`).
- **Missing Values:** **0% missing** across all 11 columns.
- **Coverage:** 5 consecutive seasons across European top-5 leagues (`2020-02-01` to `2025-06-30`):
  - `20/21`: 3,181 | `21/22`: 3,406 | `22/23`: 2,864 | `23/24`: 2,873 | `24/25`: 3,279
- **Cross-Dataset Overlap with Transfermarkt:**
  - Unique players in injury dataset: **4,080**
  - Exact normalized-name match in Transfermarkt `appearances.csv`: **3,848 players (94.3%)**

### Known Biases & Data Caveats (Critical for Modelling)
1. **Illness vs. Physical Injury Noise:** Top injury labels include non-workload illnesses such as `Corona virus` (986 records), alongside physical/muscular injuries (`Hamstring injury`: 1,256, `Muscle injury`: 960, `muscular problems`: 940, `Knee injury`: 584). **Action:** Filter out infectious/non-sport illnesses (COVID-19, flu, illness, fever, etc.) when defining workload-related injury targets.
2. **Name-Based Joining:** The injury dataset has `player_name` + `club` + `player_age` rather than `player_id`. Joining to Transfermarkt requires normalized name + age/club disambiguation to avoid homonym collisions.
3. **No Training-Load or Medical-History Private Data:** Only match exposure (minutes/games) and public Transfermarkt injury logs are available — internal training intensity, wellness, and clinical diagnostics are absent. Results must be framed as **experimental risk estimates**, never medical advice.

---

## 3. Target & Split Strategy (Time-Aware — No Data Leakage)

### Performance Forecasting Targets
- **Primary Target:** Next-match **Goal Contributions (`goals + assists`)** and **Minutes Played (`minutes_played`)** (or rolling next-5-match totals/averages per player).
- **Time-Aware Split (by Season / Date):**
  - **Train:** Seasons up to `2022/23` (dates `< 2023-07-01`)
  - **Validation:** Season `2023/24` (`2023-07-01` to `2024-06-30`)
  - **Test (Held-Out):** Season `2024/25` (`>= 2024-07-01`)

### Injury-Risk Modelling Target
- **Primary Binary Target:** Whether a player sustains a **non-illness physical injury within the next 14 or 30 days** after a played match (joined from Transfermarkt appearances + injury onset dates `injury_from_parsed`).
- **Time-Aware Split:**
  - **Train:** Seasons `20/21`, `21/22`, `22/23`
  - **Validation:** Season `23/24`
  - **Test (Held-Out):** Season `24/25`
