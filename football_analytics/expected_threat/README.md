# Task 7 · Expected threat

Expected threat (xT) estimates how likely a team is to score from a pitch
location before the current sequence ends, allowing it to shoot or move the
ball first. A completed pass or carry gets the destination cell's value
minus the origin cell's value. Moving from a cell valued at 0.02 to one
valued at 0.05 adds 0.03 xT. The reverse move adds −0.03. [Karun Singh's original xT method](https://karun.in/blog/expected-threat.html?trk=public_post_comment-text)

## From events to cell values

1. Express the shot or move in the acting team's attacking orientation. The
   team attacks toward increasing x. Split the metric pitch into 16 columns
   and 12 rows by default. A cell is a state. Two locations in the same cell
   get the same value in this baseline.
2. For each starting cell `i`, count eligible attempts. `p_shot[i]` is the
   share that were shots, `p_goal[i]` is the share of those shots that
   scored, and `p_move[i]` is the share that were passes or carries.
3. Build a matrix `T` in which `T[i,j]` equals successful moves from `i`
   to `j` divided by all attempted moves from `i`. A failed pass or
   unavailable move endpoint can reduce the row sum below one. The missing
   probability represents no modelled continuation. Dispossessions and
   miscontrols also end the sequence and count as attempts in the
   starting cell's action denominator. Unseen cells start and stay at zero.
4. Start with all cells valued at zero. Apply the update until the maximum
   cell change falls below the tolerance:

```text
V_next[i] = p_shot[i] * p_goal[i] + p_move[i] * sum_j(T[i,j] * V[j])
```

The first term is the chance of an immediate goal. The second term adds
the values of reachable cells weighted by the probability of moving there
successfully. Each update accounts for another possible move. In Markov
chain terms, the model keeps the current cell as its state and treats shots
and turnovers as terminal events. Player identity, defensive positioning
and prior actions are outside the state. [Socceraction's xT documentation](https://socceraction.readthedocs.io/en/stable/documentation/valuing_actions/xT.html)

## Data choices and integration

- The model uses passes, carries, shots, dispossessions and miscontrols.
  Shootouts are excluded. Penalties end a labelled sequence but do not
  contribute to cell probabilities. The code keeps a completed pass or a
  carry with a known valid destination as a transition. StatsBomb carries
  with a valid destination generally have no outcome field, so the code
  treats them as completed by convention. Failed movements affect training
  probabilities. The exported per-action xT scores cover successful passes
  and carries.
- The StatsBomb loader provides actor-oriented metric coordinates. For the
  video pipeline, use Member 3's calibrated positions, Member 4's pass
  outcomes and endpoints, and each team's attack direction. Use Task 1's
  coordinate conversion to provide `attack_x_m`, `attack_y_m`,
  `end_attack_x_m` and `end_attack_y_m` on the action table. Inferred carries
  need their own reliable event source for video.
- Net xT sums signed movement values. Positive xT sums only gains. Team
  and player summaries record how many actions were scored. For example,
  a positive move followed by an equally negative move contributes zero
  net xT and a positive amount of positive xT.

## Validation

Training and evaluation use separate matches. In an unseen possession,
the target for an action start is whether the next terminal event for the
same team is a non-penalty goal. A shot, failed move, possession change,
or selected turnover event stops the look-ahead. An unknown shot outcome
censors that sequence. Actions in one possession can share a target.
The comparison uses an always-constant probability estimated from training
actions. Lower Brier score and log loss indicate better probability
estimates. ROC-AUC measures how well higher-risk starts are ranked.

The Euro 2020 run used 40 training and 11 held-out matches. The 16 × 12
grid converged in 142 iterations and scored 18,276 successful held-out moves.
On 20,499 labelled action starts, xT achieved ROC-AUC 0.688, log loss
0.0859 and Brier score 0.01700. The constant baseline gave 0.0907 log loss
and 0.01718 Brier score. The observed goal-label rate was 1.74%, and the
model averaged 1.06%. The ranking and mean probabilities answer different
questions. The underestimation and the single-tournament dataset limit
how broadly these results apply. [StatsBomb Euro 2020 match list](https://github.com/hudl/open-data/blob/master/data/matches/55/43.json)

## Run and reuse

Python dependencies are NumPy, pandas, scikit-learn and Matplotlib. With the
StatsBomb event files in `.venv/task6-data`, run from the repository root.

```powershell
python football_analytics/expected_threat/train.py
python -m unittest discover -s tests
```

Training writes the grid and metadata to `artifacts/xt/model` and the
held-out results and plots to `artifacts/xt/reports`. Pass a directory
containing one numeric match ID JSON per match to use other events. Set
`--model-dir` and `--report-dir` to override the output locations.

- `model.py` defines `Grid.locate` and `prepare_actions` for coordinates,
  `fit_xt` for probability counts and iteration, `score_xt` for xT added,
  `aggregate_xt` for totals, and `save_xt` and `load_xt` for the numeric
  archive. The archive contains the xT grid and transition matrix.
- `evaluation.py` contains match splitting, possession outcome labelling,
  and held-out evaluation.
- `plots.py` draws the learned grid and the top positive moves in one match.
  `train.py` runs the full workflow and exports the scoring and summary CSVs.

```python
from football_analytics.expected_threat.model import aggregate_xt, load_xt, score_xt
from football_analytics.tactical_data.loaders import load_statsbomb_events

model = load_xt("Model/xt/xt.npz")
events = load_statsbomb_events("path/to/match.json", pitch=model.grid.pitch)
moves = score_xt(events, model)
print(aggregate_xt(moves, by_player=True, by_period=True))
```
