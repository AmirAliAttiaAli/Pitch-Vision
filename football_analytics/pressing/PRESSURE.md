# Task 5 · Pressing triggers and pressure zones

The detector estimates when an opposition player closes down the ball carrier.
Each episode describes one defender and carrier pair. Simultaneous approaches
by two defenders count as two estimates. PPDA in Task 4 gives an event-based
team ratio. Task 5 uses motion between tracking observations to describe
individual approaches. [Defensive pressure research](https://www.tandfonline.com/doi/full/10.1080/24733938.2022.2158213)

## Geometry and rules

1. Read the carrier and team from the possession label on each usable ball
   row. Find that player's position and the positions of nearby opponents.
2. Estimate each player's velocity vector as change in position divided by
   elapsed seconds. Acceleration would be change in velocity divided by elapsed
   seconds. This baseline uses velocity and separation. Acceleration would
   amplify noise from missed or imprecise positions.
3. Use Euclidean distance `sqrt(dx² + dy²)` for separation. Closing speed is
   `(previous_distance - current_distance) / elapsed_seconds`. A reduction
   from 5.0 m to 4.7 m in 0.1 s gives 3.0 m/s. The defender's own motion
   projected toward the carrier must also pass a minimum. The dot product
   with the unit vector from defender to carrier gives that forward component.
   This avoids counting a stationary defender simply because the carrier
   moves toward them.
4. Join consecutive qualifying intervals. The defaults require at most 5 m
   separation, at least 1 m/s closing speed, at least 0.5 m/s of defender
   motion toward the carrier, and 0.30 s of sustained approach. Camera cuts,
   gaps greater than 0.15 s and lost carrier observations break an episode.
   Tune the gap limit to the actual sampling interval and the duration and
   speed thresholds to labelled footage.
5. Use the most recent qualifying completed pass to the carrier in the
   previous 2 s as a potential trigger. With attack direction `+1` or
   `-1`, a pass is backward if `direction * (end_x - start_x) <= -3 m`.
   A pass toward the touchline must end within 8 m of a sideline and move at
   least 3 m closer to the nearest sideline. One pass can satisfy both rules.
   [Backward-pass triggers](https://www.fifatrainingcentre.com/media/native/practice/talent-coach-programme/Roger_Schmidt-V.pdf) · [Touchline pressing](https://www.fifatrainingcentre.com/en/practice/talent-coach-programme/sessions/preventing-progression-through-central-areas.php)
6. Look for a team possession recovery or a completed backward pass by the
   team under pressure within 3 s after the episode. Record the first covered
   outcome. A gap, cut, or missing possession before the horizon can make
   the outcome unobserved. These are observed follow-up events. Establishing
   that an individual defender caused them requires additional evidence.

## Run and inspect

```python
from pathlib import Path
from football_analytics.pressing.pressure import detect_pressure
from football_analytics.pressing.pressure_reporting import (
    evaluate_pressure, plot_pressure_zones, pressure_zones, summarize_pressure,
)

# Use your already normalized fixed-pitch tracking and pass DataFrames.
# Keys are (source, match_id, period, team_id).
episodes = detect_pressure(tracking, passes, directions=directions)
print(episodes)
print(summarize_pressure(episodes))
if not episodes.empty:
    first = episodes.iloc[0]
    one_period = episodes.loc[
        episodes[["source", "match_id", "clock", "period"]]
        .eq(first[["source", "match_id", "clock", "period"]]).all(axis=1)
    ]
    plot_pressure_zones(pressure_zones(one_period)).savefig(Path("pressure-zones.png"), dpi=150)
# Each manual annotation has the same period keys, pressing_team_id,
# defender_id, start_s and end_s.
print(evaluate_pressure(episodes, annotated))
```

- `pressure.py` builds the tracking snapshots, computes velocities and closing
  speeds, forms episodes, and finds pass triggers and follow-up outcomes.
- `pressure_reporting.py` counts episodes and outcomes, bins onset locations,
  renders the heatmap, and matches estimates to hand-labelled intervals.
  Evaluation uses temporal intersection-over-union, the seconds of overlap
  divided by the seconds covered by either interval. Matching is one-to-one,
  with a default overlap ratio of 0.3. Outcome percentages use observed
  episodes as their denominator.
- `tests/test_pressure.py` covers a manually specified close-down and both
  kinds of pass trigger, recovery, backward progression, missing data,
  camera cuts, and one-to-one matching. Run the project suite with
  `python -m unittest discover -s tests`.

Dependencies are pandas, NumPy, SciPy for annotation matching, and Matplotlib
for the heatmap.

## Project handoff and validation

Member 1 supplies player IDs, teams and possession. Copy the carrier and
team into `possession_player_id` and `possession_team_id` on each ball row.
Member 3 supplies metric player and ball coordinates. Member 4 supplies
completed passes with valid start/end positions, times and recipient IDs
where available. Tracking and events must share the source, match, period
and clock. Set `scene_cut` on the first frame of a new camera segment.
Use one fixed coordinate frame for all players, the ball, and pass endpoints.

The Metrica smoke check used the first 500 tracking frames. The public files
have no frame-level carrier labels. For five short spells, the incoming
pass receiver also took the next recorded action. The smoke check assigned
that receiver only while their tracked position was within 2.5 m of the ball.
Those carrier inputs are event-derived estimates. Independent pressure
annotations on a continuous, calibrated match-video passage are still needed
to measure real-world precision and recall. The existing video smoke export
has pixel positions and sparse possession, so it cannot validate this method.

The smoke check found two Home approaches, from 2.44–3.04 s and
9.40–10.72 s. The second followed a pass toward the touchline. The follow-up
outcome stayed unobserved for both episodes because the carrier labels
did not cover the full outcome window.
