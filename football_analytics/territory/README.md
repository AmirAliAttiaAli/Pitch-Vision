# Task 3 · Territorial dominance and spatial control

This module measures where teams occupy the pitch, where their possession takes
place, how much of the attacking-third activity they generate, and which players
are closest to each part of the visible pitch.

## Research and mathematics

| Metric | Calculation |
| --- | --- |
| Pitch zones | Divide the length into bands from the team's own goal. The default cut points are one third and two thirds of the length. A coordinate on an internal boundary enters the next band. `Zones` accepts other names and boundaries. |
| Possession time | Within one match period, an observed ball and possession label at time `t` describe the interval until the next sample. Each usable interval adds `next_t - t` seconds to that team's ball zone. Large gaps are omitted. |
| Attacking-third possession share | Divide a team's attacking-third seconds by that team's seconds in all classified zones. The table also reports all time with a possession label, including intervals where the location or attack direction was unavailable. |
| Field tilt | Count passes, carries, dribbles and shots whose start is in the acting team's attacking third. Divide each team's count by the combined count for the same match or requested event slice. A zero combined count gives an undefined percentage. [Hudl field tilt example](https://hudl.my.site.com/support/s/article/analyze-field-tilt-statsbomb?language=en_US) |
| Occupancy | Subdivide the fixed pitch into a grid. Count valid player observations per cell, then divide by all observations for that team or player in the period. The percentage weights each observation equally. |
| Spatial control | For each player position, keep the points at least as close to that player as to every other player. Clip that Voronoi region to the supplied visible rectangle. A team's control percentage is its total region area divided by the area of that rectangle. [Research on dominance space](https://arxiv.org/abs/2202.00414) |

The Voronoi calculation starts with the supplied rectangle. For points `p` and
`q`, the perpendicular bisector passes through `m = (p + q) / 2`. A point `r`
is on `p`'s side when the dot product `(r - m) · (q - p)` is at most zero.
The code clips the polygon against each player's bisector and applies the
shoelace formula to the remaining vertices. This also works with two sites
or collinear sites. If opposing players occupy the same coordinate, their
region is reported as shared.

A time-to-intercept model would give a player who is running toward a point a
different arrival time from a player who is turning away. The baseline here
uses straight-line distance, ignores velocity and reaction time, and should
be read as a geometric estimate.

## Files and entry points

| File | Use |
| --- | --- |
| `metrics.py` | `Zones.classify` assigns longitudinal bands. `valid_positions` checks usable observations. `possession_by_zone`, `field_tilt` and `spatial_occupancy` return pandas tables. |
| `control.py` | `pitch_control` returns player-region polygons and team area shares. The internal `_clip` and `_area` functions implement half-plane clipping and the shoelace formula. |
| `plots.py` | `plot_occupancy` draws team observations on the same color scale. `plot_control` draws visible Voronoi polygons and area percentages. Both return Matplotlib figures. |
| `tests/test_territory.py` | Checks zone boundaries, possession timing, field tilt, occupancy accounting, clipped areas, ties and rendered figures. |

## Run with Task 1 data

Use pandas, NumPy and Matplotlib. Download the tracking and event CSVs for
[Metrica Sample Game 1](https://github.com/metrica-sports/sample-data/tree/master/data/Sample_Game_1).

```python
from pathlib import Path

from football_analytics.tactical_data.loaders import load_metrica_events, load_metrica_tracking
from football_analytics.tactical_data.preprocessing import with_attacking_coordinates
from football_analytics.territory.control import pitch_control
from football_analytics.territory.metrics import field_tilt, spatial_occupancy
from football_analytics.territory.plots import plot_control, plot_occupancy

folder = Path("path/to/Sample_Game_1")
match = "sample-game-1"
tracking = load_metrica_tracking(
    folder / "Sample_Game_1_RawTrackingData_Home_Team.csv",
    folder / "Sample_Game_1_RawTrackingData_Away_Team.csv",
    match_id=match,
)
events = load_metrica_events(folder / "Sample_Game_1_RawEventsData.csv", match_id=match)
directions = {("metrica", match, 1, "home"): 1, ("metrica", match, 1, "away"): -1}
first_half = events.loc[events["period"].eq(1)]
print(field_tilt(with_attacking_coordinates(first_half, directions)))
sample = tracking.loc[tracking["period"].eq(1) & tracking["frame_id"].le(500)]
regions, control = pitch_control(
    sample.loc[sample["frame_id"].eq(1)], visible_bounds=(0, 0, 105, 68),
)
print(control)
plot_occupancy(spatial_occupancy(sample)).show()
plot_control(regions, control).show()
```

The field-tilt function expects an attacking-oriented `attack_x_m` column
for each event. For StatsBomb observations already verified to use the
acting team's attacking orientation, copy the standardized metric x
coordinate into that column. Provider differences in event coverage can
affect comparisons.

## Integration and limits

- Member 1's possession output supplies `possession_team_id` on the ball row
  of each frame. Join it by source, match, clock, period and frame ID.
  `possession_by_zone` uses the same direction mapping as the example and
  returns an `attacking` row with that zone's possession percentage. Metrica's
  public tracking CSVs lack frame-level possession labels. The possession
  algorithm is tested with explicitly labelled fixtures.
- Member 3 supplies calibrated player and ball positions and, for broadcast
  footage, the visible patch of the pitch. This implementation accepts a
  rectangular evaluation boundary. For a nonrectangular camera footprint,
  use a verified visible rectangle or extend the clipping boundary. The
  sample uses full-pitch bounds because Metrica tracks both teams across the
  pitch.
- Member 4 supplies event types and attacking-oriented event start
  locations after upstream coordinate normalization. Event feeds with
  different coverage are comparable only when their counted types and
  definitions are matched.
- Control percentages are sensitive to missing players. The caller can
  raise `min_players_per_team`. The result reports the number of usable
  observations for both teams. Occupancy and control include goalkeepers.

Run the tests with `python -m unittest discover -s tests -v`.

The Metrica check used 500 tracking frames and 892 first-half events. The
home and away teams recorded 53 and 33 qualifying starts in the attacking
third, giving 61.6% and 38.4% field tilt. An independent raw CSV tally matched
both counts. On frame 1 the team areas were 43.4% and 54.6%, with 2.0% shared
because two opponents were recorded at the same position. An independent grid
of 178,500 pitch points agreed with each area share within 0.2 percentage points.
