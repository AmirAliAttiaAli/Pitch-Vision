# Task 2 · Team compactness and defensive shape

Task 2 uses Task 1's metric tracking rows to describe the observed shape of
each team. It returns a team-frame table, summaries over fixed time windows,
and a pitch plot showing the players, centroid, convex hull and defensive line.
The baseline uses spatial geometry and a positional rule.

## Mathematics and research

Let `n` be the number of usable outfield positions in a team-frame and let
`(x_i, y_i)` be player `i`'s position in metres. On the fixed pitch, x runs
goal to goal and y runs across the pitch.

| Metric | Calculation and interpretation |
| --- | --- |
| Centroid | `(sum(x_i)/n, sum(y_i)/n)`. This is the average position of the selected players. |
| Width and depth | `max(y) - min(y)` across the pitch and `max(x) - min(x)` along it. Two teams can have equal area while stretching in different directions. |
| Stretch index | Average Euclidean distance from each player to the centroid. Euclidean distance is `sqrt((x_a-x_b)^2 + (y_a-y_b)^2)`. A smaller value means players are closer to the team centre. |
| Mean pair distance | Calculate the distance between every unique pair and average the results. Ten players give `10 × 9 / 2 = 45` distances. |
| Occupied area | The area of the convex hull, the smallest convex polygon enclosing the selected positions, in square metres. Imagine a rubber band wrapped around the outside players. Coincident or collinear points enclose zero area. |
| Defensive-line height | Identify a defensive unit, take the member closest to their own goal line, and measure the longitudinal distance from that goal line. If the team's own goal is at x = 0, height is `min(defender_x)`. If it is at x = L, height is `L - max(defender_x)`. |

The hull summarizes team spread. It includes gaps between players and does
not model which team can reach the ball first. The shape calculations apply
to the supplied frames. Possession labels can select defending phases for a
downstream comparison.

See the [tracking metrics study](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2016.01513/full)
for centroid, range and stretch, the [tactical analysis pipeline](https://journals.sagepub.com/doi/full/10.1177/17543371251392456)
for hull area, and the [rest-defense study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10690503/)
for the deepest-defender convention.

## Coverage and defensive-line decisions

- The default compares usable positions against ten expected outfield players
  and requires seven to publish metrics. Both values are configurable. Use a
  different expected count when analysing a known numerical imbalance.
- The pipeline excludes known goalkeepers and referees. Keeper IDs can come
  from a role label or a supplied per-match team-to-player mapping. When the
  keeper is unknown, the geometry uses the available players and reports
  `goalkeeper_known=False`. The results can include an unlabelled goalkeeper.
- Positions must be in bounds and finite. Explicitly invisible rows and
  supplied scores below the configured thresholds are excluded. Missing
  visibility and confidence are common in Metrica. Those rows remain usable
  when their coordinates pass the checks.
- At least two observed defender role labels take priority. Otherwise the
  fallback uses the four deepest usable outfield players by default, provided
  the goalkeeper and attacking direction are known. The fallback identifies
  a geometric unit and can select the wrong tactical players during movement
  or occlusion. The result records the selected IDs and method. Missing attack
  direction leaves line height null.
- Window metrics average the per-frame values available in each period and
  clock interval. Coverage columns report how many recorded team-frames had
  shape and line values. A team absent from the input for an entire frame
  contributes no row. Dropped frames are outside this coverage denominator.
  Frame means assume approximately regular sampling.

## Files and functions

| File | Purpose |
| --- | --- |
| `metrics.py` | `calculate_frame_shapes` validates and groups tracking rows, measures coverage, and calculates the geometry. `_hull` handles the polygon and degenerate cases. `_defensive_line` selects defenders and measures their depth. `summarize_shape_windows` averages valid results and reports window-level coverage. |
| `plots.py` | `plot_frame_shapes` renders one frame with player IDs, hull shading, X markers for centroids, and dashed lines for defensive height. |
| `tests/test_defensive_shape.py` | Checks known geometry, goalkeeper and referee exclusion, mirrored attack direction, incomplete visibility, time windows, and the pitch plot. |

Python dependencies are pandas, NumPy, SciPy, and Matplotlib. SciPy computes
pairwise distances and hull geometry. For extended matches, filter to the
period or interval you want to analyse before running the per-frame baseline.

## Run the Metrica example

Use the Home and Away tracking CSVs from
[Metrica Sample Game 1](https://github.com/metrica-sports/sample-data/tree/master/data/Sample_Game_1).
For this first-half sample the opening positions put `Player11` near the home
goal at x = 0 and `Player25` near the away goal at x = 105. These are
sample-specific goalkeeper and direction assumptions, following the
[Friends of Tracking kickoff method](https://github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking/blob/master/Metrica_IO.py).
Supply separate verified directions before analysing other periods or matches.

```python
from pathlib import Path

from football_analytics.defensive_shape.metrics import calculate_frame_shapes, summarize_shape_windows
from football_analytics.defensive_shape.plots import plot_frame_shapes
from football_analytics.tactical_data.loaders import load_metrica_tracking
from football_analytics.tactical_data.preprocessing import filter_rows

data = Path("path/to/Sample_Game_1")
match = "sample-game-1"
tracking = load_metrica_tracking(
    data / "Sample_Game_1_RawTrackingData_Home_Team.csv",
    data / "Sample_Game_1_RawTrackingData_Away_Team.csv",
    match_id=match,
)
directions = {("metrica", match, 1, "home"): 1, ("metrica", match, 1, "away"): -1}
keepers = {("metrica", match, "home"): "Player11", ("metrica", match, "away"): "Player25"}
sample = filter_rows(tracking, period=1, end_s=20.04)
frames = calculate_frame_shapes(sample, directions=directions, goalkeeper_ids=keepers)
windows = summarize_shape_windows(frames, window_s=10)
print(windows[["team_id", "window_start_s", "stretch_index_m", "defensive_line_height_m"]])
fig = plot_frame_shapes(frames.loc[frames["frame_id"].eq(1)])
fig.savefig("task2-defensive-shape.png", dpi=150)
```

The first 500 tracking frames produced 1,000 team-frame rows and six window
rows. At frame 1 the home stretch index was 12.92 m and the away stretch index
was 18.69 m. We checked both teams' centroids, widths, depths, distance
metrics and line heights with independent calculations on the raw CSV.
The hull area was checked with a square of known area in the tests. The
positional defensive-line estimate still needs comparison with tactical
annotations before it can be used as a validated role detector.

Run tests from the repository root with `python -m unittest discover -s tests -v`.

## Integration

Member 1 supplies IDs, team labels, timestamps, goalkeeper labels and
visibility where available. Member 3 supplies metric coordinates in the
fixed pitch frame and calibration confidence. Member 4's events and the
possession feed can identify passages for phase-specific comparisons using
the same source, match, period and clock. Task 2 itself consumes tracking
positions. It does not require an event feed to calculate frame geometry.
