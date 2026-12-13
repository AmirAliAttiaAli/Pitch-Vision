# Member 5 Task 1: Data preparation and preprocessing

The output is two pandas tables: tracking observations and match events. Tracking
is a sequence of snapshots, with one row per player or ball per frame. Events
describe individual actions and may carry a player, outcome, start position,
end position, or links to the relevant frame. An event feed can describe passes
and shots without containing a trajectory for every player.

## Research and design decisions

### Coordinates and attacking direction

The tables use a top-left origin. The x-axis runs goal to goal, and the y-axis
runs across the pitch. The default dimensions are 105 by 68 metres. Metrica's
CSV data uses a 1 by 1 grid, and StatsBomb uses a 120 by 80 grid. The conversion
for a grid of size Sx by Sy and a pitch of size L by W is:

```text
x_m = source_x * L / Sx
y_m = source_y * W / Sy
```

For example, Metrica (0.5, 0.5) and StatsBomb (60, 40) both convert to (52.5, 34)
on the default pitch. Dimensions are configurable. For StatsBomb, these are
metric-scaled positions on a reference pitch. Recovering the physical pitch
size for a particular historical match would require separate metadata.

Metrica shares one fixed pitch view across teams. For a team attacking toward
x = 0, a 180-degree rotation gives (L - x, W - y) so the attack points toward
increasing x. A caller supplies the direction per source, match, period and
team. When orienting a tracking table, use the same reference team for all
players and the ball so their relative positions are preserved. The helper adds
columns and keeps the fixed-pitch originals. Unspecified directions remain
null. StatsBomb event coordinates retain the provider's orientation and are
marked `provider_relative`. A physical alignment with tracking would need a
documented mapping and synchronized clocks.

### Cleaning, identifiers and clocks

- Player, team and match IDs are provider-local. Metrica's `Player1` is an
  anonymous tracking label, while StatsBomb supplies player and team IDs. Use
  `source` and `match_id` alongside those IDs. For Metrica, pass the same match
  ID to both loaders and supply Home and Away files from that match.
- Metrica's CSV tracking has two coordinate columns per entity. The loader
  reshapes it into long rows, taking the ball from the Home export so the
  duplicate channel in Away does not count twice. It checks the clocks on shared
  frames. Sample Games 1 and 2 are in scope. Game 3 uses a different EPTS format.
- A coordinate pair must be finite and inside the declared grid for both
  members to count as on-pitch. Missing or invalid pairs stay null in metric
  columns. Numeric source values and status flags remain available, including
  out-of-bounds endpoints that can represent real exits from play. No player
  position or match event is interpolated or invented. Metrica supplies no
  explicit visibility or confidence flags, so those columns stay null.
- Invalid start clocks or periods are excluded. A backward or unavailable event
  end time becomes null. Exact repeated observations collapse. Conflicting
  records sharing a tracking frame or an event ID raise an error.
- `timestamp_s` is seconds from the source clock. Metrica uses its elapsed
  tracking clock. StatsBomb timestamps are relative to the period, so use
  `period` when filtering a time interval across multiple halves. Event type
  labels are lowercased. Provider subtypes and outcomes keep their own semantics.
- Alignment searches only the same source, match, period and clock. It uses the
  supplied event-start frame ID if the clock agrees within the tolerance.
  Otherwise it uses a binary search over sorted frame times to compare the
  previous and next frame, preferring the earlier one on a tie. Anything outside
  the configurable tolerance stays unmatched. `alignment_error_s` is frame time
  minus event time. At 25 Hz consecutive frames are normally 0.04 seconds apart.

### Functions and files

| File | Functions and purpose |
| --- | --- |
| `loaders.py` | `load_metrica_tracking` reads both teams and creates long tracking rows. `load_metrica_events` loads synchronized event CSV data. `load_statsbomb_events` loads one match's JSON including event types, locations, outcome, recipient and possession fields. Internally, `_metrica_tracking_file` reshapes one team file, `_timing` validates start keys, `_prepare_events` finalizes event tables, and `_xy` extracts the horizontal components of a provider location. |
| `preprocessing.py` | `Pitch` validates pitch dimensions. `add_metric_positions` scales and validates a coordinate pair. `filter_rows` selects a team, player, period or time range. `with_attacking_coordinates` adds a left-to-right view. `align_events_to_tracking` links event starts to frames and returns the timing error. |
| `tests/test_tactical_data.py` | Exercises cleaning, the two input formats, filtering, coordinate orientation, and alignment using small temporary files. |

Pandas represents the tables and their nullable fields. NumPy handles
coordinate validation and array-based time matching. The built-in
`json` module reads StatsBomb's nested JSON. JSON Lines is a human-readable
interchange format with one record per line. Parquet is a column-based binary
format that can preserve nullable table types and lets a reader load only the
columns it needs. PyArrow is optional for Parquet exports and unnecessary for
the loaders or tests.

## Run on local samples

Install pandas and NumPy in the Python environment used for this project.
Download the CSV-format match files from
[Metrica Sports](https://github.com/metrica-sports/sample-data/tree/master/data/Sample_Game_1)
and an event JSON from [StatsBomb Open Data](https://github.com/hudl/open-data).
The paths below are local examples. The public datasets are maintained by
their providers.

```python
from pathlib import Path

from football_analytics.tactical_data.loaders import (
    load_metrica_events, load_metrica_tracking, load_statsbomb_events,
)
from football_analytics.tactical_data.preprocessing import align_events_to_tracking, filter_rows

directory = Path("path/to/Sample_Game_1")
tracking = load_metrica_tracking(
    directory / "Sample_Game_1_RawTrackingData_Home_Team.csv",
    directory / "Sample_Game_1_RawTrackingData_Away_Team.csv",
    match_id="sample-game-1",
)
events = load_metrica_events(
    directory / "Sample_Game_1_RawEventsData.csv", match_id="sample-game-1"
)
aligned = align_events_to_tracking(events, tracking)
historical = load_statsbomb_events("path/to/3788741.json")
first_minute = filter_rows(tracking, period=1, start_s=0, end_s=60)
aligned.to_json("aligned_events.jsonl", orient="records", lines=True)
# Optional, with PyArrow installed:
# first_minute.to_parquet("tracking_first_minute.parquet", index=False)
```

Run the tests from the repository root:

```powershell
python -m unittest discover -s tests -p test_tactical_data.py -v
```

The real-data smoke check used the complete Metrica Sample Game 1 event CSV
(1,745 events) and the first 3,000 tracking frames from both teams (87,000
observation rows). Each of the 35 events in those frames aligned to its supplied
frame ID. StatsBomb match 3788741 loaded 3,803 events, including 1,059 passes and
27 shots. The Metrica smoke check covers an extract; it does not establish
alignment accuracy for the full tracking match.

## Handoff to the full project

For video-derived tracking, Member 1 supplies object IDs, teams, timestamps,
roles where available, and possession. Member 3 supplies calibrated metric
coordinates and calibration confidence. Flatten those outputs into tracking
rows while keeping the original IDs and flags. Member 4's JSONL uses
`frame_id` and `timestamp` with nested players, ball and possession. Its event
records carry `start_frame`, `start_time` and `coordinate_mode`. A future adapter
can translate those field names, supply verified period and clock information,
and carry calibrated positions forward. Pixel fallback positions must remain
in image space until calibration is available. A track ID identifies an object
in the video and should remain distinct from a historical player ID. The public
dataset loaders work independently of those upstream modules.
