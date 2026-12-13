# Task 4 · Pressing intensity and PPDA

Passes Per Defensive Action (PPDA) measures how many completed opposition
passes occur per recorded defensive action in a specified pitch zone. Count the
two event types, then divide. If the opponent completes 45 qualifying passes
and a team makes 9 qualifying defensive actions, the team's PPDA is 5.0.
Lower PPDA indicates more frequent defensive actions relative to the opponent's
passing. Possession share, match state and competing tactical styles can also
affect the ratio. [Trainor's original pressing metric](https://blogarchive.statsbomb.com/articles/soccer/defensive-metrics-measuring-the-intensity-of-a-high-press/)

## Pressing and the counting rules

A high press challenges the opponent close to its goal. A mid-block engages
around midfield and a low block protects space closer to its own goal.
Positioning, coordination and the moment a team decides to engage matter for
identifying those tactics. PPDA pools events over a match, half or window.
One possession sequence can contribute several passes and can end when control
changes or play stops. The counts can also be inspected at the event level.

The default pressing zone starts 40% of the pitch length from the defending
team's own goal and extends to the opponent's goal. With actor-oriented
coordinates, a team's defensive actions qualify at `x >= 0.4 * pitch.length`.
An opposition pass starts in the same physical area if the passer's x
coordinate is `<= 0.6 * pitch.length`. Both cutoffs are inclusive. On the
default 105 m pitch they are 42 m and 63 m. On the raw StatsBomb grid they
correspond to 48 and 72. Only the start location is used. The project derives
these rules from the published PPDA definitions. [StatsBomb glossary](https://hudl.my.site.com/support/s/article/passes-defensive-action?language=en_US)

| Count | Included |
| --- | --- |
| Opposition passes | Pass events with `Complete` or `Completed` outcome and a qualifying start location. Task 1 supplies `Complete` for StatsBomb passes with the provider's absent outcome. |
| Defensive actions | Interceptions, tackle events or duels labelled Tackle, fouls committed, Dribbled Past, and interception-coded passes. Tackle and interception attempts count regardless of outcome. |

Pressure, clearance, block and ordinary recovery events are outside this
definition. The possession-team field is retained upstream. Interceptions
can change possession, so this calculation uses the acting team and the action
classification for the denominator. An interception-coded pass can count as a
defensive action for the actor and, if complete and in the appropriate zone,
as an opposition pass for the other team.

When there are zero defensive actions the ratio is undefined, including 0/0.
Zero passes with a positive number of actions gives 0. Match and half PPDA
divide summed counts. For a match with window counts of 8/2 and 6/1, the match
ratio is 14/3. Windows each have a period-relative half-open interval
`[start, end)`. By default, they are five minutes long. A match uses the
first two periods unless the caller selects others.

## Files and integration

- `ppda.py` contains `calculate_ppda`, which filters and attributes events,
  then returns match, period and window tables. Its `counted_events` table
  records the event IDs behind both counts. Internally, `_counts` fills in
  zero-count slices and calculates each ratio.
- `plots.py` contains `plot_ppda`, which shows each team's match ratio and
  count totals plus a timeline for each period. Undefined windows appear as gaps.
- `tests/test_ppda.py` checks the counting rules against a hand-counted fixture,
  including boundary locations, zero denominators and missing windows.

The dependencies are pandas, NumPy and Matplotlib. Task 1's StatsBomb loader
provides the event IDs, types, subtypes, outcomes, time, team and metric
coordinates. For the video pipeline, combine Member 4's completed pass events
with labelled tackles, interceptions and other qualifying defensive events.
Member 3's metric coordinates and the teams' attack directions supply the
actor-oriented `attack_x_m` column. Convert the match clock to a
period-relative `timestamp_s` before passing events to the module. Until the
video pipeline supplies defensive events reliably, the StatsBomb data provides
the end-to-end validation source.

## Reproduce the public match example

Download [StatsBomb match 3788741](https://github.com/hudl/open-data/blob/master/data/events/3788741.json)
and run the following from a Python console or notebook with the repository on
the import path.

```python
from football_analytics.pressing.plots import plot_ppda
from football_analytics.pressing.ppda import calculate_ppda
from football_analytics.tactical_data.loaders import load_statsbomb_events

events = load_statsbomb_events("path/to/3788741.json")
result = calculate_ppda(events, window_s=300)
print(result.match.to_string(index=False))
print(result.periods.to_string(index=False))
figure = plot_ppda(result, team_names={"909": "Turkey", "914": "Italy"})
figure.savefig("ppda.png", dpi=150)
```

Run all tests with `python -m unittest discover -s tests -v`.

The raw event tally agreed with both half tables for StatsBomb match 3788741.
Turkey recorded 350 opposition passes and 25 defensive actions (14.00 PPDA).
Italy recorded 263 opposition passes and 35 defensive actions (7.51 PPDA).
The opening five minutes give a real zero-denominator example. Both teams
had qualifying opposition passes, and neither recorded a qualifying
defensive action.
