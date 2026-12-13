"""Check that report observations stay tied to their source evidence."""

from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

if __name__ == "__main__" and not __package__:
    # Running this file directly puts tests/ on the import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from football_analytics.match_phases.aggregation import aggregate_match, metric_rows
from football_analytics.tactical_report import ReportInput, build_report, render_markdown
from football_analytics.tactical_report.schema import TABLES


def _input() -> ReportInput:
    identity = {"source": "footballiq", "match_id": "002", "clock": "period_elapsed"}
    tracking = pd.DataFrame({
        **identity, "team_id": "01", "period": [1, 1, 2, 2],
        "timestamp_s": [0., 300., 0., 300.], "end_s": [300., 600., 300., 600.],
        "phase": ["in_possession", "out_of_possession"] * 2,
    })
    shots = pd.DataFrame({
        **identity, "team_id": "01", "period": [1] * 4 + [2] * 4,
        "timestamp_s": [10, 12, 310, 312] * 2, "phase": "in_possession",
    })
    ppda = shots.iloc[:1].assign(team_id="02")
    rows = [
        metric_rows(tracking, "stretch_index_m", pd.Series([10, 14, 20, 24]), denominator=1),
        metric_rows(shots, "xg", pd.Series([.1, .1, .2, .3, .2, .3, .4, .5])),
        metric_rows(shots, "xg_scored_actions", 1),
        metric_rows(shots, "xg_eligible_actions", 1),
        metric_rows(ppda, "ppda", 1, denominator=0),
    ]
    phases = aggregate_match(pd.concat(rows, ignore_index=True), {1: (0, 600), 2: (0, 600)})
    return ReportInput.from_phases(phases, team_names={"01": "Home", "02": "Away"})


class TestTacticalReport(unittest.TestCase):
    def test_team_report_and_evidence(self):
        report = build_report(_input())
        home, away = report["teams"]
        half = next(claim for claim in home["claims"] if claim["section"] == "Half-by-half comparison"
                    and claim["metric"] == "xg")
        self.assertIn("rose from 0.70 in the first half to 1.40", half["text"])
        self.assertAlmostEqual(half["change"], .70)
        self.assertEqual({row["period"] for row in half["evidence"]}, {1, 2})
        self.assertEqual({row["team_id"] for row in half["evidence"]}, {"01"})
        phase = next(claim for claim in home["claims"] if claim["section"] == "Possession phases")
        self.assertIn("15.00 m in possession and 19.00 m out of possession", phase["text"])
        self.assertTrue(any(claim["section"] == "Changes within a half" for claim in home["claims"]))
        self.assertIn("Defensive shape", away["sections_without_claims"])
        self.assertEqual(away["claims"][0]["support"], "limited")
        self.assertIsNone(away["claims"][0]["evidence"][0]["value"])
        self.assertIn("PPDA was undefined", render_markdown(report))
        json.dumps(report, allow_nan=False)

    def test_low_evidence_suppresses_tracking_and_xg_comparisons(self):
        data = _input()
        periods = data.periods.copy()
        shape = periods["metric"].eq("stretch_index_m") & periods["period"].eq(1)
        periods.loc[shape, ["covered_s", "coverage_pct"]] = [120, 20]
        shots = periods["metric"].eq("xg_eligible_actions") & periods["period"].eq(1)
        periods.loc[shots, ["numerator", "value"]] = 20
        phases = data.possession_phases.copy()
        short = phases["metric"].eq("stretch_index_m") & phases["phase"].eq("in_possession")
        phases.loc[short, ["covered_s", "coverage_pct"]] = [30, 2.5]
        home = build_report(replace(data, periods=periods, possession_phases=phases))["teams"][0]
        self.assertIn("Half-by-half comparison", home["sections_without_claims"])
        self.assertIn("Possession phases", home["sections_without_claims"])

    def test_csv_round_trip_preserves_team_and_match_ids(self):
        data = _input()
        with TemporaryDirectory() as directory:
            for name, (file, _) in TABLES.items():
                getattr(data, name).to_csv(Path(directory) / file, index=False)
            actual = build_report(ReportInput.from_csv(directory, team_names=data.team_names))
        expected = build_report(data)
        self.assertEqual(actual["match"]["match_id"], "002")
        self.assertEqual(actual["teams"][0]["team_id"], "01")
        self.assertEqual(render_markdown(actual), render_markdown(expected))

    def test_rejects_wrong_match_and_inconsistent_values(self):
        data = _input()
        with self.assertRaisesRegex(ValueError, "one match"):
            build_report(replace(data, periods=data.periods.assign(match_id="different")))
        incorrect = data.match.copy()
        incorrect.loc[incorrect["metric"].eq("xg"), "value"] += 1
        with self.assertRaisesRegex(ValueError, "inconsistent with its evidence"):
            build_report(replace(data, match=incorrect))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            build_report(replace(data, match=data.match.assign(value=np.inf)))

    def test_optional_formation_and_passing_context(self):
        data = _input()
        context = {"schema_version": 1, "source": "footballiq", "match_id": "002", "teams": {
            "01": {"formation": {"label": "4-3-3", "observed_frames": 18, "sampled_frames": 22},
                   "passing_links": [
                       {"from_player": "P1", "to_player": "P2", "completed_passes": 9},
                       {"from_player": "P2", "to_player": "P1", "completed_passes": 9},
                   ]},
        }}
        report = build_report(replace(data, context=context))
        home, away = report["teams"]
        claims = [claim for claim in home["claims"] if claim["section"] == "Team context"]
        self.assertIn("4-3-3 in 18 of 22", claims[0]["text"])
        self.assertIn("2 supplied directed links shared the highest count of 9", claims[1]["text"])
        self.assertEqual(len(claims[1]["evidence"][0]["passing_links"]), 2)
        self.assertIn("Team context", away["sections_without_claims"])
        with self.assertRaisesRegex(ValueError, "source and match ID"):
            build_report(replace(data, context=dict(context, match_id="003")))


if __name__ == "__main__":
    unittest.main()
