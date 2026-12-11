"""Export a tactical match report from Task 8 CSV tables."""

import argparse
import json
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.tactical_report"

from . import ReportInput, build_report, render_markdown


def _team(value: str) -> tuple[str, str]:
    team_id, separator, name = value.partition("=")
    if not (separator and team_id.strip() and name.strip()):
        raise argparse.ArgumentTypeError("Use TEAM_ID=NAME for each team.")
    return team_id.strip(), name.strip()


def main() -> None:
    """Read match evidence and write Markdown plus strict, versioned JSON."""
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase_dir", nargs="?", type=Path, default=repo_root / "artifacts/match_phases",
        help="Task 8 CSV directory (default: artifacts/match_phases in the repository)",
    )
    parser.add_argument(
        "--report-dir", type=Path, default=repo_root / "artifacts/tactical_report",
        help="report output directory (default: artifacts/tactical_report in the repository)",
    )
    parser.add_argument("--team", type=_team, action="append", default=[], help="Optional TEAM_ID=NAME.")
    parser.add_argument("--context", type=Path, help="Optional versioned formation and passing-network JSON.")
    args = parser.parse_args()
    if not args.phase_dir.is_dir():
        parser.error(
            f"Match-phase directory not found at {args.phase_dir}. "
            "Run football_analytics/match_phases/run.py or pass the directory containing its CSVs."
        )
    try:
        context = json.loads(args.context.read_text(encoding="utf-8")) if args.context else None
        data = ReportInput.from_csv(args.phase_dir, team_names=dict(args.team), context=context)
        report = build_report(data)
        encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "tactical_report.md").write_text(render_markdown(report), encoding="utf-8")
    (args.report_dir / "tactical_report.json").write_text(encoded + "\n", encoding="utf-8")
    print(f"Saved the report for {len(report['teams'])} teams in {args.report_dir}.")


if __name__ == "__main__":
    main()
