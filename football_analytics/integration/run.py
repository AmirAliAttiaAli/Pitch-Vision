"""Run and export the tactical engine from a manifest, StatsBomb match or Member 4 clip."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

if __name__ == "__main__" and not __package__:
    # Direct file execution puts the script directory on the import path.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "football_analytics.integration"

from ..expected_threat.model import load_xt
from ..tactical_data.loaders import load_statsbomb_events
from ..tactical_report import render_markdown
from .engine import AnalysisResult, analyze_match
from .member4 import read_member4_clip
from .schema import CAPABILITIES, AnalysisInput, read_input, write_table


def export_result(result: AnalysisResult, directory: Path, *, table_format: str = "json",
                  upstream: dict | None = None) -> None:
    """Save diagnostics, intermediate tables, period summaries and the final report."""
    if table_format not in ("json", "parquet"):
        raise ValueError("Use JSON or Parquet tables.")
    directory.mkdir(parents=True, exist_ok=True)
    tables = result.tables | {
        name: getattr(result.phases, name) for name in ("match", "periods", "intervals", "rolling", "possession_phases")
    }
    if "defensive_shape_frames" in tables:
        shape = tables["defensive_shape_frames"]
        positions = shape["player_positions"].map(
            lambda players: [dict(player_id=player, x_m=x, y_m=y) for player, x, y in players]
        )
        tables["defensive_shape_frames"] = shape.assign(player_positions=positions)
    for name, frame in tables.items():
        write_table(frame, directory / f"{name}.{table_format}")
    diagnostics = result.diagnostics | {
        "tables": {name: f"{name}.{table_format}" for name in tables},
        "report_available": result.report is not None,
    }
    if upstream is not None:
        diagnostics["upstream"] = upstream
    (directory / "analysis_summary.json").write_text(
        json.dumps(diagnostics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if result.report is not None:
        (directory / "tactical_report.json").write_text(
            json.dumps(result.report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        (directory / "tactical_report.md").write_text(render_markdown(result.report), encoding="utf-8")


def _statsbomb(path: Path) -> AnalysisInput:
    events = load_statsbomb_events(path)
    events = events.loc[events["period"].isin([1, 2, 3, 4])]
    bounds = {int(period): (0.0, float(np.nextafter(end, np.inf)))
              for period, end in events.groupby("period")["timestamp_s"].max().items()}
    return AnalysisInput("statsbomb", path.stem, "match", bounds, events=events,
                         capabilities=frozenset(CAPABILITIES))


def main() -> None:
    """Run the same Python backend from any supported input source."""
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="With no source option, analyze .venv/task6-data/3788765.json with the saved reference models.",
    )
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--manifest", type=Path)
    sources.add_argument("--statsbomb", type=Path)
    sources.add_argument("--member4-dir", type=Path)
    parser.add_argument("--period", type=int, help="Explicit period for a Member 4 clip.")
    parser.add_argument("--duration-s", type=float, help="Actual clip duration, when available.")
    parser.add_argument("--team-0-direction", choices=(-1, 1), type=int)
    parser.add_argument("--xg-model", type=Path, help="Trusted local xG joblib file.")
    parser.add_argument("--xt-model", type=Path, help="Local xT NumPy archive.")
    parser.add_argument("--format", choices=("json", "parquet"), default="json")
    parser.add_argument(
        "--output-dir", type=Path, default=repo_root / "artifacts/integration/analysis",
        help="output directory (default: artifacts/integration/analysis in the repository)",
    )
    args = parser.parse_args()
    if args.manifest is None and args.statsbomb is None and args.member4_dir is None:
        args.statsbomb = repo_root / ".venv/task6-data/3788765.json"
        if not args.statsbomb.is_file():
            parser.error(f"Sample match not found at {args.statsbomb}. Supply an explicit input source.")
        args.xg_model = args.xg_model or repo_root / "Model/xg/xg.joblib"
        args.xt_model = args.xt_model or repo_root / "Model/xt/xt.npz"
    try:
        audit = None
        if args.member4_dir is not None:
            if args.period is None:
                parser.error("--member4-dir requires --period.")
            data, audit = read_member4_clip(args.member4_dir, period=args.period,
                                            team_0_direction=args.team_0_direction, duration_s=args.duration_s)
        elif args.statsbomb is not None:
            data = _statsbomb(args.statsbomb)
        else:
            data = read_input(args.manifest)
        xg = joblib.load(args.xg_model) if args.xg_model else None
        xt = load_xt(args.xt_model) if args.xt_model else None
        result = analyze_match(data, xg_model=xg, xt_model=xt)
        export_result(result, args.output_dir, table_format=args.format, upstream=audit)
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.error(str(error))
    print(f"Saved {data.scope} analysis for {data.match_id} in {args.output_dir}.")


if __name__ == "__main__":
    main()
