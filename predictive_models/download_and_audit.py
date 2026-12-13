"""Download and audit Member 6 datasets (Transfermarkt & European Football Injuries).

Downloads datasets via kagglehub, copies CSVs into datasets/predictive/raw/,
and prints a structured audit summary (shapes, columns, date ranges, missing values,
and cross-dataset player overlap).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import kagglehub
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "datasets" / "predictive" / "raw"

DATASETS = {
    "transfermarkt": "davidcariboo/player-scores",
    "injuries": "sananmuzaffarov/european-football-injuries-2020-2025",
}


def sync_dataset(name: str, slug: str) -> Path:
    print(f"\n[Download] {name} ({slug})...")
    cache_path = Path(kagglehub.dataset_download(slug))
    target_dir = RAW_DIR / name
    target_dir.mkdir(parents=True, exist_ok=True)

    csv_files = list(cache_path.rglob("*.csv"))
    for src in csv_files:
        dst = target_dir / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
    print(f"[Synced] {len(csv_files)} CSV files -> {target_dir}")
    return target_dir


def audit_csv(csv_path: Path) -> dict:
    df = pd.read_csv(csv_path, low_memory=False)
    missing_pct = (df.isna().mean() * 100).round(2)
    top_missing = missing_pct[missing_pct > 0].sort_values(ascending=False).head(8).to_dict()

    date_ranges = {}
    for col in df.columns:
        if "date" in col.lower():
            parsed = pd.to_datetime(df[col], errors="coerce")
            valid = parsed.dropna()
            if not valid.empty:
                date_ranges[col] = {
                    "min": str(valid.min().date()),
                    "max": str(valid.max().date()),
                    "valid_pct": round(len(valid) / max(len(df), 1) * 100, 2),
                }

    return {
        "file": csv_path.name,
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "columns": list(df.columns),
        "top_missing_pct": top_missing,
        "date_ranges": date_ranges,
        "sample_rows": df.head(2).astype(str).to_dict(orient="records"),
    }


def main() -> None:
    report: dict[str, object] = {"datasets": {}}

    for name, slug in DATASETS.items():
        ds_dir = sync_dataset(name, slug)
        files_audit = []
        for csv_path in sorted(ds_dir.glob("*.csv")):
            info = audit_csv(csv_path)
            files_audit.append(info)
            print(
                f"  - {info['file']}: {info['rows']:,} rows x {info['cols']} cols"
                + (f" | dates: {info['date_ranges']}" if info["date_ranges"] else "")
            )
        report["datasets"][name] = {"slug": slug, "files": files_audit}

    summary_path = RAW_DIR / "audit_summary.json"
    summary_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Done] Audit summary written to {summary_path}")


if __name__ == "__main__":
    main()
