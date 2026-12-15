"""Unified single-service pipeline runner for Pitch Vision (Streamlit Edition).

Connects all 6 team modules into one progress-reporting pipeline:
  - Members 1 & 2: YOLOv11 detection, BoT-SORT tracking, ball cleaning, team clustering, possession
  - Member 3: 32-keypoint pitch calibration (homography), 2D pitch map, formations & occupancy heatmap
  - Member 4: Pass spotting, passing networks, and experimental offside geometry
  - Member 5: Tactical intelligence (defensive shape, pressing, territory, xG/xT, tactical report)
  - Member 6: Predictive ML (player performance forecasting, 30-day injury risk & SHAP explainability)

Artifacts are stored locally in data/jobs/<job_id>/ so past analyses reload instantly.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import imageio
import imageio_ffmpeg
import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from football_analytics.adapters import frame_state_to_tracking_record
from football_analytics.expected_threat.model import load_xt
from football_analytics.integration.engine import analyze_match
from football_analytics.integration.member4 import read_member4_clip
from football_analytics.integration.run import export_result
from football_analytics.schemas import FrameTrackingRecord, save_tracking_jsonl
from run_event_detection_pipeline import run_member4_analytics
from src.config import DEVICE as DEFAULT_DEVICE
from src.config import POSSESSION_DIST_THRESHOLD
from src.detector import FootballDetector
from src.pitch_calibration import CalibrationConfig, PitchCalibrator
from src.pitch_keypoint_detector import (
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    PitchKeypointDetector,
)
from src.possession_tracker import PossessionTracker
from src.spatial_analytics import (
    DEFAULT_FORMATION_WINDOW_FRAMES,
    PlayerObservation,
    generate_occupancy_heatmap,
    infer_formations,
)
from src.team_clusterer import TeamClusterer

ROOT_DIR = Path(__file__).resolve().parent
JOBS_DIR = ROOT_DIR / "data" / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

ProgressCallback = Optional[Callable[[float, str], None]]


def get_runtime_config() -> Dict[str, Any]:
    """Resolve model directory and compute device from environment variables."""
    model_dir_env = os.environ.get("MODEL_DIR", "").strip()
    if model_dir_env:
        model_dir = Path(model_dir_env)
        if not model_dir.is_absolute():
            model_dir = ROOT_DIR / model_dir
    else:
        model_dir = ROOT_DIR / "Model"

    device = os.environ.get("DEVICE", DEFAULT_DEVICE).strip() or DEFAULT_DEVICE

    det_best = model_dir / "best.pt"
    det_fallback = model_dir / "football_detector_best.pt"
    detector_path = det_best if det_best.is_file() else det_fallback
    pitch_path = model_dir / "football_pitch_detection.pt"

    return {
        "model_dir": model_dir,
        "device": device,
        "detector_model_path": detector_path,
        "pitch_model_path": pitch_path if pitch_path.is_file() else None,
        "xg_model_path": model_dir / "xg" / "xg.joblib",
        "xt_model_path": model_dir / "xt" / "xt.npz",
    }


def load_vision_models() -> Dict[str, Any]:
    """Load YOLOv11 detector and optional 32-keypoint pitch detector once into memory."""
    cfg = get_runtime_config()
    if not cfg["detector_model_path"].is_file():
        raise FileNotFoundError(
            f"Detector weights not found at {cfg['detector_model_path']}. "
            "Check MODEL_DIR or pull Git LFS weights."
        )

    detector = FootballDetector(model_path=str(cfg["detector_model_path"]))
    pitch_path = cfg["pitch_model_path"]
    if pitch_path is None:
        target_pitch = cfg["model_dir"] / "football_pitch_detection.pt"
        try:
            import gdown
            target_pitch.parent.mkdir(parents=True, exist_ok=True)
            gdown.download(
                "https://drive.google.com/uc?id=1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf",
                str(target_pitch),
                quiet=True,
            )
            if target_pitch.is_file() and target_pitch.stat().st_size > 1_000_000:
                pitch_path = target_pitch
        except Exception:
            pitch_path = None

    pitch_detector = None
    if pitch_path is not None:
        pitch_detector = PitchKeypointDetector(
            model_path=pitch_path,
            imgsz=640,
            keypoint_confidence=0.50,
            device=cfg["device"],
        )

    xg_model = None
    if cfg["xg_model_path"].is_file():
        try:
            xg_model = joblib.load(cfg["xg_model_path"])
        except Exception:
            xg_model = None

    xt_model = None
    if cfg["xt_model_path"].is_file():
        try:
            xt_model = load_xt(cfg["xt_model_path"])
        except Exception:
            xt_model = None

    return {
        "config": cfg,
        "detector": detector,
        "pitch_detector": pitch_detector,
        "xg_model": xg_model,
        "xt_model": xt_model,
    }


def load_predictive_bundle() -> Dict[str, Any]:
    """Load Member 6 predictive models, SHAP explainer, and latest player features once."""
    snap_dir = ROOT_DIR / "predictive_models" / "snapshots"
    snap_perf = snap_dir / "latest_perf_snapshot.parquet"
    snap_inj = snap_dir / "latest_inj_snapshot.parquet"

    proc_dir = ROOT_DIR / "datasets" / "predictive" / "processed"
    perf_path = proc_dir / "performance_features.parquet"
    inj_path = proc_dir / "injury_risk_features.parquet"
    goal_model_path = ROOT_DIR / "predictive_models" / "performance" / "xgb_goal_contrib.json"
    mins_model_path = ROOT_DIR / "predictive_models" / "performance" / "xgb_minutes.json"
    inj_model_path = ROOT_DIR / "predictive_models" / "injury_risk" / "xgb_injury_30d.json"

    models_ok = all(p.is_file() for p in (goal_model_path, mins_model_path, inj_model_path))
    use_snapshots = snap_perf.is_file() and snap_inj.is_file()
    use_processed = perf_path.is_file() and inj_path.is_file()

    if not models_ok or not (use_snapshots or use_processed):
        return {"available": False}

    if use_snapshots:
        latest_perf = pd.read_parquet(snap_perf).reset_index(drop=True)
        if "club_name" not in latest_perf.columns:
            latest_perf["club_name"] = "Other / Unlisted"
        latest_inj = pd.read_parquet(snap_inj).set_index("player_id")
    else:
        perf_df = pd.read_parquet(perf_path)
        # Keep only the latest match row per player for instant UI inference (<50ms)
        latest_perf = (
            perf_df.sort_values("date")
            .drop_duplicates(subset=["player_id"], keep="last")
            .reset_index(drop=True)
        )

        clubs_path = ROOT_DIR / "datasets" / "predictive" / "raw" / "transfermarkt" / "clubs.csv"
        if clubs_path.is_file():
            clubs_df = pd.read_csv(clubs_path, usecols=["club_id", "name"]).rename(columns={"name": "club_name"})
            latest_perf = latest_perf.merge(clubs_df, left_on="player_club_id", right_on="club_id", how="left").drop(columns=["club_id"])
            latest_perf["club_name"] = latest_perf["club_name"].fillna("Other / Unlisted")
        else:
            latest_perf["club_name"] = "Other / Unlisted"

        inj_df = pd.read_parquet(inj_path)
        latest_inj = (
            inj_df.sort_values("date")
            .drop_duplicates(subset=["player_id"], keep="last")
            .set_index("player_id")
        )

    goal_model = xgb.XGBRegressor()
    goal_model.load_model(goal_model_path)

    mins_model = xgb.XGBRegressor()
    mins_model.load_model(mins_model_path)

    inj_model = xgb.XGBClassifier()
    inj_model.load_model(inj_model_path)

    explainer = shap.TreeExplainer(inj_model)

    return {
        "available": True,
        "latest_perf": latest_perf,
        "latest_inj": latest_inj,
        "goal_model": goal_model,
        "mins_model": mins_model,
        "inj_model": inj_model,
        "explainer": explainer,
    }


def _align_predictive_features(row_df: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:
    pos = str(row_df["position"].iloc[0]) if "position" in row_df else "Unknown"
    X = row_df.copy()
    for col in feature_names:
        if col.startswith("pos_"):
            X[col] = 1.0 if col == f"pos_{pos}" else 0.0
        elif col not in X.columns:
            X[col] = 0.0
    return X[feature_names].astype(float)


def predict_player_fast(player_name: str, bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Instant player forecast + 30-day injury risk + SHAP factors using cached bundle."""
    if not bundle.get("available"):
        raise RuntimeError("Predictive ML processed tables or models are not available.")

    latest_perf: pd.DataFrame = bundle["latest_perf"]
    latest_inj: pd.DataFrame = bundle["latest_inj"]
    query = player_name.strip().lower()

    exact = latest_perf[latest_perf["clean_name"] == query]
    matches = exact if not exact.empty else latest_perf[latest_perf["clean_name"].str.contains(query, na=False)]
    if matches.empty:
        raise ValueError(f"Player '{player_name}' not found.")

    row = matches.sort_values("prior_matches_played", ascending=False).iloc[[0]]
    pid = int(row["player_id"].iloc[0])
    full_name = str(row["player_name"].iloc[0])

    goal_model = bundle["goal_model"]
    mins_model = bundle["mins_model"]
    inj_model = bundle["inj_model"]
    explainer = bundle["explainer"]

    X_perf = _align_predictive_features(row, goal_model.get_booster().feature_names)
    pred_gc = float(np.clip(goal_model.predict(X_perf)[0], 0.0, None))
    pred_mins = float(np.clip(mins_model.predict(X_perf)[0], 0.0, 120.0))

    if pid in latest_inj.index:
        inj_row = latest_inj.loc[[pid]].reset_index()
    else:
        inj_row = row.copy()
        inj_row["prior_injuries_count"] = 0
        inj_row["prior_days_missed_total"] = 0.0
        inj_row["days_since_last_injury"] = 365.0

    inj_feats = inj_model.get_booster().feature_names
    X_inj = _align_predictive_features(inj_row, inj_feats)
    raw_p = float(np.clip(inj_model.predict_proba(X_inj)[0, 1], 1e-6, 1 - 1e-6))
    pos_weight = (1.0 - 0.0951) / 0.0951
    risk_prob = (raw_p / pos_weight) / ((raw_p / pos_weight) + (1.0 - raw_p))
    risk_level = "High" if risk_prob >= 0.16 else ("Medium" if risk_prob >= 0.11 else "Low")

    sv = explainer.shap_values(X_inj)[0]
    top_idx = np.argsort(np.abs(sv))[::-1][:5]
    top_factors = [
        {
            "feature": inj_feats[i],
            "value": round(float(X_inj.iloc[0, i]), 2),
            "shap_impact": round(float(sv[i]), 4),
        }
        for i in top_idx
    ]

    return {
        "player_id": pid,
        "player_name": full_name,
        "position": str(row["position"].iloc[0]),
        "club_name": str(row["club_name"].iloc[0]) if "club_name" in row else "Unknown",
        "as_of_date": str(pd.to_datetime(row["date"].iloc[0]).date()),
        "prior_matches_played": int(row["prior_matches_played"].iloc[0]),
        "mins_last_28d": round(float(row["mins_last_28d"].iloc[0]), 1),
        "days_since_last_match": round(float(row["days_since_last_match"].iloc[0]), 1),
        "performance_forecast": {
            "predicted_goal_contributions": round(pred_gc, 3),
            "predicted_minutes": round(pred_mins, 1),
            "hist_avg_goal_contributions": round(float(row["hist_avg_goal_contributions"].iloc[0]), 3),
            "hist_avg_minutes": round(float(row["hist_avg_minutes_played"].iloc[0]), 1),
        },
        "injury_risk_30d": {
            "probability": round(risk_prob, 4),
            "risk_level": risk_level,
            "top_shap_factors": top_factors,
        },
        "limitations": (
            "Experimental workload-based estimate using public match and injury logs; "
            "not a clinical diagnosis or medical advice."
        ),
    }


def predict_match_squads(
    team_a_club: str,
    team_b_club: str,
    bundle: Dict[str, Any],
) -> pd.DataFrame:
    """Batch-score all recent active players from the two match clubs in <0.15s."""
    if not bundle.get("available"):
        return pd.DataFrame()

    latest_perf: pd.DataFrame = bundle["latest_perf"]
    latest_inj: pd.DataFrame = bundle["latest_inj"]
    clubs = [c for c in (team_a_club, team_b_club) if c]
    squad = latest_perf[
        latest_perf["club_name"].isin(clubs)
        & (pd.to_datetime(latest_perf["date"]) >= pd.Timestamp("2024-07-01"))
    ].copy()
    if squad.empty:
        squad = latest_perf[latest_perf["club_name"].isin(clubs)].sort_values("date", ascending=False).head(40).copy()
    if squad.empty:
        return pd.DataFrame()

    goal_model = bundle["goal_model"]
    mins_model = bundle["mins_model"]
    inj_model = bundle["inj_model"]

    perf_feats = goal_model.get_booster().feature_names
    inj_feats = inj_model.get_booster().feature_names

    # Build aligned performance matrix cleanly
    Xp = squad.copy()
    for col in perf_feats:
        if col.startswith("pos_"):
            pos_val = col.replace("pos_", "")
            Xp[col] = (Xp["position"].fillna("Unknown") == pos_val).astype(float)
        elif col not in Xp.columns:
            Xp[col] = 0.0
    Xp_mat = Xp[perf_feats].astype(float)

    pred_gc = np.clip(goal_model.predict(Xp_mat), 0.0, None)
    pred_mins = np.clip(mins_model.predict(Xp_mat), 0.0, 120.0)

    # Merge injury history for squad players
    inj_cols = ["prior_injuries_count", "prior_days_missed_total", "days_since_last_injury"]
    Xi = squad.copy()
    inj_lookup = latest_inj[inj_cols] if all(c in latest_inj.columns for c in inj_cols) else pd.DataFrame()
    if not inj_lookup.empty:
        Xi = Xi.merge(inj_lookup, left_on="player_id", right_index=True, how="left")
    Xi["prior_injuries_count"] = Xi.get("prior_injuries_count", pd.Series(0, index=Xi.index)).fillna(0)
    Xi["prior_days_missed_total"] = Xi.get("prior_days_missed_total", pd.Series(0.0, index=Xi.index)).fillna(0.0)
    Xi["days_since_last_injury"] = Xi.get("days_since_last_injury", pd.Series(365.0, index=Xi.index)).fillna(365.0)
    for col in inj_feats:
        if col.startswith("pos_"):
            pos_val = col.replace("pos_", "")
            Xi[col] = (Xi["position"].fillna("Unknown") == pos_val).astype(float)
        elif col not in Xi.columns:
            Xi[col] = 0.0
    raw_p = np.clip(inj_model.predict_proba(Xi[inj_feats].astype(float))[:, 1], 1e-6, 1 - 1e-6)
    pos_w = (1.0 - 0.0951) / 0.0951
    cal_p = (raw_p / pos_w) / ((raw_p / pos_w) + (1.0 - raw_p))
    levels = ["High" if p >= 0.16 else ("Medium" if p >= 0.11 else "Low") for p in cal_p]

    out = pd.DataFrame({
        "Player": squad["player_name"].values,
        "Club": squad["club_name"].values,
        "Position": squad["position"].values,
        "Expected G+A": np.round(pred_gc, 2),
        "Expected Mins": np.round(pred_mins, 0).astype(int),
        "28d Mins": np.round(squad["mins_last_28d"].values, 0).astype(int),
        "30d Injury Risk %": np.round(cal_p * 100.0, 1),
        "Risk Level": levels,
    })
    return out.sort_values("Expected G+A", ascending=False).reset_index(drop=True)


def _get_ffmpeg_binary() -> Optional[str]:
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


_TIME_RE = re.compile(r"^\d{1,2}:\d{2}(:\d{2})?$")


def _parse_timestamp_seconds(ts: str) -> float:
    parts = [int(p) for p in ts.strip().split(":")]
    if len(parts) == 2:
        return float(parts[0] * 60 + parts[1])
    if len(parts) == 3:
        return float(parts[0] * 3600 + parts[1] * 60 + parts[2])
    raise ValueError(f"Invalid timestamp: {ts}")


def download_youtube_video(
    url: str,
    out_path: Path,
    *,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
) -> Tuple[Path, str]:
    """Download a full YouTube video or a fast HTTP-range-seeked [start_time, end_time] clip as MP4.

    Returns (downloaded_mp4_path, friendly_video_label).
    """
    clean_url = url.strip()
    if not clean_url.startswith(("http://", "https://")):
        raise ValueError("Please enter a valid YouTube URL starting with https://")

    use_section = bool(start_time and end_time)
    duration_s = 0.0
    st_clean = ""
    en_clean = ""
    if use_section:
        st_clean = start_time.strip()
        en_clean = end_time.strip()
        if not _TIME_RE.match(st_clean) or not _TIME_RE.match(en_clean):
            raise ValueError("Use MM:SS or HH:MM:SS format for Start and End times (e.g. 00:26:05).")
        duration_s = _parse_timestamp_seconds(en_clean) - _parse_timestamp_seconds(st_clean)
        if duration_s <= 0:
            raise ValueError("End Time must be greater than Start Time.")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    ffmpeg_bin = _get_ffmpeg_binary()
    fmt = "bestvideo[height<=720][ext=mp4]/best[height<=720][ext=mp4]/bestvideo[height<=720]/best"

    # Fetch title & direct stream URL in one single fast yt-dlp call (~5s)
    meta_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "yt_dlp",
            "--no-playlist",
            "-f",
            fmt,
            "--print",
            "%(title)s",
            "--print",
            "%(url)s",
            clean_url,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=45,
    )
    if meta_proc.returncode != 0 or len(meta_proc.stdout.strip().splitlines()) < 2:
        err_tail = (meta_proc.stderr or meta_proc.stdout or "Unknown yt-dlp error").strip().splitlines()[-3:]
        raise RuntimeError("Could not resolve YouTube stream: " + " | ".join(err_tail))

    lines = [l.strip() for l in meta_proc.stdout.strip().splitlines() if l.strip()]
    title = lines[0][:55]
    stream_url = lines[1]

    if use_section and ffmpeg_bin:
        # Fast HTTP range-seek straight to start_time (avoids downloading earlier minutes!)
        ff_cmd = [
            ffmpeg_bin,
            "-y",
            "-ss",
            st_clean,
            "-i",
            stream_url,
            "-t",
            f"{duration_s:.2f}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(out_path),
        ]
        proc = subprocess.run(ff_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
        if proc.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
            err_tail = (proc.stderr or "FFmpeg clip extraction failed").strip().splitlines()[-3:]
            raise RuntimeError("YouTube clip download failed: " + " | ".join(err_tail))
    else:
        cmd = [
            sys.executable,
            "-m",
            "yt_dlp",
            "--no-playlist",
            "--force-overwrites",
            "--no-part",
            "-f",
            fmt,
            "-o",
            str(out_path),
            clean_url,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=600)
        if proc.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
            err_tail = (proc.stderr or proc.stdout or "Unknown yt-dlp error").strip().splitlines()[-3:]
            raise RuntimeError("YouTube download failed: " + " | ".join(err_tail))

    label = f"{title} ({st_clean}-{en_clean})" if use_section else title
    return out_path, label


def transcode_to_h264(raw_mp4: Path, out_mp4: Path) -> Path:
    """Convert raw video to browser-compatible H.264 (yuv420p + faststart)."""
    ffmpeg_bin = _get_ffmpeg_binary()
    if ffmpeg_bin is None:
        if raw_mp4 != out_mp4:
            shutil.copy2(raw_mp4, out_mp4)
        return out_mp4

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(raw_mp4),
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-preset",
        "fast",
        "-crf",
        "23",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not out_mp4.is_file() or out_mp4.stat().st_size == 0:
        if raw_mp4 != out_mp4 and raw_mp4.is_file():
            shutil.copy2(raw_mp4, out_mp4)
    return out_mp4


def _render_heatmap_png(
    heatmap: np.ndarray,
    out_path: Path,
    pitch_length_m: float = PITCH_LENGTH_M,
    pitch_width_m: float = PITCH_WIDTH_M,
) -> None:
    """Render a clean dark-themed 2D pitch occupancy heatmap PNG."""
    fig, ax = plt.subplots(figsize=(8.5, 5.2), facecolor="#0B1120")
    ax.set_facecolor("#123524")
    if heatmap.size > 0 and float(np.max(heatmap)) > 0:
        norm = heatmap.astype(float) / float(np.max(heatmap))
        masked = np.ma.masked_where(norm < 0.04, norm)
        cmap = plt.cm.YlOrRd.copy()
        cmap.set_bad(alpha=0.0)
        ax.imshow(
            masked,
            extent=[0, pitch_length_m, pitch_width_m, 0],
            origin="upper",
            cmap=cmap,
            alpha=0.88,
            interpolation="bicubic",
            aspect="auto",
        )
    # Draw crisp pitch markings
    lc = "#E2E8F0"
    ax.plot([0, pitch_length_m, pitch_length_m, 0, 0], [0, 0, pitch_width_m, pitch_width_m, 0], color=lc, lw=1.4)
    ax.plot([pitch_length_m / 2, pitch_length_m / 2], [0, pitch_width_m], color=lc, lw=1.2)
    circle = plt.Circle((pitch_length_m / 2, pitch_width_m / 2), 9.15, color=lc, fill=False, lw=1.2)
    ax.add_patch(circle)
    # Left & right penalty boxes
    pb_l, pb_w = 16.5, 40.32
    y0, y1 = (pitch_width_m - pb_w) / 2, (pitch_width_m + pb_w) / 2
    ax.plot([0, pb_l, pb_l, 0], [y0, y0, y1, y1], color=lc, lw=1.2)
    ax.plot([pitch_length_m, pitch_length_m - pb_l, pitch_length_m - pb_l, pitch_length_m], [y0, y0, y1, y1], color=lc, lw=1.2)

    ax.set_xlim(-2, pitch_length_m + 2)
    ax.set_ylim(pitch_width_m + 2, -2)
    ax.set_title("2D Pitch Spatial Occupancy Heatmap", color="#F8FAFC", fontsize=12, pad=10)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


def _scale_homography_to_105x68(H_120x70: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Scale Member 3's Roboflow 120x70m homography into Member 4/5's 105x68m pitch."""
    if H_120x70 is None:
        return None
    scale = np.diag([105.0 / PITCH_LENGTH_M, 68.0 / PITCH_WIDTH_M, 1.0])
    return scale @ H_120x70


def run_match_job(
    input_video_path: Path,
    models: Dict[str, Any],
    *,
    video_label: Optional[str] = None,
    process_step: int = 3,
    sample_max_frames: int = 45,
    sample_step: int = 5,
    max_frames: Optional[int] = None,
    enable_pitch_calibration: bool = True,
    dist_threshold: float = POSSESSION_DIST_THRESHOLD,
    progress_cb: ProgressCallback = None,
) -> Dict[str, Any]:
    """Execute the full FootballIQ pipeline for one match video and save job artifacts."""

    def _emit(frac: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(float(np.clip(frac, 0.0, 1.0)), msg)

    input_video_path = Path(input_video_path)
    if not input_video_path.is_file():
        raise FileNotFoundError(f"Video not found: {input_video_path}")

    job_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    stored_input = job_dir / f"input{input_video_path.suffix or '.mp4'}"
    if input_video_path.resolve() != stored_input.resolve():
        shutil.copy2(input_video_path, stored_input)

    t0 = time.time()
    _emit(0.02, "Opening match video...")

    cap = cv2.VideoCapture(str(stored_input))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {stored_input}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames = min(total_frames_raw, max_frames) if max_frames else total_frames_raw

    detector: FootballDetector = models["detector"]
    pitch_detector: Optional[PitchKeypointDetector] = (
        models["pitch_detector"] if enable_pitch_calibration else None
    )
    clusterer = TeamClusterer(n_teams=2)
    possession_tracker = PossessionTracker(
        dist_threshold=dist_threshold,
        confirm_frames=2,
        switch_frames=2,
        release_frames=3,
    )
    pitch_calibrator = PitchCalibrator(
        config=CalibrationConfig(max_dropout_frames=8, smoothing_alpha=0.25)
    )

    # ------------------------------------------------------------------
    # PHASE 1: Sample jerseys & fit 2-team GMM
    # ------------------------------------------------------------------
    detector.reset_tracker()
    sampled_crops = []
    phase1_limit = min(sample_max_frames, total_frames)
    f_idx = 0
    while cap.isOpened() and f_idx < phase1_limit:
        ret, frame = cap.read()
        if not ret:
            break
        if f_idx % sample_step == 0:
            st = detector.process_frame(frame, frame_index=f_idx, use_tracking=False, detect_ball=False)
            for p in st.players.values():
                crop = clusterer.crop_torso(frame, p.bbox)
                if crop.size > 0:
                    sampled_crops.append(crop)
            _emit(0.03 + 0.11 * (f_idx / max(phase1_limit, 1)), f"Step 1/6: Learning team jersey colors ({len(sampled_crops)} samples)...")
        f_idx += 1
    cap.release()

    if not clusterer.fit_gmm(sampled_crops):
        raise RuntimeError("Could not cluster two teams from the sampled video frames.")

    t1_bgr = tuple(int(v) for v in clusterer.team_colors_bgr[0])
    t2_bgr = tuple(int(v) for v in clusterer.team_colors_bgr[1])

    # ------------------------------------------------------------------
    # PHASE 2: Member 1 & 2 detection, BoT-SORT tracking & ball cleaning
    # ------------------------------------------------------------------
    _emit(0.15, "Step 2/6: Preparing frames for player & ball tracking...")
    cap = cv2.VideoCapture(str(stored_input))
    sampled_indices: List[int] = []
    sampled_frames: List[np.ndarray] = []
    idx = 0
    while cap.isOpened():
        if max_frames is not None and idx >= max_frames:
            break
        ret, frame = cap.read()
        if not ret:
            break
        if idx % process_step == 0:
            sampled_indices.append(idx)
            sampled_frames.append(frame)
        idx += 1
    cap.release()

    total_sampled = max(1, len(sampled_frames))
    detector.reset_tracker()
    eff_fps = max(1.0, fps / max(1, process_step))
    detector.static_marks.set_rate(eff_fps)

    raw_states = []
    motions = []
    for k, frame in enumerate(sampled_frames):
        st = detector.process_frame(frame, frame_index=sampled_indices[k], use_tracking=True)
        raw_states.append(st)
        motions.append(detector.last_motion)
        if k == 0 or (k + 1) % 3 == 0 or (k + 1) == total_sampled:
            frac = 0.16 + 0.46 * ((k + 1) / total_sampled)
            _emit(frac, f"Step 2/6: Tracking players & ball ({k + 1}/{total_sampled} frames)...")

    # Temporal stabilization & ball cleaning (Member 2)
    from src.detector import BALL_ID, BBox, DetectedObject, clean_ball_tracks, select_ball_track, stabilize_people
    from src.config import CLASS_BALL, CLASS_NAMES

    _emit(0.63, "Step 2/6: Smoothing player tracks & ball movement...")
    if raw_states:
        stabilize_people(raw_states, eff_fps=eff_fps)
        for st in raw_states:
            for c in st.ball_candidates:
                c.on_static_mark = bool(c.mark and c.mark["static"])
        selected_balls = select_ball_track(
            [st.ball_candidates for st in raw_states],
            motions,
            eff_fps=eff_fps,
            frame_height=sampled_frames[0].shape[0],
        )
        ball_frames = []
        for st, ball in zip(raw_states, selected_balls):
            if st.ball is not None:
                st.all_objects.pop(st.ball.id, None)
            st.ball = ball
            if ball is None:
                ball_frames.append({})
            else:
                b = ball.bbox
                ball_frames.append({1: {"bbox": [b.x1, b.y1, b.x2, b.y2]}})
        _, cleaned_balls = clean_ball_tracks(ball_frames, fps=fps, frame_stride=process_step, max_interp_seconds=0.6)
        for k, st in enumerate(raw_states):
            cleaned = cleaned_balls[k].get(1)
            if cleaned is None:
                st.ball = None
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in cleaned["bbox"]]
            if st.ball is not None:
                st.ball.bbox = BBox(x1, y1, x2, y2)
            else:
                st.ball = DetectedObject(
                    id=BALL_ID,
                    class_id=CLASS_BALL,
                    class_name=CLASS_NAMES.get(CLASS_BALL, "ball"),
                    confidence=0.0,
                    bbox=BBox(x1, y1, x2, y2),
                )
            st.all_objects[st.ball.id] = st.ball

    states_by_frame = dict(zip(sampled_indices, raw_states))
    ball_detected_frames = sum(1 for st in raw_states if st.ball is not None)
    del sampled_frames

    # ------------------------------------------------------------------
    # PHASE 3: Pitch calibration, possession, 2D radar & Member 4 records
    # ------------------------------------------------------------------
    _emit(0.66, "Step 3/6: Mapping 2D pitch positions & possession...")
    raw_video_path = job_dir / "annotated_raw.mp4"
    annotated_video_path = job_dir / "annotated.mp4"
    spatial_jsonl_path = job_dir / "spatial_records.jsonl"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_video_path), fourcc, max(1.0, fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create raw output video: {raw_video_path}")

    cap = cv2.VideoCapture(str(stored_input))
    spatial_observations: List[PlayerObservation] = []
    member4_records: List[FrameTrackingRecord] = []
    smoothed_pitch_pos: Dict[str, Tuple[float, float]] = {}

    possession_seconds = {0: 0.0, 1: 0.0}
    uncontrolled_seconds = 0.0
    frame_interval_seconds = process_step / max(fps, 1.0)
    calibrated_frames = 0

    last_frame_state = None
    last_team_predictions: Dict[int, Any] = {}
    last_poss_info = None
    last_cal_conf = 0.0
    last_landmark_count = 0

    frame_index = 0
    processed_count = 0
    with spatial_jsonl_path.open("w", encoding="utf-8") as spatial_file:
        while cap.isOpened():
            if max_frames is not None and frame_index >= max_frames:
                break
            ret, frame = cap.read()
            if not ret:
                break

            is_processed = frame_index in states_by_frame
            if is_processed:
                processed_count += 1
                correspondences = None
                if pitch_detector is not None:
                    try:
                        correspondences = pitch_detector(frame, frame_index)
                    except Exception:
                        correspondences = None

                if correspondences is None:
                    pitch_cal = pitch_calibrator.update(None, None, frame=frame)
                else:
                    pitch_cal = pitch_calibrator.update(correspondences[0], correspondences[1], frame=frame)

                cal_conf = float(pitch_cal.calibration_confidence)
                if cal_conf > 0.0:
                    calibrated_frames += 1

                frame_state = states_by_frame[frame_index]
                team_predictions = {
                    pid: clusterer.predict_team(clusterer.crop_torso(frame, p.bbox), track_id=p.id)
                    for pid, p in frame_state.players.items()
                }
                poss_info = possession_tracker.get_possession(
                    frame, frame_state, clusterer, team_predictions=team_predictions
                )

                # Capture Member 4 canonical tracking record in the exact same pass
                H_105 = _scale_homography_to_105x68(pitch_cal.homography)
                m4_rec = frame_state_to_tracking_record(
                    frame_state=frame_state,
                    fps=fps,
                    match_id=job_id,
                    frame=frame,
                    clusterer=clusterer,
                    possession_info=poss_info,
                    homography=H_105,
                    calibration_confidence=cal_conf,
                )
                member4_records.append(m4_rec)

                last_frame_state = frame_state
                last_team_predictions = team_predictions
                last_poss_info = poss_info
                last_cal_conf = cal_conf
                last_landmark_count = (
                    len(pitch_detector.last_detected_keypoints) if pitch_detector is not None else 0
                )

                if processed_count % 5 == 0 or processed_count == total_sampled:
                    frac = 0.66 + 0.19 * (processed_count / total_sampled)
                    _emit(frac, f"Step 3/6: Building 2D radar & possession ({processed_count}/{total_sampled} frames)...")

            if last_frame_state is not None:
                annotated = frame.copy()
                fs = last_frame_state
                preds = last_team_predictions
                p_info = last_poss_info
                cal_conf = last_cal_conf

                # Draw referees (clean detection-only video; 2D pitch & possession live in the dashboard)
                for ref in fs.referees.values():
                    b = ref.bbox
                    cv2.rectangle(annotated, (b.x1, b.y1), (b.x2, b.y2), (255, 0, 255), 2)
                    cv2.putText(annotated, "REFEREE", (b.x1, max(15, b.y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)

                possessor_id = p_info.player_id if p_info is not None else None
                frame_pitch_players = []
                frame_player_records = []

                for pid, player in fs.players.items():
                    box = player.bbox
                    team_id, team_conf, team_color = preds[pid]
                    if team_id == -1:
                        cv2.rectangle(annotated, (box.x1, box.y1), (box.x2, box.y2), (255, 0, 255), 2)
                        cv2.putText(annotated, "REFEREE", (box.x1, max(15, box.y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
                        continue
                    if p_info is not None and pid == possessor_id:
                        team_id, team_conf, team_color = p_info.team_id, p_info.confidence, p_info.team_color_bgr

                    projected = pitch_calibrator.project_footpoint((box.x1, box.y1, box.x2, box.y2))
                    if projected is not None and not (
                        0.0 <= projected[0] <= pitch_calibrator.config.pitch_length_m
                        and 0.0 <= projected[1] <= pitch_calibrator.config.pitch_width_m
                    ):
                        projected = None

                    px = projected[0] if projected is not None else None
                    py = projected[1] if projected is not None else None
                    if projected is not None and team_id in (0, 1):
                        tid_key = str(pid)
                        if is_processed:
                            prev_xy = smoothed_pitch_pos.get(tid_key)
                            if prev_xy is not None:
                                sx = 0.35 * float(px) + 0.65 * prev_xy[0]
                                sy = 0.35 * float(py) + 0.65 * prev_xy[1]
                            else:
                                sx, sy = float(px), float(py)
                            smoothed_pitch_pos[tid_key] = (sx, sy)
                        else:
                            sx, sy = smoothed_pitch_pos.get(tid_key, (float(px), float(py)))
                        px, py = sx, sy
                        frame_pitch_players.append({
                            "track_id": tid_key,
                            "team_id": int(team_id),
                            "pitch_x": float(px),
                            "pitch_y": float(py),
                            "color": tuple(int(c) for c in team_color),
                        })

                    frame_player_records.append({
                        "track_id": str(pid),
                        "team_id": int(team_id),
                        "pitch_x": px,
                        "pitch_y": py,
                        "calibration_confidence": cal_conf,
                    })

                    if is_processed and projected is not None and team_id in (0, 1):
                        spatial_observations.append(
                            PlayerObservation(
                                frame_index=frame_index,
                                track_id=str(pid),
                                team_id=int(team_id),
                                pitch_x=float(px),
                                pitch_y=float(py),
                                calibration_confidence=cal_conf,
                                role=("goalkeeper" if "goalkeeper" in str(player.class_name).lower() else "player"),
                            )
                        )

                    label = clusterer.team_names[team_id] if 0 <= team_id < len(clusterer.team_names) else f"Team {team_id + 1}"
                    cv2.rectangle(annotated, (box.x1, box.y1), (box.x2, box.y2), team_color, 4 if pid == possessor_id else 2)
                    cv2.putText(annotated, f"{label} {team_conf:.2f}", (box.x1, max(15, box.y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, team_color, 1)

                ball_pitch_record = None
                if fs.ball:
                    bb = fs.ball.bbox
                    cv2.rectangle(annotated, (bb.x1, bb.y1), (bb.x2, bb.y2), (0, 255, 0), 2)
                    cv2.putText(annotated, "BALL", (bb.x1, max(15, bb.y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                    bproj = pitch_calibrator.project_footpoint((bb.x1, bb.y1, bb.x2, bb.y2))
                    if bproj is not None and (
                        0.0 <= bproj[0] <= pitch_calibrator.config.pitch_length_m
                        and 0.0 <= bproj[1] <= pitch_calibrator.config.pitch_width_m
                    ):
                        ball_pitch_record = {"pitch_x": float(bproj[0]), "pitch_y": float(bproj[1])}

                if p_info is not None and p_info.team_id in (0, 1):
                    if is_processed:
                        possession_seconds[p_info.team_id] += frame_interval_seconds
                    pbox = p_info.player_obj.bbox
                    cv2.rectangle(annotated, (pbox.x1, pbox.y1), (pbox.x2, pbox.y2), p_info.team_color_bgr, 4)
                    if fs.ball:
                        cv2.line(annotated, fs.ball.bbox.center, pbox.bottom_center, p_info.team_color_bgr, 2)
                elif is_processed:
                    uncontrolled_seconds += frame_interval_seconds

                if is_processed:
                    spatial_file.write(
                        json.dumps({
                            "frame_index": int(frame_index),
                            "timestamp_s": round(frame_index / max(fps, 1.0), 2),
                            "calibration_confidence": cal_conf,
                            "ball": ball_pitch_record,
                            "players": frame_player_records,
                        }, allow_nan=False) + "\n"
                    )

                writer.write(annotated)

            frame_index += 1

    cap.release()
    writer.release()

    # ------------------------------------------------------------------
    # PHASE 4: H.264 browser transcoding + Member 3 Heatmap & Formations
    # ------------------------------------------------------------------
    _emit(0.86, "Step 4/6: Encoding smooth browser video & pitch heatmap...")
    transcode_to_h264(raw_video_path, annotated_video_path)
    if raw_video_path.is_file() and annotated_video_path.is_file():
        try:
            raw_video_path.unlink()
        except OSError:
            pass

    formations = infer_formations(
        spatial_observations,
        window_size_frames=DEFAULT_FORMATION_WINDOW_FRAMES,
        min_calibration_confidence=pitch_calibrator.config.min_confidence,
        pitch_length_m=pitch_calibrator.config.pitch_length_m,
        pitch_width_m=pitch_calibrator.config.pitch_width_m,
    )
    heatmap = generate_occupancy_heatmap(
        [(o.pitch_x, o.pitch_y) for o in spatial_observations],
        pitch_length_m=pitch_calibrator.config.pitch_length_m,
        pitch_width_m=pitch_calibrator.config.pitch_width_m,
    )
    heatmap_png_path = job_dir / "heatmap.png"
    _render_heatmap_png(heatmap, heatmap_png_path)

    spatial_summary = {
        "formation_results": [r.to_dict() for r in formations],
        "occupancy_heatmap": heatmap.tolist(),
        "calibrated_player_observations": len(spatial_observations),
    }
    (job_dir / "spatial_summary.json").write_text(json.dumps(spatial_summary, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # PHASE 5: Member 4 Event Detection (Passes, Passing Networks, Offside)
    # ------------------------------------------------------------------
    _emit(0.92, "Step 5/6: Detecting passes, passing maps & offside moments...")
    member4_dir = job_dir / "member4"
    member4_dir.mkdir(parents=True, exist_ok=True)
    save_tracking_jsonl(member4_records, member4_dir / "tracking_records.jsonl")

    member4_summary: Dict[str, Any] = {}
    if member4_records:
        try:
            member4_summary = run_member4_analytics(
                records=member4_records,
                output_dir=member4_dir,
                plot_offside_limit=5,
                render_video=False,
            )
        except Exception as err:
            member4_summary = {"error": str(err)}

    # ------------------------------------------------------------------
    # PHASE 6: Member 5 Tactical Intelligence Engine
    # ------------------------------------------------------------------
    _emit(0.96, "Step 6/6: Writing tactical match report...")
    member5_dir = job_dir / "member5"
    member5_summary: Dict[str, Any] = {}
    clip_duration_s = frame_index / max(fps, 1.0)
    try:
        m5_input, audit = read_member4_clip(
            member4_dir,
            period=1,
            team_0_direction=1,
            duration_s=clip_duration_s,
        )
        m5_result = analyze_match(
            m5_input,
            xg_model=models.get("xg_model"),
            xt_model=models.get("xt_model"),
        )
        export_result(m5_result, member5_dir, table_format="json", upstream=audit)
        member5_summary = {
            "report_available": m5_result.report is not None,
            "diagnostics": m5_result.diagnostics,
            "tactical_report_md": (
                (member5_dir / "tactical_report.md").read_text(encoding="utf-8")
                if (member5_dir / "tactical_report.md").is_file()
                else None
            ),
        }
    except Exception as err:
        member5_summary = {"error": str(err), "report_available": False}

    # Build master summary.json for instant reload
    ctrl_total = possession_seconds[0] + possession_seconds[1]
    pct_t1 = round(possession_seconds[0] / ctrl_total * 100.0, 1) if ctrl_total > 0 else 0.0
    pct_t2 = round(possession_seconds[1] / ctrl_total * 100.0, 1) if ctrl_total > 0 else 0.0

    summary = {
        "job_id": job_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "video_name": video_label or input_video_path.name,
        "fps": round(fps, 2),
        "width": width,
        "height": height,
        "total_frames": frame_index,
        "processed_frames": processed_count,
        "process_step": process_step,
        "clip_duration_s": round(clip_duration_s, 2),
        "runtime_s": round(time.time() - t0, 2),
        "teams": {
            "team_a": {"name": clusterer.team_names[0], "bgr": list(t1_bgr), "possession_s": round(possession_seconds[0], 2), "possession_pct": pct_t1},
            "team_b": {"name": clusterer.team_names[1], "bgr": list(t2_bgr), "possession_s": round(possession_seconds[1], 2), "possession_pct": pct_t2},
            "uncontrolled_s": round(uncontrolled_seconds, 2),
        },
        "cv_quality": {
            "ball_coverage_pct": round(ball_detected_frames / max(len(raw_states), 1) * 100.0, 1),
            "calibration_coverage_pct": round(calibrated_frames / max(processed_count, 1) * 100.0, 1),
            "calibrated_observations": len(spatial_observations),
            "formations_detected": len(formations),
        },
        "formations": [r.to_dict() for r in formations],
        "member4_summary": member4_summary,
        "member5_summary": member5_summary,
        "artifacts": {
            "annotated_video": "annotated.mp4",
            "heatmap_png": "heatmap.png",
            "spatial_jsonl": "spatial_records.jsonl",
            "spatial_summary": "spatial_summary.json",
            "member4_dir": "member4",
            "member5_dir": "member5",
        },
    }
    (job_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    _emit(1.0, "Analysis complete!")
    return summary


DEMO_JOBS_DIR = ROOT_DIR / "data" / "demo_job"


def list_jobs() -> List[Dict[str, Any]]:
    """Return all saved job summaries sorted newest first, plus any bundled demo jobs."""
    jobs = []
    seen_ids = set()
    for base_dir in (JOBS_DIR, DEMO_JOBS_DIR):
        if not base_dir.is_dir():
            continue
        for p in sorted(base_dir.iterdir(), reverse=True):
            s_path = p / "summary.json"
            if p.is_dir() and s_path.is_file():
                try:
                    data = json.loads(s_path.read_text(encoding="utf-8"))
                    jid = data.get("job_id", p.name)
                    if jid in seen_ids:
                        continue
                    seen_ids.add(jid)
                    data["_job_dir"] = str(p)
                    jobs.append(data)
                except Exception:
                    continue
    return jobs


def load_job(job_id: str) -> Optional[Dict[str, Any]]:
    """Reload a saved or bundled demo job without rerunning inference."""
    for base_dir in (JOBS_DIR, DEMO_JOBS_DIR):
        job_dir = base_dir / job_id
        s_path = job_dir / "summary.json"
        if s_path.is_file():
            data = json.loads(s_path.read_text(encoding="utf-8"))
            data["_job_dir"] = str(job_dir)
            return data
    return None
