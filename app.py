"""Pitch Vision — Smart Football Match Analysis & Player Insights.

Clean, coach- and fan-friendly Streamlit web application powered by
computer vision, tactical analytics, and player fitness forecasting.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pipeline_runner import (
    ROOT_DIR,
    download_youtube_video,
    get_runtime_config,
    list_jobs,
    load_job,
    load_predictive_bundle,
    load_vision_models,
    predict_match_squads,
    predict_player_fast,
    run_match_job,
)

st.set_page_config(
    page_title="Pitch Vision — Football Match Analysis",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Clean Modern Sports-Broadcast Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container { padding-top: 3.2rem; padding-bottom: 2.5rem; max-width: 1320px; }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    [data-testid="stAppDeployButton"] { display: none; }
    header[data-testid="stHeader"] { background: transparent; }

    .pv-hero {
        background: linear-gradient(120deg, #0F172A 0%, #0D3326 55%, #0F172A 100%);
        border: 1px solid rgba(34, 197, 94, 0.30);
        border-radius: 16px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.4rem;
    }
    .pv-title {
        font-size: 2rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .pv-sub {
        color: #CBD5E1;
        font-size: 0.98rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .pv-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 14px;
        padding: 1.05rem 1.2rem;
        transition: border-color 0.2s ease;
    }
    .pv-card:hover { border-color: rgba(34, 197, 94, 0.45); }
    .pv-label {
        color: #94A3B8;
        font-size: 0.80rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .pv-value {
        color: #F8FAFC;
        font-size: 1.7rem;
        font-weight: 800;
        margin-top: 0.2rem;
    }
    .pv-subval {
        color: #94A3B8;
        font-size: 0.84rem;
        margin-top: 0.15rem;
    }
    .pv-pill-low  { background:#14532D; color:#86EFAC; padding:4px 12px; border-radius:999px; font-weight:700; font-size:0.84rem; }
    .pv-pill-med  { background:#78350F; color:#FDE68A; padding:4px 12px; border-radius:999px; font-weight:700; font-size:0.84rem; }
    .pv-pill-high { background:#7F1D1D; color:#FCA5A5; padding:4px 12px; border-radius:999px; font-weight:700; font-size:0.84rem; }
    .pv-note {
        background: #0F172A;
        border-left: 3px solid #22C55E;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        font-size: 0.82rem;
        color: #CBD5E1;
        line-height: 1.55;
    }
    .pv-section-hint {
        color: #94A3B8;
        font-size: 0.90rem;
        margin-top: -0.4rem;
        margin-bottom: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Human-friendly labels for technical feature names
# ---------------------------------------------------------------------------
FRIENDLY_FACTORS = {
    "days_since_last_injury": "Days since last injury",
    "prior_injuries_count": "Past injuries on record",
    "prior_days_missed_total": "Total days missed previously",
    "prior_matches_played": "Matches played (experience)",
    "mins_last_28d": "Minutes played (last 28 days)",
    "mins_last_14d": "Minutes played (last 14 days)",
    "mins_last_7d": "Minutes played (last 7 days)",
    "matches_last_28d": "Matches played (last 28 days)",
    "matches_last_14d": "Matches played (last 14 days)",
    "days_since_last_match": "Rest days since last match",
    "acwr_7_28": "Recent workload spike",
    "age_at_match": "Player age",
    "height_in_cm": "Player height (cm)",
    "is_home": "Playing at home",
    "hist_avg_minutes_played": "Typical minutes per game",
    "hist_avg_goal_contributions": "Career goals + assists / game",
    "roll3_mean_minutes_played": "Avg minutes (last 3 games)",
    "roll5_mean_minutes_played": "Avg minutes (last 5 games)",
    "roll10_mean_minutes_played": "Avg minutes (last 10 games)",
    "roll5_mean_goal_contributions": "Recent form (last 5 games)",
    "roll10_mean_goal_contributions": "Recent form (last 10 games)",
    "roll5_mean_yellow_cards": "Yellow cards (last 5 games)",
    "own_position": "Team league standing",
    "opponent_position": "Opponent league standing",
    "position_diff": "Matchup difficulty",
}


def _human_factor_name(raw: str) -> str:
    if raw in FRIENDLY_FACTORS:
        return FRIENDLY_FACTORS[raw]
    if raw.startswith("pos_"):
        return f"Position: {raw.replace('pos_', '')}"
    return raw.replace("_", " ").capitalize()


# ---------------------------------------------------------------------------
# Cached Loaders (loaded once at startup)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Starting Pitch Vision engine...")
def get_cached_vision_models() -> Dict[str, Any]:
    return load_vision_models()


@st.cache_resource(show_spinner="Loading player database...")
def get_cached_predictive_bundle() -> Dict[str, Any]:
    return load_predictive_bundle()


def _bgr_to_hex(bgr: list[int]) -> str:
    b, g, r = [int(max(0, min(255, v))) for v in bgr]
    return f"#{r:02x}{g:02x}{b:02x}"


def _kpi(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="pv-card">
            <div class="pv-label">{label}</div>
            <div class="pv-value">{value}</div>
            <div class="pv-subval">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_possession_bar(teams: Dict[str, Any]) -> go.Figure:
    ta, tb = teams["team_a"], teams["team_b"]
    c1 = _bgr_to_hex(ta.get("bgr", [235, 235, 235]))
    c2 = _bgr_to_hex(tb.get("bgr", [80, 80, 95]))
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=["Possession"],
            x=[ta["possession_pct"]],
            name=f"{ta['name']} ({ta['possession_pct']:.1f}%)",
            orientation="h",
            marker=dict(color=c1, line=dict(color="#334155", width=1)),
            text=f"{ta['name']}  {ta['possession_pct']:.1f}%",
            textposition="inside",
            insidetextanchor="middle",
        )
    )
    fig.add_trace(
        go.Bar(
            y=["Possession"],
            x=[tb["possession_pct"]],
            name=f"{tb['name']} ({tb['possession_pct']:.1f}%)",
            orientation="h",
            marker=dict(color=c2, line=dict(color="#334155", width=1)),
            text=f"{tb['name']}  {tb['possession_pct']:.1f}%",
            textposition="inside",
            insidetextanchor="middle",
        )
    )
    fig.update_layout(
        barmode="stack",
        height=96,
        margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(range=[0, 100], showticklabels=False, showgrid=False),
        yaxis=dict(showticklabels=False, showgrid=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, x=0, font=dict(color="#E2E8F0")),
    )
    return fig


def _pitch_shapes(L: float = 120.0, W: float = 70.0) -> list[dict]:
    """Return crisp Plotly vector pitch markings (120 x 70m)."""
    lc = dict(color="rgba(226,232,240,0.85)", width=1.6)
    pb_l, pb_w = 20.15, 41.0
    gb_l, gb_w = 5.5, 18.32
    y_pb0, y_pb1 = (W - pb_w) / 2, (W + pb_w) / 2
    y_gb0, y_gb1 = (W - gb_w) / 2, (W + gb_w) / 2
    r = 9.15
    return [
        dict(type="rect", x0=0, y0=0, x1=L, y1=W, line=lc),
        dict(type="line", x0=L / 2, y0=0, x1=L / 2, y1=W, line=lc),
        dict(type="circle", x0=L / 2 - r, y0=W / 2 - r, x1=L / 2 + r, y1=W / 2 + r, line=lc),
        dict(type="rect", x0=0, y0=y_pb0, x1=pb_l, y1=y_pb1, line=lc),
        dict(type="rect", x0=L - pb_l, y0=y_pb0, x1=L, y1=y_pb1, line=lc),
        dict(type="rect", x0=0, y0=y_gb0, x1=gb_l, y1=y_gb1, line=lc),
        dict(type="rect", x0=L - gb_l, y0=y_gb0, x1=L, y1=y_gb1, line=lc),
    ]


def _render_interactive_2d_pitch(
    spatial_records: list[Dict[str, Any]],
    teams: Dict[str, Any],
    fps: float = 30.0,
) -> Optional[go.Figure]:
    """Build an interactive animated Plotly 2D Tactical Pitch Radar with Play/Pause + scrubber."""
    valid_rows = [
        r for r in spatial_records
        if any(p.get("pitch_x") is not None for p in r.get("players", []))
    ]
    if not valid_rows:
        return None

    ta, tb = teams["team_a"], teams["team_b"]
    c1 = _bgr_to_hex(ta.get("bgr", [235, 235, 235]))
    c2 = _bgr_to_hex(tb.get("bgr", [80, 80, 95]))

    def _extract_xy(row: Dict[str, Any]):
        ax, ay, atxt = [], [], []
        bx, by, btxt = [], [], []
        for p in row.get("players", []):
            if p.get("pitch_x") is None or p.get("pitch_y") is None:
                continue
            tid = p.get("team_id")
            if tid == 0:
                ax.append(p["pitch_x"]); ay.append(p["pitch_y"]); atxt.append(f"{ta['name']} #{p.get('track_id','')}")
            elif tid == 1:
                bx.append(p["pitch_x"]); by.append(p["pitch_y"]); btxt.append(f"{tb['name']} #{p.get('track_id','')}")
        ball = row.get("ball")
        ball_x = [ball["pitch_x"]] if isinstance(ball, dict) and ball.get("pitch_x") is not None else []
        ball_y = [ball["pitch_y"]] if isinstance(ball, dict) and ball.get("pitch_y") is not None else []
        return ax, ay, atxt, bx, by, btxt, ball_x, ball_y

    ax0, ay0, atxt0, bx0, by0, btxt0, ballx0, bally0 = _extract_xy(valid_rows[0])
    fig = go.Figure(
        data=[
            go.Scatter(
                x=ax0, y=ay0, mode="markers", name=ta["name"], text=atxt0, hoverinfo="text",
                marker=dict(size=12, color=c1, line=dict(color="#0F172A", width=1.6)),
            ),
            go.Scatter(
                x=bx0, y=by0, mode="markers", name=tb["name"], text=btxt0, hoverinfo="text",
                marker=dict(size=12, color=c2, line=dict(color="#F8FAFC", width=1.4)),
            ),
            go.Scatter(
                x=ballx0, y=bally0, mode="markers", name="Ball", text=["Ball"], hoverinfo="text",
                marker=dict(size=10, color="#22C55E", line=dict(color="#FFFFFF", width=1.8)),
            ),
        ]
    )

    frames = []
    slider_steps = []
    for row in valid_rows:
        fi = int(row.get("frame_index", 0))
        ts = row.get("timestamp_s", round(fi / max(fps, 1.0), 1))
        label = f"{ts:.1f}s"
        ax, ay, atxt, bx, by, btxt, ballx, bally = _extract_xy(row)
        frames.append(
            go.Frame(
                name=label,
                data=[
                    go.Scatter(x=ax, y=ay, text=atxt),
                    go.Scatter(x=bx, y=by, text=btxt),
                    go.Scatter(x=ballx, y=bally, text=["Ball"] if ballx else []),
                ],
            )
        )
        slider_steps.append(
            dict(
                method="animate",
                label=label,
                args=[[label], dict(mode="immediate", frame=dict(duration=120, redraw=False), transition=dict(duration=0))],
            )
        )

    fig.frames = frames
    fig.update_layout(
        shapes=_pitch_shapes(120.0, 70.0),
        height=405,
        margin=dict(l=10, r=10, t=34, b=10),
        paper_bgcolor="#0B1120",
        plot_bgcolor="#14452F",
        xaxis=dict(range=[-3, 123], showgrid=False, zeroline=False, showticklabels=False, fixedrange=True),
        yaxis=dict(range=[73, -3], showgrid=False, zeroline=False, showticklabels=False, scaleanchor="x", scaleratio=1, fixedrange=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color="#F8FAFC")),
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.0,
                y=-0.04,
                showactive=False,
                bgcolor="#1F2937",
                font=dict(color="#F8FAFC", size=11),
                buttons=[
                    dict(label="▶ Play", method="animate", args=[None, dict(fromcurrent=True, frame=dict(duration=140, redraw=False), transition=dict(duration=0))]),
                    dict(label="⏸ Pause", method="animate", args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False), transition=dict(duration=0))]),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                x=0.22,
                y=-0.02,
                len=0.78,
                currentvalue=dict(prefix="Time: ", font=dict(color="#CBD5E1", size=11)),
                font=dict(color="#94A3B8", size=10),
                steps=slider_steps,
            )
        ],
    )
    return fig


def _render_fitness_drivers(factors: list[Dict[str, Any]]) -> go.Figure:
    df_f = pd.DataFrame(factors).iloc[::-1]
    vals = df_f["shap_impact"].astype(float).tolist()
    colors = ["#EF4444" if v > 0 else "#22C55E" for v in vals]
    labels = [f"{_human_factor_name(r['feature'])} ({r['value']})" for _, r in df_f.iterrows()]
    directions = ["Increases risk" if v > 0 else "Lowers risk" for v in vals]
    max_pos = max([v for v in vals if v > 0], default=0.05)
    min_neg = min([v for v in vals if v < 0], default=-0.05)
    pad = max(max_pos, abs(min_neg), 0.05) * 0.45
    fig = go.Figure(
        go.Bar(
            y=labels,
            x=vals,
            orientation="h",
            marker_color=colors,
            text=directions,
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title=dict(text="What Drives This Player's Fitness Risk?", font=dict(color="#F8FAFC", size=15)),
        height=320,
        margin=dict(l=16, r=24, t=44, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#111827",
        xaxis=dict(
            title="← Safer / Protective   |   Higher Risk →",
            color="#94A3B8",
            gridcolor="#1F2937",
            zerolinecolor="#64748B",
            showticklabels=False,
            range=[min_neg - pad, max_pos + pad],
        ),
        yaxis=dict(color="#F1F5F9"),
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar — Clean Navigation, History & Notes
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚽ Pitch Vision")
    st.caption("Smart Football Match Analysis & Player Insights")

    runtime_cfg = get_runtime_config()
    vision_available = runtime_cfg["detector_model_path"].is_file()
    if vision_available:
        st.success("● System Ready")
    else:
        st.warning("● Viewing Saved Results (Model weights unavailable)")

    pred_bundle = get_cached_predictive_bundle()

    st.divider()
    st.markdown("### 📂 Saved Matches")
    saved_jobs = list_jobs()
    pending_id = st.session_state.pop("pending_job_id", None)
    if pending_id:
        st.session_state["active_job_id"] = pending_id

    if saved_jobs:
        job_labels = {
            j["job_id"]: f"{j['video_name']} ({j['created_at'][5:16]})"
            for j in saved_jobs
        }
        job_ids = list(job_labels.keys())
        if st.session_state.get("active_job_id") not in job_ids:
            st.session_state["active_job_id"] = job_ids[0]
        st.selectbox(
            "Switch between analyzed clips instantly:",
            options=job_ids,
            key="active_job_id",
            format_func=lambda jid: job_labels[jid],
        )
    else:
        st.info("No matches analyzed yet. Try the sample match or upload your own clip.")

    with st.expander("⚙️ Speed & Quality Options", expanded=False):
        speed_preset = st.radio(
            "Clip Length to Analyze",
            options=["Quick Preview (2 sec)", "Short Clip (4 sec)", "Extended (10 sec)", "Full Match Video"],
            index=0,
        )
        preset_frames = {
            "Quick Preview (2 sec)": 60,
            "Short Clip (4 sec)": 120,
            "Extended (10 sec)": 300,
            "Full Match Video": None,
        }[speed_preset]
        detail_mode = st.select_slider(
            "Tracking Smoothness",
            options=["Fast", "Balanced", "Ultra Smooth"],
            value="Balanced",
        )
        process_step = {"Fast": 5, "Balanced": 3, "Ultra Smooth": 1}[detail_mode]
        enable_pitch = st.checkbox("Include 2D Pitch Radar & Heatmap", value=True)

    st.divider()
    st.markdown("### ℹ️ Good to Know")
    st.markdown(
        """
        <div class="pv-note">
        • <b>Offside checks</b> are visual estimates and <b>not</b> official VAR decisions.<br>
        • <b>Injury risk scores</b> are workload indicators and <b>not</b> medical advice.<br>
        • <b>Player numbers on video</b> are automatic tracking IDs rather than verified player identities.<br>
        • <b>Team formations</b> reflect tactical trends over time rather than a single frozen moment.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Hero Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="pv-hero">
        <p class="pv-title">⚽ Pitch Vision</p>
        <p class="pv-sub">
            Upload any match clip to automatically track players, possession, pitch movement, passing networks,
            tactical reports, and player fitness insights — all in one place.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Main Navigation Tabs (Plain Football Language)
# ---------------------------------------------------------------------------
tab_match, tab_passes, tab_report, tab_players = st.tabs(
    [
        "🎬 Match Overview",
        "🎯 Passing & Offside",
        "📋 Tactical Report",
        "⭐ Player Outlook & Fitness",
    ]
)

active_job: Optional[Dict[str, Any]] = (
    load_job(st.session_state["active_job_id"])
    if st.session_state.get("active_job_id")
    else None
)

# ===========================================================================
# TAB 1: Match Overview (Upload / YouTube / Sample + Video + 2D Pitch)
# ===========================================================================
with tab_match:
    source_mode = st.radio(
        "Choose video source:",
        options=["📁 Upload Video File", "▶️ YouTube Link", "⚡ Sample Match (RMA vs BAR)"],
        horizontal=True,
        label_visibility="collapsed",
    )

    uploaded = None
    run_upload_btn = False
    run_demo_btn = False
    run_yt_btn = False
    yt_url = ""
    yt_start = None
    yt_end = None
    demo_clip_path = ROOT_DIR / "Test Data" / "test_video.mp4"

    if source_mode == "📁 Upload Video File":
        uploaded = st.file_uploader(
            "Upload a match video clip (MP4, MOV, or AVI)",
            type=["mp4", "mov", "avi", "mkv"],
        )
        if uploaded is not None:
            size_mb = uploaded.size / (1024 * 1024)
            up_left, up_right = st.columns([2.2, 1.0])
            with up_left:
                st.success(f"Uploaded **{uploaded.name}** ({size_mb:.1f} MB) — click to start analysis.")
            with up_right:
                run_upload_btn = st.button(
                    f"🚀 Start Analysis",
                    type="primary",
                    width="stretch",
                    disabled=(not vision_available),
                )
            with st.expander("👁️ Preview uploaded video before analysis", expanded=False):
                st.video(uploaded)

    elif source_mode == "▶️ YouTube Link":
        yt_url = st.text_input(
            "Paste YouTube match or highlight URL:",
            placeholder="https://www.youtube.com/watch?v=...",
        )
        yt_col1, yt_col2, yt_col3 = st.columns([1.4, 1.0, 1.0])
        with yt_col1:
            yt_mode = st.radio(
                "What to download:",
                options=["Specific Scene (Start → End)", "Full YouTube Video"],
                horizontal=True,
            )
        if yt_mode == "Specific Scene (Start → End)":
            with yt_col2:
                yt_start = st.text_input("Start Time (MM:SS or HH:MM:SS)", value="00:00:10")
            with yt_col3:
                yt_end = st.text_input("End Time (MM:SS or HH:MM:SS)", value="00:00:25")
        run_yt_btn = st.button(
            "▶ Download & Analyze from YouTube",
            type="primary",
            disabled=(not vision_available or not yt_url.strip()),
        )

    else:
        s_left, s_right = st.columns([2.4, 1.2])
        with s_left:
            st.info("Built-in sample clip: **Real Madrid vs Barcelona** broadcast footage (720p).")
        with s_right:
            run_demo_btn = st.button(
                "▶ Analyze Sample Match",
                width="stretch",
                type="primary",
                disabled=(not vision_available or not demo_clip_path.is_file()),
            )

    if (run_upload_btn or run_demo_btn or run_yt_btn) and vision_available:
        progress_bar = st.progress(0.0)
        with st.status("Loading AI models & analyzing match video...", expanded=True) as status_box:
            def _on_progress(frac: float, msg: str) -> None:
                progress_bar.progress(min(max(frac, 0.0), 1.0))
                status_box.update(label=f"{int(frac * 100)}% — {msg}")

            try:
                _on_progress(0.01, "Loading detection & pitch calibration models...")
                vision_models = get_cached_vision_models()
                if run_upload_btn and uploaded is not None:
                    uploaded.seek(0)
                    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix or ".mp4") as tmp:
                        tmp.write(uploaded.read())
                        tmp_path = Path(tmp.name)
                    result_summary = run_match_job(
                        tmp_path,
                        vision_models,
                        video_label=uploaded.name,
                        process_step=process_step,
                        max_frames=preset_frames,
                        enable_pitch_calibration=enable_pitch,
                        progress_cb=_on_progress,
                    )
                    tmp_path.unlink(missing_ok=True)
                elif run_yt_btn and yt_url.strip():
                    _on_progress(0.02, "Downloading clip from YouTube...")
                    tmp_yt = Path(tempfile.gettempdir()) / f"pv_yt_{pd.Timestamp.now().value}.mp4"
                    yt_file, yt_label = download_youtube_video(
                        yt_url,
                        tmp_yt,
                        start_time=yt_start,
                        end_time=yt_end,
                    )
                    result_summary = run_match_job(
                        yt_file,
                        vision_models,
                        video_label=yt_label,
                        process_step=process_step,
                        max_frames=preset_frames,
                        enable_pitch_calibration=enable_pitch,
                        progress_cb=_on_progress,
                    )
                    yt_file.unlink(missing_ok=True)
                else:
                    result_summary = run_match_job(
                        demo_clip_path,
                        vision_models,
                        video_label="Real Madrid vs Barcelona (Demo)",
                        process_step=process_step,
                        max_frames=preset_frames,
                        enable_pitch_calibration=enable_pitch,
                        progress_cb=_on_progress,
                    )
                st.session_state["pending_job_id"] = result_summary["job_id"]
                status_box.update(label="✅ Match analysis ready!", state="complete")
                st.rerun()
            except Exception as exc:
                status_box.update(label="Something went wrong while analyzing the video.", state="error")
                st.exception(exc)

    if active_job is None:
        st.info("Upload a match clip above or click **▶ Try Sample Match** to see Pitch Vision in action.")
    else:
        job_dir = Path(active_job["_job_dir"])
        teams = active_job["teams"]
        cvq = active_job["cv_quality"]

        st.markdown(f"### {active_job['video_name']}")
        st.markdown(
            f"<p class='pv-section-hint'>Analyzed {active_job['clip_duration_s']} seconds of play • Saved on {active_job['created_at'][:16].replace('T', ' ')}</p>",
            unsafe_allow_html=True,
        )

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            _kpi(f"{teams['team_a']['name']} Possession", f"{teams['team_a']['possession_pct']:.1f}%", f"{teams['team_a']['possession_s']}s with the ball")
        with k2:
            _kpi(f"{teams['team_b']['name']} Possession", f"{teams['team_b']['possession_pct']:.1f}%", f"{teams['team_b']['possession_s']}s with the ball")
        with k3:
            _kpi("Ball Tracked", f"{cvq['ball_coverage_pct']:.0f}%", "Visible throughout clip")
        with k4:
            _kpi("2D Pitch Mapped", f"{cvq['calibration_coverage_pct']:.0f}%", f"{cvq['formations_detected']} team shape windows")

        st.plotly_chart(_render_possession_bar(teams), width="stretch")

        v_col, p_col = st.columns([1.3, 1.1])
        with v_col:
            st.markdown("#### 🎥 Analyzed Match Video")
            st.markdown("<p class='pv-section-hint'>Clean match footage showing detected players, referees & ball only</p>", unsafe_allow_html=True)
            vid_path = job_dir / active_job["artifacts"]["annotated_video"]
            if vid_path.is_file():
                st.video(str(vid_path))
            else:
                st.warning("Video file not found.")
        with p_col:
            st.markdown("#### 🟢 Interactive 2D Tactical Pitch")
            st.markdown("<p class='pv-section-hint'>Press Play or scrub the timeline to follow player & ball positions on the pitch</p>", unsafe_allow_html=True)
            spatial_path = job_dir / active_job["artifacts"]["spatial_jsonl"]
            if spatial_path.is_file():
                spatial_rows = [json.loads(line) for line in spatial_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                radar_fig = _render_interactive_2d_pitch(spatial_rows, teams, fps=float(active_job.get("fps", 30.0)))
                if radar_fig is not None:
                    st.plotly_chart(radar_fig, width="stretch")
                else:
                    st.info("2D pitch positions were not calibrated for this clip.")
            else:
                st.info("2D pitch data unavailable for this clip.")

        hm_col, fm_col = st.columns([1.1, 1.0])
        with hm_col:
            st.markdown("#### 🗺️ Where Players Spent Time (Heatmap)")
            st.markdown("<p class='pv-section-hint'>Warmer zones show the busiest areas on the pitch</p>", unsafe_allow_html=True)
            hm_path = job_dir / active_job["artifacts"]["heatmap_png"]
            if hm_path.is_file():
                st.image(str(hm_path), width="stretch")
            else:
                st.info("Pitch heatmap is not available for this clip.")
        with fm_col:
            st.markdown("#### 📐 Team Shapes Observed Over Time")
            st.markdown("<p class='pv-section-hint'>Estimated tactical shapes across match windows</p>", unsafe_allow_html=True)
            if active_job.get("formations"):
                form_rows = [
                    {
                        "Team": f"Team {f['team_id'] + 1}",
                        "Clip Window": f"Frames {f['window_start_frame']}–{f['window_end_frame']}",
                        "Observed Shape": f["formation"],
                        "Players Visible": f["player_count"],
                    }
                    for f in active_job["formations"]
                ]
                st.dataframe(pd.DataFrame(form_rows), width="stretch", hide_index=True)
            else:
                st.info("Analyze a longer clip to detect windowed team shapes.")

# ===========================================================================
# TAB 2: Passing & Offside
# ===========================================================================
with tab_passes:
    if active_job is None:
        st.info("Analyze or select a match in **Match Overview** first to inspect passing and offside events.")
    else:
        job_dir = Path(active_job["_job_dir"])
        m4_dir = job_dir / "member4"

        passes_path = m4_dir / "pass_events.json"
        offside_path = m4_dir / "offside_events.json"
        passes_data = json.loads(passes_path.read_text(encoding="utf-8")) if passes_path.is_file() else []
        offside_data = json.loads(offside_path.read_text(encoding="utf-8")) if offside_path.is_file() else []

        completed = sum(1 for p in passes_data if p.get("outcome") == "completed")
        flagged = sum(1 for o in offside_data if str(o.get("decision", "")).lower() == "offside")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            _kpi("Passes Detected", str(len(passes_data)), "Detected in clip")
        with c2:
            _kpi("Completed Passes", str(completed), f"{(completed / max(len(passes_data), 1) * 100):.0f}% completion")
        with c3:
            _kpi("Offside Moments Checked", str(len(offside_data)), "At pass release")
        with c4:
            _kpi("Potential Offsides", str(flagged), "Visual estimate only")

        st.markdown("#### 🕸️ Passing Connections Map")
        st.markdown("<p class='pv-section-hint'>Shows average player positions and who passed to whom</p>", unsafe_allow_html=True)
        net_imgs = sorted(m4_dir.glob("passing_network_team_*.png"))
        if net_imgs:
            cols = st.columns(max(1, len(net_imgs)))
            for col, img in zip(cols, net_imgs):
                with col:
                    team_lbl = "Team A Passing Map" if "team_0" in img.name else "Team B Passing Map"
                    st.image(str(img), caption=team_lbl, width="stretch")
        else:
            st.info("Analyze a longer clip (4+ seconds) to build full passing connection maps.")

        p_col, o_col = st.columns(2)
        with p_col:
            st.markdown("#### 📋 Pass Log")
            if passes_data:
                clean_passes = [
                    {
                        "Team": f"Team {int(p.get('team_id', 0)) + 1}",
                        "Passer ID": f"#{p.get('actor_track_id', '-')}",
                        "Receiver ID": f"#{p.get('receiver_track_id', '-')}",
                        "Outcome": str(p.get("outcome", "-")).capitalize(),
                        "Type": str(p.get("pass_length_class", "-")).capitalize(),
                        "Distance (m)": round(float(p["distance_m"]), 1) if p.get("distance_m") is not None else "-",
                    }
                    for p in passes_data
                ]
                st.dataframe(pd.DataFrame(clean_passes), width="stretch", hide_index=True)
            else:
                st.caption("No passes recorded in this short clip.")
        with o_col:
            st.markdown("#### 🚩 Offside Checks")
            if offside_data:
                clean_off = [
                    {
                        "Team": f"Team {int(o.get('team_id', 0)) + 1}",
                        "Estimate": str(o.get("decision", "-")).replace("_", " ").title(),
                        "Notes": str(o.get("uncertainty_reason") or "Clear release angle"),
                    }
                    for o in offside_data
                ]
                st.dataframe(pd.DataFrame(clean_off), width="stretch", hide_index=True)
            else:
                st.caption("No offside moments checked in this clip.")

        off_imgs = sorted(m4_dir.glob("*offside*.png"))
        if off_imgs:
            st.markdown("#### 📐 Offside Snapshot")
            st.markdown("<p class='pv-section-hint'>Yellow dashed line shows the estimated last-defender line; shaded band indicates camera uncertainty</p>", unsafe_allow_html=True)
            oc = st.columns(min(2, len(off_imgs)))
            for idx_i, img in enumerate(off_imgs[:2]):
                with oc[idx_i]:
                    st.image(str(img), width="stretch")

# ===========================================================================
# TAB 3: Tactical Report
# ===========================================================================
with tab_report:
    if active_job is None:
        st.info("Analyze or select a match in **Match Overview** first to read the tactical report.")
    else:
        m5_sum = active_job.get("member5_summary") or {}

        st.markdown("### 📝 Automated Match Tactical Summary")
        st.markdown("<p class='pv-section-hint'>Plain-language observations grounded directly in tracked movement and events</p>", unsafe_allow_html=True)

        report_md = m5_sum.get("tactical_report_md")
        if report_md:
            st.markdown(report_md)
        else:
            st.info("This clip is short, so only partial-pitch observations were available. Analyze a longer segment for a fuller tactical summary.")

# ===========================================================================
# TAB 4: Match Squad Outlook & Player Fitness Risk
# ===========================================================================
with tab_players:
    st.markdown("### ⭐ Match Squad Outlook & 30-Day Fitness Risk")
    st.markdown(
        "<p class='pv-section-hint'>Pick the two teams playing in your uploaded match to see expected top performers and injury-risk watchlist for that match.</p>",
        unsafe_allow_html=True,
    )

    if not pred_bundle.get("available"):
        st.warning("Player history tables are not loaded on this machine yet.")
    else:
        latest_perf_df: pd.DataFrame = pred_bundle["latest_perf"]
        recent_clubs = (
            latest_perf_df[pd.to_datetime(latest_perf_df["date"]) >= pd.Timestamp("2024-07-01")]["club_name"]
            .value_counts()
        )
        all_clubs = sorted(recent_clubs[recent_clubs >= 5].index.tolist())
        if not all_clubs:
            all_clubs = sorted(latest_perf_df["club_name"].dropna().unique().tolist())

        def _find_club(preferred: str, fallback_idx: int) -> int:
            for i, c in enumerate(all_clubs):
                if preferred.lower() in c.lower():
                    return i
            return min(fallback_idx, max(0, len(all_clubs) - 1))

        tc1, tc2 = st.columns(2)
        with tc1:
            club_a = st.selectbox("Match Team A:", options=all_clubs, index=_find_club("Real Madrid", 0))
        with tc2:
            club_b = st.selectbox("Match Team B:", options=all_clubs, index=_find_club("FC Barcelona", 1))

        squad_df = predict_match_squads(club_a, club_b, pred_bundle)
        if not squad_df.empty:
            sq1, sq2 = st.columns(2)
            with sq1:
                st.markdown(f"#### 🔥 Top Players to Watch ({club_a} vs {club_b})")
                top_perf = squad_df.sort_values("Expected G+A", ascending=False).head(8)
                st.dataframe(
                    top_perf[["Player", "Club", "Position", "Expected G+A", "Expected Mins"]],
                    width="stretch",
                    hide_index=True,
                )
            with sq2:
                st.markdown(f"#### 🚨 30-Day Injury Risk Watchlist")
                top_risk = squad_df.sort_values("30d Injury Risk %", ascending=False).head(8)
                st.dataframe(
                    top_risk[["Player", "Club", "28d Mins", "30d Injury Risk %", "Risk Level"]],
                    width="stretch",
                    hide_index=True,
                )

        st.divider()
        st.markdown("#### 🔎 Individual Player Deep-Dive")

        if not squad_df.empty:
            player_choices = squad_df["Player"].tolist()
        else:
            player_choices = sorted(latest_perf_df["player_name"].dropna().unique().tolist())

        selected_player = st.selectbox(
            f"Select a player from {club_a} or {club_b} to inspect their forecast & fitness risk drivers:",
            options=player_choices,
            index=0,
        )

        try:
            pred = predict_player_fast(selected_player, pred_bundle)
            pf = pred["performance_forecast"]
            ir = pred["injury_risk_30d"]
            lvl = ir["risk_level"]
            pill_cls = "pv-pill-high" if lvl == "High" else ("pv-pill-med" if lvl == "Medium" else "pv-pill-low")
            risk_text = f"{lvl.upper()} RISK ({ir['probability'] * 100:.1f}%)"

            st.markdown(
                f"### {pred['player_name']} &nbsp; "
                f"<span style='color:#94A3B8;font-size:0.98rem;font-weight:500;'>"
                f"{pred.get('club_name', '')} • {pred['position']} • Latest match: {pred['as_of_date']}</span> &nbsp; "
                f"<span class='{pill_cls}'>{risk_text}</span>",
                unsafe_allow_html=True,
            )

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                _kpi(
                    "Expected Goals + Assists",
                    f"{pf['predicted_goal_contributions']:.2f}",
                    f"Career average: {pf['hist_avg_goal_contributions']:.2f} per game",
                )
            with m2:
                _kpi(
                    "Expected Playing Time",
                    f"{pf['predicted_minutes']:.0f} min",
                    f"Career average: {pf['hist_avg_minutes']:.0f} min",
                )
            with m3:
                _kpi(
                    "30-Day Injury Risk",
                    f"{ir['probability'] * 100:.1f}%",
                    f"Workload level: {lvl}",
                )
            with m4:
                _kpi(
                    "Last 28 Days Workload",
                    f"{pred['mins_last_28d']:.0f} min",
                    f"{pred['days_since_last_match']:.0f} days rest since last match",
                )

            c_chart, c_explain = st.columns([1.55, 1.0])
            with c_chart:
                st.plotly_chart(_render_fitness_drivers(ir["top_shap_factors"]), width="stretch")
            with c_explain:
                st.markdown("##### Key Factors Explained")
                clean_factors = [
                    {
                        "Factor": _human_factor_name(f["feature"]),
                        "Player Stat": f["value"],
                        "Effect": "🔴 Raises risk" if f["shap_impact"] > 0 else "🟢 Lowers risk",
                    }
                    for f in ir["top_shap_factors"]
                ]
                st.dataframe(pd.DataFrame(clean_factors), width="stretch", hide_index=True)
                st.caption(
                    "Note: Injury risk is estimated from match workload and public injury history — "
                    "not a medical diagnosis."
                )
        except Exception as err:
            st.error(f"Could not generate player outlook: {err}")

# ---------------------------------------------------------------------------
# Clean Footer
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "Pitch Vision • Smart Football Analytics | Offside checks are visual estimates (not VAR); "
    "injury risk scores are workload indicators (not medical advice); video IDs are not verified player identities; "
    "team formations reflect tactical trends over time."
)
