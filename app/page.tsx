"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  CheckCircle2,
  Database,
  Flag,
  Network,
  Plus,
  RefreshCw,
  Scissors,
  Trash2,
} from "lucide-react";
import AnalyzeModal from "@/components/AnalyzeModal";
import OffsidePitchDiagram from "@/components/OffsidePitchDiagram";
import PassingNetworkPitch from "@/components/PassingNetworkPitch";
import type { MatchDetailResponse, MatchRecord } from "@/types/football";

type TabId = "overview" | "passes" | "offside" | "evaluation";

export default function DashboardPage() {
  const [matches, setMatches] = useState<MatchRecord[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<MatchDetailResponse | null>(null);
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const [outcomeFilter, setOutcomeFilter] = useState<string>("all");
  const [progressiveOnly, setProgressiveOnly] = useState<boolean>(false);
  const [loadingList, setLoadingList] = useState(true);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [showAnalyze, setShowAnalyze] = useState(false);
  const [apiError, setApiError] = useState<string | null>(null);

  const loadMatches = useCallback(async (preferredId?: string) => {
    setLoadingList(true);
    setApiError(null);
    try {
      const res = await fetch("/api/matches", { cache: "no-store" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to load matches.");
      const list: MatchRecord[] = data.matches || [];
      setMatches(list);
      const nextId =
        preferredId && list.some((m) => m.id === preferredId)
          ? preferredId
          : list[0]?.id ?? null;
      setSelectedId(nextId);
    } catch (err) {
      setApiError(err instanceof Error ? err.message : "Unable to reach backend API.");
    } finally {
      setLoadingList(false);
    }
  }, []);

  const loadDetail = useCallback(async (matchId: string) => {
    setLoadingDetail(true);
    setApiError(null);
    try {
      const res = await fetch(`/api/matches/${encodeURIComponent(matchId)}`, {
        cache: "no-store",
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to load match analytics.");
      setDetail(data as MatchDetailResponse);
    } catch (err) {
      setApiError(err instanceof Error ? err.message : "Failed to load match details.");
    } finally {
      setLoadingDetail(false);
    }
  }, []);

  useEffect(() => {
    loadMatches();
  }, [loadMatches]);

  useEffect(() => {
    if (selectedId) {
      loadDetail(selectedId);
    } else {
      setDetail(null);
    }
  }, [selectedId, loadDetail]);

  const handleDelete = async (matchId: string) => {
    if (!confirm("Delete this match and its analytics from Supabase?")) return;
    await fetch(`/api/matches/${encodeURIComponent(matchId)}`, { method: "DELETE" });
    await loadMatches();
  };

  const filteredPasses = (detail?.pass_events || []).filter((p) => {
    if (outcomeFilter !== "all" && p.outcome !== outcomeFilter) return false;
    if (progressiveOnly && !p.is_progressive) return false;
    return true;
  });

  const summary = detail?.match.summary;

  return (
    <div className="min-h-screen bg-[#070b14] text-slate-100">
      {/* Top Navbar */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#070b14]/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-emerald-500 to-teal-700 font-bold text-white shadow-lg shadow-emerald-900/40">
              FQ
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-white">
                  FootballIQ · Pitch-Vision
                </h1>
                <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-semibold uppercase text-emerald-300">
                  Member 4 Analytics
                </span>
              </div>
              <p className="text-xs text-slate-400">
                DEPI Graduation Project · Vercel Next.js + FastAPI + Supabase PostgreSQL
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <span className="hidden items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900 px-3 py-1.5 text-xs text-emerald-300 sm:inline-flex">
              <Database className="h-3.5 w-3.5" />
              Supabase Connected
            </span>
            <button
              onClick={() => loadMatches(selectedId ?? undefined)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Refresh
            </button>
            <button
              onClick={() => setShowAnalyze(true)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white shadow-md shadow-emerald-900/40 hover:bg-emerald-500"
            >
              <Plus className="h-4 w-4" />
              New Analysis
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {apiError && (
          <div className="mb-6 rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-200">
            {apiError}
          </div>
        )}

        {/* Match Selector Strip */}
        <section className="mb-6">
          <div className="mb-2 flex items-center justify-between">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Stored Matches in Supabase ({matches.length})
            </h2>
          </div>

          {loadingList ? (
            <div className="h-20 animate-pulse rounded-2xl border border-slate-800 bg-slate-900/50" />
          ) : matches.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-slate-700 bg-slate-900/40 p-8 text-center">
              <p className="text-sm text-slate-300">No matches stored yet.</p>
              <button
                onClick={() => setShowAnalyze(true)}
                className="mt-3 rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
              >
                Run Your First Analysis
              </button>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-3">
              {matches.map((m) => {
                const active = m.id === selectedId;
                return (
                  <div
                    key={m.id}
                    onClick={() => setSelectedId(m.id)}
                    className={`group relative cursor-pointer rounded-2xl border p-4 transition ${
                      active
                        ? "border-emerald-500/70 bg-emerald-950/25 shadow-lg shadow-emerald-950/30"
                        : "border-slate-800 bg-slate-900/60 hover:border-slate-700 hover:bg-slate-900"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="truncate text-sm font-semibold text-white">
                          {m.title}
                        </div>
                        <div className="mt-1 flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
                          <span
                            className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                              m.coordinate_mode === "metric_pitch"
                                ? "bg-emerald-500/15 text-emerald-300"
                                : "bg-sky-500/15 text-sky-300"
                            }`}
                          >
                            {m.coordinate_mode}
                          </span>
                          <span>{m.frames_processed} frames</span>
                          <span>· {m.summary?.passes_detected ?? 0} passes</span>
                        </div>
                      </div>
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handleDelete(m.id);
                        }}
                        title="Delete match"
                        className="rounded-md p-1 text-slate-500 opacity-0 transition hover:bg-red-500/20 hover:text-red-300 group-hover:opacity-100"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* Active Match Analytics */}
        {loadingDetail ? (
          <div className="h-96 animate-pulse rounded-2xl border border-slate-800 bg-slate-900/50" />
        ) : detail ? (
          <div className="space-y-6">
            {/* KPI Summary Row */}
            <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
              <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
                <div className="flex items-center justify-between text-xs text-slate-400">
                  <span>Passes Detected</span>
                  <Activity className="h-4 w-4 text-emerald-400" />
                </div>
                <div className="mt-2 text-2xl font-bold text-white">
                  {summary?.passes_detected ?? 0}
                </div>
                <div className="mt-1 text-xs text-slate-400">
                  {summary?.completed_passes ?? 0} completed · {summary?.interceptions ?? 0}{" "}
                  interceptions
                </div>
              </div>

              <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
                <div className="flex items-center justify-between text-xs text-slate-400">
                  <span>Progressive Passes</span>
                  <Network className="h-4 w-4 text-amber-400" />
                </div>
                <div className="mt-2 text-2xl font-bold text-amber-300">
                  {summary?.progressive_passes ?? 0}
                </div>
                <div className="mt-1 text-xs text-slate-400">
                  Scorer: {summary?.temporal_scorer ?? "kinematic_heuristic"}
                </div>
              </div>

              <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
                <div className="flex items-center justify-between text-xs text-slate-400">
                  <span>Offside Checks (Non-VAR)</span>
                  <Flag className="h-4 w-4 text-red-400" />
                </div>
                <div className="mt-2 text-2xl font-bold text-white">
                  {summary?.offside_checks ?? 0}
                </div>
                <div className="mt-1 text-xs text-slate-400">
                  {summary?.offside_decisions?.offside ?? 0} offside ·{" "}
                  {summary?.offside_decisions?.onside ?? 0} onside ·{" "}
                  {summary?.offside_decisions?.ambiguous_uncertain ?? 0} ambiguous
                </div>
              </div>

              <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
                <div className="flex items-center justify-between text-xs text-slate-400">
                  <span>Tracking &amp; Scene Cuts</span>
                  <Scissors className="h-4 w-4 text-sky-400" />
                </div>
                <div className="mt-2 text-2xl font-bold text-white">
                  {detail.match.frames_processed}
                  <span className="ml-1 text-xs font-normal text-slate-400">
                    @ {detail.match.fps} fps
                  </span>
                </div>
                <div className="mt-1 text-xs text-slate-400">
                  {detail.match.scene_cuts.length} scene cuts
                  {detail.match.scene_cuts.length > 0
                    ? ` (f${detail.match.scene_cuts.join(", f")})`
                    : ""}
                </div>
              </div>
            </div>

            {/* Sub-Navigation Tabs */}
            <div className="flex flex-wrap gap-2 border-b border-slate-800 pb-3">
              {(
                [
                  { id: "overview", label: "Passing Networks", icon: Network },
                  {
                    id: "passes",
                    label: `Pass Events (${detail.pass_events.length})`,
                    icon: Activity,
                  },
                  {
                    id: "offside",
                    label: `Offside Geometry (${detail.offside_events.length})`,
                    icon: Flag,
                  },
                  { id: "evaluation", label: "Evaluation Report", icon: BarChart3 },
                ] as const
              ).map(({ id, label, icon: Icon }) => (
                <button
                  key={id}
                  onClick={() => setActiveTab(id)}
                  className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-semibold transition ${
                    activeTab === id
                      ? "bg-emerald-600 text-white"
                      : "bg-slate-900 text-slate-300 hover:bg-slate-800"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {label}
                </button>
              ))}
            </div>

            {/* Tab Content */}
            {activeTab === "overview" && (
              <PassingNetworkPitch networks={detail.passing_networks} />
            )}

            {activeTab === "passes" && (
              <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
                <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h3 className="text-base font-semibold text-white">
                      Detected Pass Events
                    </h3>
                    <p className="text-xs text-slate-400">
                      Timestamped events with trajectory speed, length class, and temporal confidence
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    {["all", "completed", "interception", "incomplete"].map((o) => (
                      <button
                        key={o}
                        onClick={() => setOutcomeFilter(o)}
                        className={`rounded-lg px-2.5 py-1 text-xs font-medium capitalize ${
                          outcomeFilter === o
                            ? "bg-slate-700 text-white"
                            : "bg-slate-950 text-slate-400 hover:text-white"
                        }`}
                      >
                        {o}
                      </button>
                    ))}
                    <label className="ml-2 flex cursor-pointer items-center gap-1.5 text-xs text-slate-300">
                      <input
                        type="checkbox"
                        checked={progressiveOnly}
                        onChange={(e) => setProgressiveOnly(e.target.checked)}
                        className="accent-emerald-500"
                      />
                      Progressive only
                    </label>
                  </div>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                      <tr>
                        <th className="py-2.5 pr-4">Time (s)</th>
                        <th className="py-2.5 pr-4">Team</th>
                        <th className="py-2.5 pr-4">Passer → Receiver</th>
                        <th className="py-2.5 pr-4">Outcome</th>
                        <th className="py-2.5 pr-4">Length</th>
                        <th className="py-2.5 pr-4">Distance / Speed</th>
                        <th className="py-2.5 pr-4">Confidence</th>
                        <th className="py-2.5">Flags</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70">
                      {filteredPasses.map((p) => (
                        <tr key={p.event_id} className="hover:bg-slate-800/40">
                          <td className="py-3 pr-4 font-mono text-slate-200">
                            {p.start_time.toFixed(2)} → {p.end_time.toFixed(2)}
                          </td>
                          <td className="py-3 pr-4">
                            <span
                              className={`inline-block rounded px-2 py-0.5 text-[11px] font-medium ${
                                p.team_id === 0
                                  ? "bg-blue-500/15 text-blue-300"
                                  : "bg-red-500/15 text-red-300"
                              }`}
                            >
                              {p.team_id === 0
                                ? detail.match.team_a_name
                                : detail.match.team_b_name}
                            </span>
                          </td>
                          <td className="py-3 pr-4 font-mono text-white">
                            #{p.actor_track_id} →{" "}
                            {p.receiver_track_id !== null ? `#${p.receiver_track_id}` : "—"}
                          </td>
                          <td className="py-3 pr-4">
                            <span
                              className={`rounded-full px-2 py-0.5 text-[11px] font-semibold capitalize ${
                                p.outcome === "completed"
                                  ? "bg-emerald-500/15 text-emerald-300"
                                  : p.outcome === "interception"
                                  ? "bg-amber-500/15 text-amber-300"
                                  : "bg-slate-700 text-slate-300"
                              }`}
                            >
                              {p.outcome}
                            </span>
                          </td>
                          <td className="py-3 pr-4">
                            <span className="capitalize text-slate-200">
                              {p.pass_length_class}
                            </span>
                            {p.is_progressive && (
                              <span className="ml-1.5 rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-amber-300">
                                PROG
                              </span>
                            )}
                          </td>
                          <td className="py-3 pr-4 font-mono text-slate-300">
                            {p.distance_m !== null
                              ? `${p.distance_m.toFixed(1)} m (${p.ball_speed_mps?.toFixed(1)} m/s)`
                              : `${p.distance_px.toFixed(0)} px (${p.ball_speed_px_per_sec.toFixed(0)} px/s)`}
                          </td>
                          <td className="py-3 pr-4 font-mono text-emerald-300">
                            {(p.confidence * 100).toFixed(1)}%
                          </td>
                          <td className="py-3">
                            <div className="flex flex-wrap gap-1">
                              {p.uncertainty_flags.length === 0 ? (
                                <span className="text-slate-500">—</span>
                              ) : (
                                p.uncertainty_flags.map((f) => (
                                  <span
                                    key={f}
                                    className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300"
                                  >
                                    {f}
                                  </span>
                                ))
                              )}
                            </div>
                          </td>
                        </tr>
                      ))}
                      {filteredPasses.length === 0 && (
                        <tr>
                          <td colSpan={8} className="py-6 text-center text-slate-500">
                            No pass events match the selected filters.
                          </td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {activeTab === "offside" && (
              <OffsidePitchDiagram events={detail.offside_events} />
            )}

            {activeTab === "evaluation" && (
              <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
                <h3 className="mb-1 text-base font-semibold text-white">
                  Event-Level Precision / Recall / F1 Evaluation
                </h3>
                {detail.match.evaluation ? (
                  <div className="mt-4 space-y-5">
                    {detail.match.evaluation.note && (
                      <div className="inline-flex items-center gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-1.5 text-xs text-emerald-200">
                        <CheckCircle2 className="h-4 w-4" />
                        {detail.match.evaluation.note}
                      </div>
                    )}

                    {detail.match.evaluation.pass_evaluation && (
                      <div>
                        <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                          Pass Spotting Breakdown (±
                          {detail.match.evaluation.pass_evaluation.time_tolerance_sec}s tolerance)
                        </h4>
                        <div className="overflow-x-auto">
                          <table className="w-full text-left text-xs">
                            <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                              <tr>
                                <th className="py-2 pr-4">Segment</th>
                                <th className="py-2 pr-4">TP</th>
                                <th className="py-2 pr-4">FP</th>
                                <th className="py-2 pr-4">FN</th>
                                <th className="py-2 pr-4">Precision</th>
                                <th className="py-2 pr-4">Recall</th>
                                <th className="py-2">F1</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-800/70 font-mono">
                              {[
                                {
                                  name: "Overall",
                                  m: detail.match.evaluation.pass_evaluation.overall,
                                },
                                ...Object.entries(
                                  detail.match.evaluation.pass_evaluation.by_pass_length || {}
                                ).map(([k, m]) => ({ name: `Length: ${k}`, m })),
                                ...Object.entries(
                                  detail.match.evaluation.pass_evaluation.by_outcome || {}
                                ).map(([k, m]) => ({ name: `Outcome: ${k}`, m })),
                                ...(detail.match.evaluation.pass_evaluation.progressive
                                  ? [
                                      {
                                        name: "Progressive",
                                        m: detail.match.evaluation.pass_evaluation.progressive,
                                      },
                                    ]
                                  : []),
                              ].map(({ name, m }) => (
                                <tr key={name}>
                                  <td className="py-2 pr-4 font-sans font-medium text-white">
                                    {name}
                                  </td>
                                  <td className="py-2 pr-4 text-emerald-300">{m.tp}</td>
                                  <td className="py-2 pr-4 text-red-300">{m.fp}</td>
                                  <td className="py-2 pr-4 text-amber-300">{m.fn}</td>
                                  <td className="py-2 pr-4">{m.precision.toFixed(3)}</td>
                                  <td className="py-2 pr-4">{m.recall.toFixed(3)}</td>
                                  <td className="py-2 font-semibold text-white">
                                    {m.f1.toFixed(3)}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}

                    {detail.match.evaluation.offside_evaluation && (
                      <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4 text-xs">
                        <h4 className="mb-2 font-semibold uppercase tracking-wider text-slate-400">
                          Experimental Offside Decisive Metrics
                        </h4>
                        <p className="text-slate-200">
                          Precision / Recall / F1:{" "}
                          <span className="font-mono font-semibold text-emerald-300">
                            {detail.match.evaluation.offside_evaluation.decisive_metrics.precision.toFixed(
                              3
                            )}{" "}
                            /{" "}
                            {detail.match.evaluation.offside_evaluation.decisive_metrics.recall.toFixed(
                              3
                            )}{" "}
                            /{" "}
                            {detail.match.evaluation.offside_evaluation.decisive_metrics.f1.toFixed(
                              3
                            )}
                          </span>{" "}
                          · Ambiguous Rate:{" "}
                          <span className="font-mono text-amber-300">
                            {(
                              detail.match.evaluation.offside_evaluation.ambiguous_rate * 100
                            ).toFixed(1)}
                            %
                          </span>
                        </p>
                      </div>
                    )}
                  </div>
                ) : (
                  <p className="mt-2 text-xs text-slate-400">
                    No ground-truth annotations were supplied for this match. Upload ground-truth pass/offside labels via <code>POST /api/analyze</code> or switch to the Calibrated Tactical Benchmark to view evaluation metrics.
                  </p>
                )}
              </div>
            )}
          </div>
        ) : null}
      </main>

      {showAnalyze && (
        <AnalyzeModal
          onClose={() => setShowAnalyze(false)}
          onSuccess={(created) => {
            setShowAnalyze(false);
            setDetail(created);
            loadMatches(created.match.id);
          }}
        />
      )}
    </div>
  );
}
