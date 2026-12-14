"use client";

import React, { useState } from "react";
import type { OffsideEventRow } from "@/types/football";

interface Props {
  events: OffsideEventRow[];
}

function decisionStyle(decision: string) {
  if (decision === "offside") {
    return "border-red-500/40 bg-red-500/15 text-red-300";
  }
  if (decision === "onside") {
    return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
  }
  return "border-amber-500/40 bg-amber-500/15 text-amber-300";
}

export default function OffsidePitchDiagram({ events }: Props) {
  const [selectedIdx, setSelectedIdx] = useState(0);

  if (!events.length) {
    return (
      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-8 text-center">
        <p className="text-sm text-slate-300">
          No teammate pass-release offside checks available for this clip.
        </p>
        <p className="mt-1 text-xs text-slate-500">
          Offside checks require the receiving teammate to be tracked at the exact pass-release frame. Switch to the Calibrated Tactical Benchmark or run a Live Simulation to inspect IFAB Law 11 geometry.
        </p>
      </div>
    );
  }

  const ev = events[Math.min(selectedIdx, events.length - 1)];
  const isMetric = ev.coordinate_mode === "metric_pitch";
  const W = 700;
  const H = 454;
  const pad = 28;
  const sx = (x: number) => pad + (x / (isMetric ? 105 : 1024)) * (W - pad * 2);
  const sy = (y: number) => pad + (y / (isMetric ? 68 : 576)) * (H - pad * 2);

  const unc = isMetric ? ev.uncertainty_m ?? 0 : ev.uncertainty_px ?? 0;
  const lineX = sx(ev.offside_line_x);
  const bandX1 = sx(ev.offside_line_x - unc);
  const bandX2 = sx(ev.offside_line_x + unc);

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-base font-semibold text-white">
            Experimental IFAB Law 11 Offside Geometry
          </h3>
          <p className="text-xs text-amber-300/90">
            Experimental broadcast-geometry estimate with spatial/timing uncertainty bounds — NOT an official VAR decision.
          </p>
        </div>
        <span
          className={`rounded-full border px-3 py-1 text-xs font-semibold uppercase tracking-wide ${decisionStyle(
            ev.decision
          )}`}
        >
          {ev.decision.replace("_", " / ")}
        </span>
      </div>

      {/* Selector Pills */}
      <div className="mb-4 flex flex-wrap gap-2">
        {events.map((item, idx) => (
          <button
            key={item.event_id}
            onClick={() => setSelectedIdx(idx)}
            className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
              idx === selectedIdx
                ? "border-emerald-500 bg-emerald-500/15 text-emerald-200"
                : "border-slate-700 bg-slate-950/70 text-slate-300 hover:border-slate-600"
            }`}
          >
            t={item.timestamp.toFixed(2)}s · #{item.actor_track_id} → #{item.target_track_id} (
            {item.decision === "ambiguous_uncertain" ? "AMBIGUOUS" : item.decision.toUpperCase()})
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
            <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full">
              <rect
                x={0}
                y={0}
                width={W}
                height={H}
                fill={isMetric ? "#134e2a" : "#0f172a"}
              />

              {isMetric && (
                <g stroke="rgba(255,255,255,0.45)" strokeWidth="1.5" fill="none">
                  <rect x={sx(0)} y={sy(0)} width={sx(105) - sx(0)} height={sy(68) - sy(0)} />
                  <line x1={sx(52.5)} y1={sy(0)} x2={sx(52.5)} y2={sy(68)} />
                  <circle cx={sx(52.5)} cy={sy(34)} r={(9.15 / 105) * (W - pad * 2)} />
                  <rect
                    x={sx(0)}
                    y={sy(13.84)}
                    width={sx(16.5) - sx(0)}
                    height={sy(54.16) - sy(13.84)}
                  />
                  <rect
                    x={sx(88.5)}
                    y={sy(13.84)}
                    width={sx(105) - sx(88.5)}
                    height={sy(54.16) - sy(13.84)}
                  />
                </g>
              )}

              {/* Uncertainty Band */}
              {unc > 0 && (
                <rect
                  x={Math.min(bandX1, bandX2)}
                  y={pad}
                  width={Math.max(2, Math.abs(bandX2 - bandX1))}
                  height={H - pad * 2}
                  fill="#facc15"
                  fillOpacity={0.22}
                />
              )}

              {/* Offside Line */}
              <line
                x1={lineX}
                y1={pad}
                x2={lineX}
                y2={H - pad}
                stroke="#facc15"
                strokeWidth={2.4}
                strokeDasharray="7 4"
              />

              {/* Players from snapshot */}
              {(ev.snapshot?.players || []).map((pl) => {
                const cx = sx(pl.x);
                const cy = sy(pl.y);
                const fill =
                  pl.team_id === 0
                    ? "#3b82f6"
                    : pl.team_id === 1
                    ? "#ef4444"
                    : "#d946ef";
                const isHighlighted =
                  pl.track_id === ev.target_track_id ||
                  pl.track_id === ev.second_last_defender_id;
                return (
                  <g key={pl.track_id}>
                    {isHighlighted && (
                      <circle
                        cx={cx}
                        cy={cy}
                        r={17}
                        fill="none"
                        stroke="#facc15"
                        strokeWidth={2.2}
                      />
                    )}
                    <circle
                      cx={cx}
                      cy={cy}
                      r={12}
                      fill={fill}
                      stroke="#ffffff"
                      strokeWidth={1.8}
                    />
                    <text
                      x={cx}
                      y={cy + 3.5}
                      textAnchor="middle"
                      fill="#ffffff"
                      fontSize="10"
                      fontWeight="700"
                    >
                      {pl.track_id}
                    </text>
                  </g>
                );
              })}

              {/* Ball */}
              {ev.snapshot?.ball && (
                <circle
                  cx={sx(ev.snapshot.ball.x)}
                  cy={sy(ev.snapshot.ball.y)}
                  r={6}
                  fill="#ffffff"
                  stroke="#0f172a"
                  strokeWidth={2}
                />
              )}
            </svg>
          </div>
        </div>

        {/* Geometry Readout */}
        <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-950/80 p-4 text-xs">
          <h4 className="font-semibold uppercase tracking-wider text-slate-400">
            Release-Frame Geometry
          </h4>
          <div className="space-y-2">
            <div className="flex justify-between">
              <span className="text-slate-400">Passer → Target</span>
              <span className="font-mono text-white">
                #{ev.actor_track_id} → #{ev.target_track_id}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">2nd-Last Defender</span>
              <span className="font-mono text-white">
                {ev.second_last_defender_id !== null ? `#${ev.second_last_defender_id}` : "N/A"}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Offside Line X</span>
              <span className="font-mono text-amber-300">
                {ev.offside_line_x.toFixed(2)} {isMetric ? "m" : "px"}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Attacker X</span>
              <span className="font-mono text-white">
                {ev.attacker_x.toFixed(2)} {isMetric ? "m" : "px"}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Signed Margin</span>
              <span
                className={`font-mono font-semibold ${
                  (ev.margin_m ?? ev.margin_px) > 0 ? "text-red-400" : "text-emerald-400"
                }`}
              >
                {ev.margin_m !== null
                  ? `${ev.margin_m >= 0 ? "+" : ""}${ev.margin_m.toFixed(2)} m`
                  : `${ev.margin_px >= 0 ? "+" : ""}${ev.margin_px.toFixed(1)} px`}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Uncertainty Band</span>
              <span className="font-mono text-amber-300">
                ±
                {ev.uncertainty_m !== null
                  ? `${ev.uncertainty_m.toFixed(2)} m`
                  : `${ev.uncertainty_px.toFixed(1)} px`}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Confidence</span>
              <span className="font-mono text-white">{(ev.confidence * 100).toFixed(1)}%</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Attack Direction</span>
              <span className="font-mono text-white">
                {ev.attacking_direction > 0 ? "+X (Left → Right)" : "-X (Right → Left)"}
              </span>
            </div>
          </div>

          {ev.uncertainty_flags.length > 0 && (
            <div className="border-t border-slate-800 pt-3">
              <div className="mb-1.5 text-[11px] text-slate-400">Uncertainty Flags</div>
              <div className="flex flex-wrap gap-1.5">
                {ev.uncertainty_flags.map((flag) => (
                  <span
                    key={flag}
                    className="rounded bg-amber-500/15 px-2 py-0.5 font-mono text-[10px] text-amber-300"
                  >
                    {flag}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
