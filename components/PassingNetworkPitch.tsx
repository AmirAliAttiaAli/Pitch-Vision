"use client";

import React, { useMemo, useState } from "react";
import type { PassingNetworkRow, PlayerNodeMetric } from "@/types/football";

interface Props {
  networks: PassingNetworkRow[];
}

export default function PassingNetworkPitch({ networks }: Props) {
  const [selectedTeam, setSelectedTeam] = useState<number>(
    networks.find((n) => Object.keys(n.nodes || {}).length > 0)?.team_id ?? 0
  );
  const [selectedNodeId, setSelectedNodeId] = useState<number | null>(null);

  const network = useMemo(
    () =>
      networks.find((n) => n.team_id === selectedTeam) ??
      networks[0] ??
      null,
    [networks, selectedTeam]
  );

  if (!network) {
    return (
      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-8 text-center text-slate-400">
        No passing network data available for this match.
      </div>
    );
  }

  const nodeList: PlayerNodeMetric[] = Object.values(network.nodes || {});
  const isMetric = network.coordinate_mode === "metric_pitch";
  const teamColor = network.team_id === 0 ? "#3b82f6" : "#ef4444";
  const maxWeight = Math.max(1, ...network.edges.map((e) => e.weight));
  const maxInvolvement = Math.max(1, ...nodeList.map((n) => n.total_involvement));

  const W = 700;
  const H = 454;
  const pad = 28;

  // Map pitch or pixel coords into SVG coordinates
  const xs = nodeList.map((n) => n.avg_x);
  const ys = nodeList.map((n) => n.avg_y);
  const minX = isMetric ? 0 : Math.min(0, ...(xs.length ? xs : [0]));
  const maxX = isMetric ? 105 : Math.max(1024, ...(xs.length ? xs : [1024]));
  const minY = isMetric ? 0 : Math.min(0, ...(ys.length ? ys : [0]));
  const maxY = isMetric ? 68 : Math.max(576, ...(ys.length ? ys : [576]));

  const sx = (x: number) =>
    pad + ((x - minX) / Math.max(1, maxX - minX)) * (W - pad * 2);
  const sy = (y: number) =>
    pad + ((y - minY) / Math.max(1, maxY - minY)) * (H - pad * 2);

  const activeNode =
    nodeList.find((n) => n.track_id === selectedNodeId) ??
    nodeList.find((n) => n.track_id === network.summary.top_hub_track_id) ??
    nodeList[0] ??
    null;

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-base font-semibold text-white">
            2D Passing Network &amp; Graph Centrality
          </h3>
          <p className="text-xs text-slate-400">
            Directed weighted pass graph ({isMetric ? "105m × 68m calibrated pitch" : "broadcast pixel coordinates"})
          </p>
        </div>
        <div className="flex items-center gap-2">
          {networks.map((n) => (
            <button
              key={n.team_id}
              onClick={() => {
                setSelectedTeam(n.team_id);
                setSelectedNodeId(null);
              }}
              className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                n.team_id === network.team_id
                  ? n.team_id === 0
                    ? "bg-blue-600 text-white shadow-sm shadow-blue-500/30"
                    : "bg-red-600 text-white shadow-sm shadow-red-500/30"
                  : "border border-slate-700 bg-slate-800/80 text-slate-300 hover:bg-slate-800"
              }`}
            >
              {n.team_name} ({n.summary.total_completed_passes})
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
            <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full">
              <defs>
                <marker
                  id={`arrow-${network.team_id}`}
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="6"
                  markerHeight="6"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#f8fafc" fillOpacity="0.85" />
                </marker>
              </defs>

              {/* Pitch / Canvas Background */}
              <rect
                x={0}
                y={0}
                width={W}
                height={H}
                fill={isMetric ? "#134e2a" : "#0f172a"}
              />

              {isMetric ? (
                <g stroke="rgba(255,255,255,0.45)" strokeWidth="1.5" fill="none">
                  {/* Stripes */}
                  {[0, 2, 4, 6, 8].map((idx) => (
                    <rect
                      key={idx}
                      x={sx(idx * 10.5)}
                      y={sy(0)}
                      width={sx(10.5) - sx(0)}
                      height={sy(68) - sy(0)}
                      fill="rgba(255,255,255,0.03)"
                      stroke="none"
                    />
                  ))}
                  {/* Outer boundary */}
                  <rect x={sx(0)} y={sy(0)} width={sx(105) - sx(0)} height={sy(68) - sy(0)} />
                  {/* Halfway line & center circle */}
                  <line x1={sx(52.5)} y1={sy(0)} x2={sx(52.5)} y2={sy(68)} />
                  <circle cx={sx(52.5)} cy={sy(34)} r={(9.15 / 105) * (W - pad * 2)} />
                  {/* Penalty boxes */}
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
              ) : (
                <g stroke="rgba(148,163,184,0.16)" strokeWidth="1" strokeDasharray="4 4">
                  <line x1={pad} y1={H / 2} x2={W - pad} y2={H / 2} />
                  <line x1={W / 2} y1={pad} x2={W / 2} y2={H - pad} />
                  <rect
                    x={pad}
                    y={pad}
                    width={W - pad * 2}
                    height={H - pad * 2}
                    fill="none"
                  />
                </g>
              )}

              {/* Pass Edges */}
              {network.edges.map((edge, i) => {
                const u = network.nodes[String(edge.source_id)];
                const v = network.nodes[String(edge.target_id)];
                if (!u || !v) return null;
                const x1 = sx(u.avg_x);
                const y1 = sy(u.avg_y);
                const x2 = sx(v.avg_x);
                const y2 = sy(v.avg_y);
                const dx = x2 - x1;
                const dy = y2 - y1;
                const len = Math.hypot(dx, dy) || 1;
                const shrink = 18;
                const ex1 = x1 + (dx / len) * shrink;
                const ey1 = y1 + (dy / len) * shrink;
                const ex2 = x2 - (dx / len) * (shrink + 4);
                const ey2 = y2 - (dy / len) * (shrink + 4);
                const strokeW = 2 + 4.5 * (edge.weight / maxWeight);

                return (
                  <g key={`${edge.source_id}-${edge.target_id}-${i}`}>
                    <line
                      x1={ex1}
                      y1={ey1}
                      x2={ex2}
                      y2={ey2}
                      stroke={edge.progressive_count > 0 ? "#fbbf24" : "#f8fafc"}
                      strokeOpacity={0.55 + 0.35 * (edge.weight / maxWeight)}
                      strokeWidth={strokeW}
                      markerEnd={`url(#arrow-${network.team_id})`}
                    />
                  </g>
                );
              })}

              {/* Player Nodes */}
              {nodeList.map((node) => {
                const cx = sx(node.avg_x);
                const cy = sy(node.avg_y);
                const r = 13 + 9 * (node.total_involvement / maxInvolvement);
                const isSelected = activeNode?.track_id === node.track_id;
                return (
                  <g
                    key={node.track_id}
                    onClick={() => setSelectedNodeId(node.track_id)}
                    className="cursor-pointer"
                  >
                    {isSelected && (
                      <circle
                        cx={cx}
                        cy={cy}
                        r={r + 5}
                        fill="none"
                        stroke="#fbbf24"
                        strokeWidth={2}
                        strokeDasharray="3 2"
                      />
                    )}
                    <circle
                      cx={cx}
                      cy={cy}
                      r={r}
                      fill={teamColor}
                      stroke="#ffffff"
                      strokeWidth={2.2}
                    />
                    <text
                      x={cx}
                      y={cy + 4}
                      textAnchor="middle"
                      fill="#ffffff"
                      fontSize="11"
                      fontWeight="700"
                    >
                      #{node.track_id}
                    </text>
                  </g>
                );
              })}

              {nodeList.length === 0 && (
                <text
                  x={W / 2}
                  y={H / 2}
                  textAnchor="middle"
                  fill="#94a3b8"
                  fontSize="14"
                >
                  No completed passes recorded for {network.team_name}
                </text>
              )}
            </svg>
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-4 text-[11px] text-slate-400">
            <span className="flex items-center gap-1.5">
              <span className="inline-block h-2 w-4 rounded bg-amber-400" />
              Progressive pass link
            </span>
            <span className="flex items-center gap-1.5">
              <span className="inline-block h-2 w-4 rounded bg-slate-200" />
              Standard pass link
            </span>
            <span>Click any player node to inspect Brandes betweenness &amp; PageRank</span>
          </div>
        </div>

        {/* Network Summary + Selected Player Inspector */}
        <div className="flex flex-col gap-4">
          <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-4">
            <h4 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
              Team Network Metrics
            </h4>
            <div className="grid grid-cols-2 gap-3 text-sm">
              <div>
                <div className="text-[11px] text-slate-400">Density</div>
                <div className="font-mono font-semibold text-white">
                  {network.summary.network_density.toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-400">Reciprocity</div>
                <div className="font-mono font-semibold text-white">
                  {network.summary.reciprocity.toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-400">Avg Distance</div>
                <div className="font-mono font-semibold text-white">
                  {network.summary.avg_pass_distance}{" "}
                  <span className="text-xs text-slate-400">
                    {network.summary.distance_unit === "meters" ? "m" : "px"}
                  </span>
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-400">Progressive Rate</div>
                <div className="font-mono font-semibold text-emerald-400">
                  {(network.summary.progressive_pass_rate * 100).toFixed(0)}%
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-400">Involvement Gini</div>
                <div className="font-mono font-semibold text-white">
                  {network.summary.involvement_gini.toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-400">Top Hub</div>
                <div className="font-mono font-semibold text-amber-400">
                  {network.summary.top_hub_track_id !== null
                    ? `#${network.summary.top_hub_track_id}`
                    : "—"}
                </div>
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-4">
            <h4 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
              Player Centrality Inspector
            </h4>
            {activeNode ? (
              <div className="space-y-2.5 text-sm">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-white">
                    Track #{activeNode.track_id}
                  </span>
                  <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs text-slate-300">
                    ({activeNode.avg_x}, {activeNode.avg_y})
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2 pt-1 text-xs">
                  <div className="rounded-lg bg-slate-900 p-2.5">
                    <div className="text-slate-400">Sent / Recv</div>
                    <div className="mt-0.5 font-mono text-sm font-semibold text-white">
                      {activeNode.passes_sent} / {activeNode.passes_received}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-900 p-2.5">
                    <div className="text-slate-400">Out / In Degree</div>
                    <div className="mt-0.5 font-mono text-sm font-semibold text-white">
                      {activeNode.out_degree} / {activeNode.in_degree}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-900 p-2.5">
                    <div className="text-slate-400">Betweenness</div>
                    <div className="mt-0.5 font-mono text-sm font-semibold text-emerald-400">
                      {activeNode.betweenness_centrality.toFixed(4)}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-900 p-2.5">
                    <div className="text-slate-400">PageRank</div>
                    <div className="mt-0.5 font-mono text-sm font-semibold text-sky-400">
                      {activeNode.pagerank_centrality.toFixed(4)}
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <p className="text-xs text-slate-500">Select a player node to inspect metrics.</p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
