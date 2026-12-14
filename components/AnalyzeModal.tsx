"use client";

import React, { useState } from "react";
import { Play, Upload, X } from "lucide-react";
import type { MatchDetailResponse } from "@/types/football";

interface Props {
  onClose: () => void;
  onSuccess: (detail: MatchDetailResponse) => void;
}

export default function AnalyzeModal({ onClose, onSuccess }: Props) {
  const [mode, setMode] = useState<"simulate" | "jsonl">("simulate");
  const [title, setTitle] = useState("Live Calibrated Tactical Run");
  const [teamA, setTeamA] = useState("Home XI (Team A)");
  const [teamB, setTeamB] = useState("Away XI (Team B)");
  const [strikerX, setStrikerX] = useState(87.5);
  const [defenderX, setDefenderX] = useState(84.0);
  const [jsonlText, setJsonlText] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    setJsonlText(text);
    if (!title || title === "Live Calibrated Tactical Run") {
      setTitle(file.name.replace(/\.jsonl$/i, ""));
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const endpoint = mode === "simulate" ? "/api/analyze/sample" : "/api/analyze";
      const body =
        mode === "simulate"
          ? {
              title,
              team_a_name: teamA,
              team_b_name: teamB,
              striker_x: strikerX,
              defender_line_x: defenderX,
            }
          : {
              title,
              team_a_name: teamA,
              team_b_name: teamB,
              tracking_jsonl: jsonlText,
            };

      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Analysis request failed.");
      }
      onSuccess(data as MatchDetailResponse);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unexpected error occurred.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
      <div className="w-full max-w-xl rounded-2xl border border-slate-700 bg-slate-900 p-6 shadow-2xl">
        <div className="mb-4 flex items-center justify-between">
          <div>
            <h2 className="text-lg font-semibold text-white">
              Run Member 4 Analytics Engine
            </h2>
            <p className="text-xs text-slate-400">
              Executes live on FastAPI (Python) and persists results to Supabase PostgreSQL
            </p>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="mb-5 grid grid-cols-2 gap-2 rounded-xl bg-slate-950 p-1">
          <button
            type="button"
            onClick={() => setMode("simulate")}
            className={`flex items-center justify-center gap-2 rounded-lg py-2 text-xs font-semibold transition ${
              mode === "simulate"
                ? "bg-emerald-600 text-white"
                : "text-slate-400 hover:text-white"
            }`}
          >
            <Play className="h-3.5 w-3.5" />
            Calibrated Simulation
          </button>
          <button
            type="button"
            onClick={() => setMode("jsonl")}
            className={`flex items-center justify-center gap-2 rounded-lg py-2 text-xs font-semibold transition ${
              mode === "jsonl"
                ? "bg-emerald-600 text-white"
                : "text-slate-400 hover:text-white"
            }`}
          >
            <Upload className="h-3.5 w-3.5" />
            Upload tracking_records.jsonl
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4 text-sm">
          <div>
            <label className="mb-1 block text-xs text-slate-300">Match Title</label>
            <input
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              required
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white outline-none focus:border-emerald-500"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="mb-1 block text-xs text-slate-300">Team A Name</label>
              <input
                value={teamA}
                onChange={(e) => setTeamA(e.target.value)}
                required
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white outline-none focus:border-emerald-500"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-300">Team B Name</label>
              <input
                value={teamB}
                onChange={(e) => setTeamB(e.target.value)}
                required
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white outline-none focus:border-emerald-500"
              />
            </div>
          </div>

          {mode === "simulate" ? (
            <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-950/70 p-4">
              <div className="text-xs font-medium text-emerald-400">
                Adjust Tactical Offside Scenario (105m × 68m FIFA Pitch)
              </div>
              <div>
                <div className="flex justify-between text-xs text-slate-300">
                  <span>Striker #9 X Position</span>
                  <span className="font-mono text-white">{strikerX.toFixed(1)} m</span>
                </div>
                <input
                  type="range"
                  min={65}
                  max={98}
                  step={0.5}
                  value={strikerX}
                  onChange={(e) => setStrikerX(Number(e.target.value))}
                  className="mt-1 w-full accent-emerald-500"
                />
              </div>
              <div>
                <div className="flex justify-between text-xs text-slate-300">
                  <span>2nd-Last Defender #4 Line X</span>
                  <span className="font-mono text-white">{defenderX.toFixed(1)} m</span>
                </div>
                <input
                  type="range"
                  min={65}
                  max={95}
                  step={0.5}
                  value={defenderX}
                  onChange={(e) => setDefenderX(Number(e.target.value))}
                  className="mt-1 w-full accent-amber-400"
                />
              </div>
              <p className="text-[11px] text-slate-400">
                Expected margin:{" "}
                <span className="font-mono text-white">
                  {strikerX - defenderX >= 0 ? "+" : ""}
                  {(strikerX - defenderX).toFixed(1)} m
                </span>{" "}
                ({strikerX - defenderX > 0.6 ? "OFFSIDE" : strikerX - defenderX < -0.6 ? "ONSIDE" : "AMBIGUOUS"})
              </p>
            </div>
          ) : (
            <div className="space-y-2">
              <label className="mb-1 block text-xs text-slate-300">
                Upload or Paste Member 4 <code>tracking_records.jsonl</code>
              </label>
              <input
                type="file"
                accept=".jsonl,.json,.txt"
                onChange={handleFile}
                className="block w-full text-xs text-slate-300 file:mr-3 file:rounded-lg file:border-0 file:bg-slate-800 file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-white hover:file:bg-slate-700"
              />
              <textarea
                rows={5}
                value={jsonlText}
                onChange={(e) => setJsonlText(e.target.value)}
                placeholder='{"match_id":"clip_01","frame_id":0,"timestamp":0.0,"fps":25.0,"players":{...}}'
                className="w-full rounded-lg border border-slate-700 bg-slate-950 p-2.5 font-mono text-xs text-slate-200 outline-none focus:border-emerald-500"
              />
            </div>
          )}

          {error && (
            <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-300">
              {error}
            </div>
          )}

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-slate-700 px-4 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={loading || (mode === "jsonl" && !jsonlText.trim())}
              className="rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-emerald-500 disabled:opacity-50"
            >
              {loading ? "Running Analytics & Saving to Supabase..." : "Analyze & Save to Supabase"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
