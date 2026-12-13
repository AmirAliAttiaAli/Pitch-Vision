"""
Passing-Network Construction, Graph Centrality Metrics & 2D Pitch Visualization (Member 4).

Builds directed weighted team passing graphs from completed `PassEvent`s and computes:
- Player-level connectivity: passes_sent, passes_received, total_involvement,
  out_degree, in_degree, betweenness_centrality (Brandes), pagerank_centrality
- Team-level network metrics: total_passes, density, reciprocity, average_pass_length,
  progressive_pass_rate, pass_centralization (Gini of pass involvement)
- Optional NetworkX DiGraph export & publication-quality 2D pitch matplotlib diagrams.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from football_analytics.schemas import FrameTrackingRecord, PassEvent


@dataclass
class PlayerNodeMetrics:
    track_id: int
    team_id: int
    avg_x: float
    avg_y: float
    passes_sent: int
    passes_received: int
    total_involvement: int
    out_degree: int
    in_degree: int
    betweenness_centrality: float
    pagerank_centrality: float


@dataclass
class PassEdgeMetrics:
    source_id: int
    target_id: int
    weight: int
    progressive_count: int
    avg_distance: float
    avg_confidence: float


@dataclass
class TeamPassingNetwork:
    match_id: str
    team_id: int
    team_name: str
    coordinate_mode: str
    nodes: Dict[int, PlayerNodeMetrics] = field(default_factory=dict)
    edges: List[PassEdgeMetrics] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "match_id": self.match_id,
            "team_id": self.team_id,
            "team_name": self.team_name,
            "coordinate_mode": self.coordinate_mode,
            "summary": self.summary,
            "nodes": {str(k): asdict(v) for k, v in self.nodes.items()},
            "edges": [asdict(e) for e in self.edges],
        }

    def to_networkx(self):
        """Optional export to a `networkx.DiGraph` if networkx is installed."""
        import networkx as nx  # type: ignore

        g = nx.DiGraph(
            match_id=self.match_id,
            team_id=self.team_id,
            team_name=self.team_name,
            coordinate_mode=self.coordinate_mode,
        )
        for tid, node in self.nodes.items():
            g.add_node(tid, **asdict(node))
        for edge in self.edges:
            g.add_edge(edge.source_id, edge.target_id, **asdict(edge))
        return g


class PassingNetworkBuilder:
    """Constructs team passing networks, computes centrality metrics, and plots 2D networks."""

    def __init__(
        self,
        pitch_length_m: float = 105.0,
        pitch_width_m: float = 68.0,
        team_names: Optional[Dict[int, str]] = None,
    ):
        self.pitch_length_m = pitch_length_m
        self.pitch_width_m = pitch_width_m
        self.team_names = team_names or {0: "Team A", 1: "Team B"}

    def build_for_team(
        self,
        pass_events: Sequence[PassEvent],
        team_id: int,
        records: Optional[Sequence[FrameTrackingRecord]] = None,
        min_edge_passes: int = 1,
    ) -> TeamPassingNetwork:
        """Build a directed passing network for `team_id` from completed passes."""
        completed = [
            e
            for e in pass_events
            if e.team_id == team_id
            and e.outcome == "completed"
            and e.receiver_track_id is not None
            and e.actor_track_id != e.receiver_track_id
        ]

        match_id = (
            completed[0].match_id
            if completed
            else (records[0].match_id if records else "match_001")
        )
        coord_mode = (
            ("metric_pitch" if all(e.coordinate_mode == "metric_pitch" and e.distance_m is not None for e in completed) else "pixel_fallback")
            if completed
            else (
                "metric_pitch"
                if (records and any(p.team_id == team_id and p.has_metric_coords for r in records for p in r.players.values()))
                else "pixel_fallback"
            )
        )
        use_metric = coord_mode == "metric_pitch"

        # Collect average player positions (prefer full tracking records, fallback to pass endpoints)
        pos_samples: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
        if records:
            for rec in records:
                for pid, p in rec.players.items():
                    if p.team_id == team_id:
                        if use_metric and not p.has_metric_coords:
                            continue
                        pos_samples[pid].append(p.position(prefer_metric=use_metric))

        rec_by_frame = {r.frame_id: r for r in records or []}
        for ev in completed:
            start_pos, end_pos = ev.start_pos, ev.end_pos
            if not use_metric and ev.coordinate_mode == "metric_pitch":
                endpoints = []
                for fid, pid in ((ev.start_frame, ev.actor_track_id), (ev.end_frame, ev.receiver_track_id)):
                    rec = rec_by_frame.get(fid)
                    if rec is None or (rec.ball is None and pid not in rec.players):
                        raise ValueError("Mixed-coordinate networks require tracking records for pixel endpoints.")
                    endpoints.append(rec.ball.center_px if rec.ball is not None else rec.players[pid].foot_px)
                start_pos, end_pos = endpoints
            pos_samples[ev.actor_track_id].append(start_pos)
            if ev.receiver_track_id is not None:
                pos_samples[ev.receiver_track_id].append(end_pos)

        # Aggregate directed edges
        edge_buckets: Dict[Tuple[int, int], List[PassEvent]] = defaultdict(list)
        sent_counts: Dict[int, int] = defaultdict(int)
        recv_counts: Dict[int, int] = defaultdict(int)
        active_nodes: set[int] = set()

        for ev in completed:
            assert ev.receiver_track_id is not None
            u, v = ev.actor_track_id, ev.receiver_track_id
            edge_buckets[(u, v)].append(ev)
            sent_counts[u] += 1
            recv_counts[v] += 1
            active_nodes.add(u)
            active_nodes.add(v)

        edges: List[PassEdgeMetrics] = []
        adj: Dict[int, Dict[int, int]] = {u: {} for u in active_nodes}
        for (u, v), evs in sorted(edge_buckets.items()):
            if len(evs) < min_edge_passes:
                continue
            dists = [
                (e.distance_m if (use_metric and e.distance_m is not None) else e.distance_px)
                for e in evs
            ]
            edges.append(
                PassEdgeMetrics(
                    source_id=u,
                    target_id=v,
                    weight=len(evs),
                    progressive_count=sum(1 for e in evs if e.is_progressive),
                    avg_distance=round(float(np.mean(dists)), 2),
                    avg_confidence=round(float(np.mean([e.confidence for e in evs])), 3),
                )
            )
            adj[u][v] = len(evs)

        # Compute graph centrality metrics natively (Brandes betweenness + PageRank)
        betweenness = self._brandes_betweenness(active_nodes, adj)
        pagerank = self._weighted_pagerank(active_nodes, adj)

        nodes: Dict[int, PlayerNodeMetrics] = {}
        for tid in sorted(active_nodes):
            pts = pos_samples.get(tid, [(0.0, 0.0)])
            avg_x = float(np.mean([pt[0] for pt in pts]))
            avg_y = float(np.mean([pt[1] for pt in pts]))
            out_deg = len(adj.get(tid, {}))
            in_deg = sum(1 for u in active_nodes if tid in adj.get(u, {}))
            nodes[tid] = PlayerNodeMetrics(
                track_id=tid,
                team_id=team_id,
                avg_x=round(avg_x, 2),
                avg_y=round(avg_y, 2),
                passes_sent=sent_counts[tid],
                passes_received=recv_counts[tid],
                total_involvement=sent_counts[tid] + recv_counts[tid],
                out_degree=out_deg,
                in_degree=in_deg,
                betweenness_centrality=round(betweenness.get(tid, 0.0), 4),
                pagerank_centrality=round(pagerank.get(tid, 0.0), 4),
            )

        summary = self._compute_team_summary(completed, nodes, edges, adj, use_metric)

        return TeamPassingNetwork(
            match_id=match_id,
            team_id=team_id,
            team_name=self.team_names.get(team_id, f"Team {team_id + 1}"),
            coordinate_mode=coord_mode,
            nodes=nodes,
            edges=edges,
            summary=summary,
        )

    def build_all_teams(
        self,
        pass_events: Sequence[PassEvent],
        records: Optional[Sequence[FrameTrackingRecord]] = None,
        min_edge_passes: int = 1,
    ) -> Dict[int, TeamPassingNetwork]:
        team_ids = sorted({e.team_id for e in pass_events if e.team_id >= 0})
        team_ids = sorted(set(team_ids) | {p.team_id for r in records or [] for p in r.players.values() if p.team_id >= 0})
        if not team_ids:
            team_ids = [0, 1]
        return {
            tid: self.build_for_team(pass_events, tid, records=records, min_edge_passes=min_edge_passes)
            for tid in team_ids
        }

    # ------------------------------------------------------------------
    # Native Graph Centrality Algorithms
    # ------------------------------------------------------------------

    @staticmethod
    def _brandes_betweenness(
        nodes: set[int],
        adj: Dict[int, Dict[int, int]],
    ) -> Dict[int, float]:
        """Unweighted directed Brandes betweenness centrality normalized by (N-1)(N-2)."""
        n = len(nodes)
        cb = {v: 0.0 for v in nodes}
        if n <= 2:
            return cb

        for s in nodes:
            stack: List[int] = []
            pred: Dict[int, List[int]] = {w: [] for w in nodes}
            sigma: Dict[int, float] = {w: 0.0 for w in nodes}
            sigma[s] = 1.0
            dist: Dict[int, int] = {w: -1 for w in nodes}
            dist[s] = 0
            queue: deque[int] = deque([s])

            while queue:
                v = queue.popleft()
                stack.append(v)
                for w in adj.get(v, {}):
                    if dist[w] < 0:
                        queue.append(w)
                        dist[w] = dist[v] + 1
                    if dist[w] == dist[v] + 1:
                        sigma[w] += sigma[v]
                        pred[w].append(v)

            delta = {w: 0.0 for w in nodes}
            while stack:
                w = stack.pop()
                for v in pred[w]:
                    if sigma[w] > 0:
                        delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
                if w != s:
                    cb[w] += delta[w]

        scale = 1.0 / ((n - 1) * (n - 2))
        return {v: val * scale for v, val in cb.items()}

    @staticmethod
    def _weighted_pagerank(
        nodes: set[int],
        adj: Dict[int, Dict[int, int]],
        damping: float = 0.85,
        max_iter: int = 100,
        tol: float = 1e-6,
    ) -> Dict[int, float]:
        n = len(nodes)
        if n == 0:
            return {}
        node_list = sorted(nodes)
        pr = {u: 1.0 / n for u in node_list}
        out_weight = {u: float(sum(adj.get(u, {}).values())) for u in node_list}

        for _ in range(max_iter):
            new_pr = {u: (1.0 - damping) / n for u in node_list}
            dangling_sum = sum(pr[u] for u in node_list if out_weight[u] == 0.0)
            for u in node_list:
                new_pr[u] += damping * dangling_sum / n
            for u in node_list:
                w_total = out_weight[u]
                if w_total > 0:
                    for v, w in adj.get(u, {}).items():
                        new_pr[v] += damping * pr[u] * (w / w_total)
            diff = sum(abs(new_pr[u] - pr[u]) for u in node_list)
            pr = new_pr
            if diff < tol:
                break
        return pr

    @staticmethod
    def _compute_team_summary(
        completed: Sequence[PassEvent],
        nodes: Dict[int, PlayerNodeMetrics],
        edges: Sequence[PassEdgeMetrics],
        adj: Dict[int, Dict[int, int]],
        use_metric: bool,
    ) -> Dict[str, Any]:
        n_nodes = len(nodes)
        n_edges = len(edges)
        total_passes = len(completed)
        density = (n_edges / (n_nodes * (n_nodes - 1))) if n_nodes > 1 else 0.0

        # Reciprocity: fraction of directed edges that have a reverse edge
        reciprocal = sum(1 for e in edges if e.source_id in adj.get(e.target_id, {}))
        reciprocity = (reciprocal / n_edges) if n_edges > 0 else 0.0

        dists = [
            (e.distance_m if (use_metric and e.distance_m is not None) else e.distance_px)
            for e in completed
        ]
        prog_rate = (
            sum(1 for e in completed if e.is_progressive) / total_passes
            if total_passes > 0
            else 0.0
        )

        # Pass concentration (Gini coefficient of player pass involvement)
        involvements = sorted(n.total_involvement for n in nodes.values())
        gini = 0.0
        if involvements and sum(involvements) > 0:
            m = len(involvements)
            cum = sum((2 * (idx + 1) - m - 1) * val for idx, val in enumerate(involvements))
            gini = cum / (m * sum(involvements))

        top_hub = (
            max(nodes.values(), key=lambda n: n.pagerank_centrality).track_id
            if nodes
            else None
        )

        return {
            "total_completed_passes": total_passes,
            "unique_players": n_nodes,
            "unique_connections": n_edges,
            "network_density": round(density, 4),
            "reciprocity": round(reciprocity, 4),
            "avg_pass_distance": round(float(np.mean(dists)), 2) if dists else 0.0,
            "distance_unit": "meters" if use_metric else "pixels",
            "progressive_pass_rate": round(prog_rate, 4),
            "involvement_gini": round(gini, 4),
            "top_hub_track_id": top_hub,
        }

    # ------------------------------------------------------------------
    # Persistence & 2D Visualization
    # ------------------------------------------------------------------

    @staticmethod
    def save_networks_json(
        networks: Dict[int, TeamPassingNetwork],
        path: str | Path,
    ) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {str(tid): net.to_dict() for tid, net in networks.items()}
        with out.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def plot_network(
        self,
        network: TeamPassingNetwork,
        output_path: str | Path,
        team_color: str = "#1f77b4",
    ) -> Path:
        """Render a clean 2D passing network diagram to PNG."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, Rectangle

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=150)
        use_metric = network.coordinate_mode == "metric_pitch"

        if use_metric:
            L, W = self.pitch_length_m, self.pitch_width_m
            ax.set_facecolor("#2b6e3c")
            line_kw = dict(color="white", linewidth=1.4, alpha=0.85)
            ax.add_patch(Rectangle((0, 0), L, W, fill=False, **line_kw))
            ax.plot([L / 2, L / 2], [0, W], **line_kw)
            ax.add_patch(Circle((L / 2, W / 2), 9.15, fill=False, **line_kw))
            ax.add_patch(Rectangle((0, (W - 40.32) / 2), 16.5, 40.32, fill=False, **line_kw))
            ax.add_patch(Rectangle((L - 16.5, (W - 40.32) / 2), 16.5, 40.32, fill=False, **line_kw))
            ax.set_xlim(-3, L + 3)
            ax.set_ylim(-3, W + 3)
            ax.set_xlabel("Pitch Length (m)")
            ax.set_ylabel("Pitch Width (m)")
        else:
            ax.set_facecolor("#1e293b")
            ax.invert_yaxis()
            ax.set_xlabel("Broadcast Image X (px)")
            ax.set_ylabel("Broadcast Image Y (px)")

        # Draw edges
        max_w = max((e.weight for e in network.edges), default=1)
        for edge in network.edges:
            if edge.source_id not in network.nodes or edge.target_id not in network.nodes:
                continue
            u = network.nodes[edge.source_id]
            v = network.nodes[edge.target_id]
            lw = 1.2 + 4.5 * (edge.weight / max_w)
            alpha = 0.35 + 0.55 * (edge.weight / max_w)
            ax.annotate(
                "",
                xy=(v.avg_x, v.avg_y),
                xytext=(u.avg_x, u.avg_y),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color="#f8fafc",
                    lw=lw,
                    alpha=alpha,
                    shrinkA=12,
                    shrinkB=12,
                    connectionstyle="arc3,rad=0.08",
                ),
            )

        # Draw nodes sized by total pass involvement
        max_inv = max((n.total_involvement for n in network.nodes.values()), default=1)
        for tid, node in network.nodes.items():
            size = 240 + 620 * (node.total_involvement / max_inv)
            ax.scatter(
                [node.avg_x],
                [node.avg_y],
                s=size,
                color=team_color,
                edgecolors="white",
                linewidths=2.0,
                zorder=5,
            )
            ax.text(
                node.avg_x,
                node.avg_y,
                str(tid),
                color="white",
                fontsize=9,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=6,
            )

        s = network.summary
        ax.set_title(
            f"{network.team_name} Passing Network — "
            f"{s.get('total_completed_passes', 0)} passes | "
            f"Density: {s.get('network_density', 0):.2f} | "
            f"Top Hub: #{s.get('top_hub_track_id', '-')}",
            fontsize=12,
            fontweight="bold",
            pad=10,
        )
        plt.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return out
