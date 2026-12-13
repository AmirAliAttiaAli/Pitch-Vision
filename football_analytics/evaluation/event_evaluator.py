"""
Event-Level Precision / Recall / F1 Evaluation Suite (Member 4 — Section 8).

Supports:
1. Pass-spotting evaluation with 1-to-1 temporal tolerance matching (±tolerance_sec),
   optional team/actor matching, and per-category breakdown (short/medium/long,
   progressive, completed/interception/incomplete).
2. Experimental offside evaluation reporting Precision, Recall, F1 on decisive calls
   while explicitly separating the `ambiguous_uncertain` category.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from football_analytics.schemas import OffsideEvent, PassEvent


@dataclass
class EventMetrics:
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    mean_time_error_sec: Optional[float] = None


@dataclass
class OffsideEvaluationResult:
    decisive_metrics: EventMetrics
    total_ground_truth: int
    total_predicted: int
    ambiguous_predicted: int
    ambiguous_rate: float
    confusion: Dict[str, Dict[str, int]] = field(default_factory=dict)


def _compute_prf(tp: int, fp: int, fn: int, errors: Optional[List[float]] = None) -> EventMetrics:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mean_err = (sum(errors) / len(errors)) if errors else None
    return EventMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        mean_time_error_sec=round(mean_err, 3) if mean_err is not None else None,
    )


def _as_dict(ev: Any) -> Dict[str, Any]:
    return ev.to_dict() if hasattr(ev, "to_dict") else dict(ev)


def _match_pairs(pairs: List[Tuple[float, int, int]]) -> List[Tuple[int, int, float]]:
    """Maximum-cardinality matching; prefer close candidates deterministically."""
    candidates: Dict[int, List[Tuple[float, int]]] = {}
    for dt, pi, gi in sorted(pairs):
        candidates.setdefault(pi, []).append((dt, gi))
    assigned: Dict[int, Tuple[int, float]] = {}

    def assign(pi: int, visited: set[int]) -> bool:
        for dt, gi in candidates[pi]:
            if gi in visited:
                continue
            visited.add(gi)
            if gi not in assigned or assign(assigned[gi][0], visited):
                assigned[gi] = (pi, dt)
                return True
        return False

    for pi in sorted(candidates):
        assign(pi, set())
    return [(pi, gi, dt) for gi, (pi, dt) in sorted(assigned.items())]


def _same_context(p: Dict[str, Any], g: Dict[str, Any], keys: Sequence[str]) -> bool:
    return all(p.get(k) is None or g.get(k) is None or p[k] == g[k] for k in keys)


def evaluate_pass_events(
    predicted: Sequence[PassEvent | Dict[str, Any]],
    ground_truth: Sequence[PassEvent | Dict[str, Any]],
    *,
    time_tolerance_sec: float = 1.0,
    require_same_team: bool = True,
    require_same_actor: bool = False,
) -> Dict[str, Any]:
    """
    Match predicted passes 1-to-1 against ground-truth passes within `time_tolerance_sec`
    (maximum-cardinality matching) and compute overall + per-class Precision/Recall/F1.
    """
    preds = [_as_dict(p) for p in predicted]
    gts = [_as_dict(g) for g in ground_truth]
    if time_tolerance_sec < 0:
        raise ValueError("time_tolerance_sec must be non-negative.")

    # Build candidate match pairs sorted by |start_time_pred - start_time_gt|
    pairs: List[Tuple[float, int, int]] = []
    for pi, p in enumerate(preds):
        pt = float(p.get("start_time", 0.0))
        for gi, g in enumerate(gts):
            gt = float(g.get("start_time", 0.0))
            dt = abs(pt - gt)
            if dt > time_tolerance_sec:
                continue
            if not _same_context(p, g, ("match_id",)):
                continue
            if require_same_team and p.get("team_id") != g.get("team_id"):
                continue
            if require_same_actor and p.get("actor_track_id") != g.get("actor_track_id"):
                continue
            pairs.append((dt, pi, gi))

    matched_pairs = _match_pairs(pairs)

    overall = _compute_prf(
        tp=len(matched_pairs),
        fp=len(preds) - len(matched_pairs),
        fn=len(gts) - len(matched_pairs),
        errors=[dt for _, _, dt in matched_pairs],
    )

    # Breakdown by pass_length_class and outcome
    by_length: Dict[str, Dict[str, Any]] = {}
    for cls_name in ("short", "medium", "long"):
        p_sub = [p for p in preds if p.get("pass_length_class") == cls_name]
        g_sub = [g for g in gts if g.get("pass_length_class") == cls_name]
        tp_c = sum(
            1
            for pi, gi, _ in matched_pairs
            if preds[pi].get("pass_length_class") == cls_name
            and gts[gi].get("pass_length_class") == cls_name
        )
        by_length[cls_name] = asdict(_compute_prf(tp_c, len(p_sub) - tp_c, len(g_sub) - tp_c))

    by_outcome: Dict[str, Dict[str, Any]] = {}
    for out_name in ("completed", "interception", "incomplete", "contested"):
        p_sub = [p for p in preds if p.get("outcome") == out_name]
        g_sub = [g for g in gts if g.get("outcome") == out_name]
        tp_c = sum(
            1
            for pi, gi, _ in matched_pairs
            if preds[pi].get("outcome") == out_name and gts[gi].get("outcome") == out_name
        )
        by_outcome[out_name] = asdict(_compute_prf(tp_c, len(p_sub) - tp_c, len(g_sub) - tp_c))

    # Progressive pass metrics
    p_prog = [p for p in preds if p.get("is_progressive")]
    g_prog = [g for g in gts if g.get("is_progressive")]
    tp_prog = sum(
        1
        for pi, gi, _ in matched_pairs
        if preds[pi].get("is_progressive") and gts[gi].get("is_progressive")
    )
    progressive = asdict(_compute_prf(tp_prog, len(p_prog) - tp_prog, len(g_prog) - tp_prog))

    return {
        "time_tolerance_sec": time_tolerance_sec,
        "overall": asdict(overall),
        "by_pass_length": by_length,
        "by_outcome": by_outcome,
        "progressive": progressive,
    }


def evaluate_offside_events(
    predicted: Sequence[OffsideEvent | Dict[str, Any]],
    ground_truth: Sequence[OffsideEvent | Dict[str, Any]],
    *,
    time_tolerance_sec: float = 0.75,
) -> OffsideEvaluationResult:
    """
    Evaluate experimental offside predictions against annotated situations,
    keeping `ambiguous_uncertain` explicitly separated from decisive offside/onside calls.
    """
    preds = [_as_dict(p) for p in predicted]
    gts = [_as_dict(g) for g in ground_truth]
    if time_tolerance_sec < 0:
        raise ValueError("time_tolerance_sec must be non-negative.")

    labels = ("offside", "onside", "ambiguous_uncertain")
    confusion: Dict[str, Dict[str, int]] = {
        gt_lbl: {p_lbl: 0 for p_lbl in labels} for gt_lbl in labels
    }

    pairs: List[Tuple[float, int, int]] = []
    for pi, p in enumerate(preds):
        pt = float(p.get("timestamp", 0.0))
        for gi, g in enumerate(gts):
            gt = float(g.get("timestamp", 0.0))
            dt = abs(pt - gt)
            if dt <= time_tolerance_sec and _same_context(p, g, ("match_id", "team_id", "target_track_id")):
                pairs.append((dt, pi, gi))

    pairs.sort(key=lambda x: x[0])
    matched_p: set[int] = set()
    matched_g: set[int] = set()

    tp = 0
    fp = 0
    fn = 0
    errors: List[float] = []

    for pi, gi, dt in _match_pairs(pairs):
        matched_p.add(pi)
        matched_g.add(gi)
        p_dec = str(preds[pi].get("decision", "ambiguous_uncertain")).strip().lower()
        g_dec = str(gts[gi].get("decision", "onside")).strip().lower()
        if g_dec in confusion and p_dec in confusion[g_dec]:
            confusion[g_dec][p_dec] += 1

        # Binary offside detection metrics (positive class = "offside", excluding ambiguous from FP)
        if g_dec == "offside" and p_dec == "offside":
            tp += 1
            errors.append(dt)
        elif g_dec == "onside" and p_dec == "offside":
            fp += 1
        elif g_dec == "offside" and p_dec != "offside":
            fn += 1

    # Unmatched predicted offsides count as FP; unmatched GT offsides count as FN
    for pi, p in enumerate(preds):
        if pi not in matched_p and str(p.get("decision", "")).strip().lower() == "offside":
            fp += 1
    for gi, g in enumerate(gts):
        if gi not in matched_g and str(g.get("decision", "")).strip().lower() == "offside":
            fn += 1

    amb_count = sum(
        1 for p in preds if str(p.get("decision", "")).strip().lower() == "ambiguous_uncertain"
    )
    amb_rate = (amb_count / len(preds)) if preds else 0.0

    return OffsideEvaluationResult(
        decisive_metrics=_compute_prf(tp, fp, fn, errors),
        total_ground_truth=len(gts),
        total_predicted=len(preds),
        ambiguous_predicted=amb_count,
        ambiguous_rate=round(amb_rate, 4),
        confusion=confusion,
    )


def format_evaluation_markdown(
    pass_eval: Optional[Dict[str, Any]],
    offside_eval: Optional[OffsideEvaluationResult] = None,
) -> str:
    """Format evaluation metrics as a clean Markdown report."""
    lines = ["# Member 4 — Event-Level Evaluation Report", ""]
    if pass_eval is not None:
        lines.extend(
            [
                "## Pass Spotting",
                "",
                "| Segment | TP | FP | FN | Precision | Recall | F1 |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        ov = pass_eval["overall"]
        lines.append(
            f"| **Overall** | {ov['tp']} | {ov['fp']} | {ov['fn']} | "
            f"{ov['precision']:.3f} | {ov['recall']:.3f} | {ov['f1']:.3f} |"
        )
        for name, m in pass_eval.get("by_pass_length", {}).items():
            lines.append(
                f"| Length: {name} | {m['tp']} | {m['fp']} | {m['fn']} | "
                f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} |"
            )
        for name, m in pass_eval.get("by_outcome", {}).items():
            lines.append(
                f"| Outcome: {name} | {m['tp']} | {m['fp']} | {m['fn']} | "
                f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} |"
            )
        prog = pass_eval.get("progressive")
        if prog:
            lines.append(
                f"| Progressive | {prog['tp']} | {prog['fp']} | {prog['fn']} | "
                f"{prog['precision']:.3f} | {prog['recall']:.3f} | {prog['f1']:.3f} |"
            )

    if offside_eval is not None:
        dm = offside_eval.decisive_metrics
        lines.extend(
            [
                "",
                "## Experimental Offside Estimation",
                "",
                f"- **Decisive Offside Precision / Recall / F1:** "
                f"{dm.precision:.3f} / {dm.recall:.3f} / {dm.f1:.3f} "
                f"(TP={dm.tp}, FP={dm.fp}, FN={dm.fn})",
                f"- **Ambiguous / Uncertain Calls:** {offside_eval.ambiguous_predicted} / "
                f"{offside_eval.total_predicted} ({offside_eval.ambiguous_rate * 100:.1f}%)",
            ]
        )

    return "\n".join(lines) + "\n"


def save_evaluation_json(
    pass_eval: Optional[Dict[str, Any]],
    offside_eval: Optional[OffsideEvaluationResult],
    path: str | Path,
) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {"pass_evaluation": pass_eval}
    if offside_eval is not None:
        payload["offside_evaluation"] = asdict(offside_eval)
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
