"""Inspectable REAP expert scoring.

The base signal follows REAP: router-weighted expert activation norm.  Stratum
adds two conservative diagnostics for the local 35B-on-mixed-GPU workflow:
clipped REAP avoids letting a few norm spikes dominate, and rank-backup counts
preserve experts that repeatedly appear just outside the active top-k.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _as_float_list(values: list[Any], n: int, default: float = 0.0) -> list[float]:
    out = [float(v) for v in (values or [])[:n]]
    if len(out) < n:
        out.extend([default] * (n - len(out)))
    return out


def _as_int_list(values: list[Any], n: int, default: int = 0) -> list[int]:
    out = [int(v) for v in (values or [])[:n]]
    if len(out) < n:
        out.extend([default] * (n - len(out)))
    return out


def _max_normalize(values: list[float]) -> list[float]:
    max_value = max((abs(v) for v in values), default=0.0)
    if max_value <= 0.0:
        return [0.0 for _ in values]
    return [float(v) / max_value for v in values]


@dataclass(frozen=True)
class ScoreWeights:
    reap: float = 1.0
    usage: float = 0.10
    backup: float = 0.20
    spike: float = 0.15


def score_layer_experts(
    reap_layer: dict[str, Any],
    *,
    router_layer: dict[str, Any] | None = None,
    num_experts: int,
    source_top_k: int,
    target_top_k: int,
    weights: ScoreWeights | None = None,
) -> list[dict[str, Any]]:
    """Return per-expert planner scores for one MoE layer."""

    weights = weights or ScoreWeights()
    freq = _as_int_list(reap_layer.get("expert_frequency", []), num_experts)
    raw_reap = _as_float_list(reap_layer.get("reap", []), num_experts)
    clipped_reap = _as_float_list(
        reap_layer.get("clipped_reap", raw_reap),
        num_experts,
    )
    spike_dependency = _as_float_list(
        reap_layer.get("spike_dependency", [1.0] * num_experts),
        num_experts,
        default=1.0,
    )

    router_layer = router_layer or {}
    rank_hist = router_layer.get("expert_rank_hist") or []
    backup_counts: list[float] = []
    backup_start = max(0, int(source_top_k))
    backup_stop = max(backup_start + 1, int(target_top_k))
    for expert in range(num_experts):
        ranks = rank_hist[expert] if expert < len(rank_hist) else []
        backup_counts.append(float(sum(int(v) for v in ranks[backup_start:backup_stop])))

    norm_reap = _max_normalize(clipped_reap)
    norm_usage = _max_normalize([float(v) for v in freq])
    norm_backup = _max_normalize(backup_counts)
    spike_penalty = [max(0.0, min(10.0, v - 1.0)) for v in spike_dependency]

    rows: list[dict[str, Any]] = []
    for expert in range(num_experts):
        score = (
            weights.reap * norm_reap[expert]
            + weights.usage * norm_usage[expert]
            + weights.backup * norm_backup[expert]
            - weights.spike * spike_penalty[expert]
        )
        rows.append({
            "expert": expert,
            "score": float(score),
            "reap": float(raw_reap[expert]),
            "clipped_reap": float(clipped_reap[expert]),
            "expert_frequency": int(freq[expert]),
            "rank_backup_count": int(backup_counts[expert]),
            "spike_dependency": float(spike_dependency[expert]),
            "components": {
                "normalized_clipped_reap": float(norm_reap[expert]),
                "normalized_usage": float(norm_usage[expert]),
                "normalized_rank_backup": float(norm_backup[expert]),
                "spike_penalty": float(spike_penalty[expert]),
            },
        })
    return rows
