"""REAP plan generation for Stratum-native MoE pruning."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stratum.reap.remap import build_router_remap, dropped_experts
from stratum.reap.scoring import ScoreWeights, score_layer_experts


_B_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[bB]")


@dataclass(frozen=True)
class PlanOptions:
    target_total_b: float | None = None
    target_active_b: float | None = None
    target_top_k: int | None = None
    target_num_experts: int | None = None
    drop_experts_per_layer: int | None = None
    strategy: str = "router_weighted_robust"
    weights: ScoreWeights = ScoreWeights()


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_stats_path(path: str | Path, filename: str) -> Path:
    p = Path(path)
    if p.is_dir():
        return p / filename
    return p


def _infer_source_total_b(model_name: str) -> float | None:
    matches = _B_RE.findall(model_name or "")
    if not matches:
        return None
    return float(matches[-1])


def infer_target_num_experts(
    *,
    num_experts: int,
    hf_model: str,
    options: PlanOptions,
) -> int:
    if options.target_num_experts is not None:
        keep = int(options.target_num_experts)
    elif options.drop_experts_per_layer is not None:
        keep = num_experts - int(options.drop_experts_per_layer)
    elif options.target_total_b is not None:
        source_total_b = _infer_source_total_b(hf_model)
        if source_total_b is None:
            raise ValueError(
                "cannot infer source parameter count from --hf-model; pass "
                "--target-num-experts or --drop-experts-per-layer"
            )
        keep = round(num_experts * float(options.target_total_b) / source_total_b)
    else:
        raise ValueError(
            "planner needs --target-num-experts, --drop-experts-per-layer, "
            "or --target-total-b with a model name containing e.g. 35B"
        )

    min_keep = int(options.target_top_k or 1)
    if keep < min_keep:
        raise ValueError(f"target keeps {keep} experts, but target_top_k={min_keep}")
    if keep >= num_experts:
        raise ValueError(f"target keeps {keep} experts, source only has {num_experts}")
    return keep


def make_plan(
    *,
    reap_stats: dict[str, Any],
    router_stats: dict[str, Any] | None,
    hf_model: str,
    options: PlanOptions,
) -> dict[str, Any]:
    num_layers = int(reap_stats["num_layers"])
    num_experts = int(reap_stats["num_experts"])
    source_top_k = int(reap_stats.get("num_experts_per_tok", 1))
    target_top_k = int(options.target_top_k or source_top_k)
    keep_count = infer_target_num_experts(
        num_experts=num_experts,
        hf_model=hf_model,
        options=options,
    )

    layers: dict[str, Any] = {}
    router_layers = (router_stats or {}).get("layers", {})
    for layer_idx in range(num_layers):
        layer_key = str(layer_idx)
        reap_layer = reap_stats["layers"][layer_key]
        router_layer = router_layers.get(layer_key)
        scores = score_layer_experts(
            reap_layer,
            router_layer=router_layer,
            num_experts=num_experts,
            source_top_k=source_top_k,
            target_top_k=target_top_k,
            weights=options.weights,
        )
        ranked = sorted(scores, key=lambda row: (-row["score"], row["expert"]))
        keep_experts = sorted(row["expert"] for row in ranked[:keep_count])
        layers[layer_key] = {
            "keep_experts": keep_experts,
            "drop_experts": dropped_experts(num_experts, keep_experts),
            "router_remap": build_router_remap(keep_experts),
            "score_rank": ranked,
        }

    return {
        "base_model": hf_model,
        "strategy": options.strategy,
        "target": {
            "approx_total_params_b": options.target_total_b,
            "active_params_b": options.target_active_b,
            "num_experts": keep_count,
            "num_experts_per_tok": target_top_k,
        },
        "source": {
            "num_experts": num_experts,
            "num_experts_per_tok": source_top_k,
            "num_layers": num_layers,
            "observed_sequences": reap_stats.get("observed_sequences", 0),
            "observed_tokens": reap_stats.get("observed_tokens", 0),
        },
        "weights": {
            "reap": options.weights.reap,
            "usage": options.weights.usage,
            "backup": options.weights.backup,
            "spike": options.weights.spike,
        },
        "layers": layers,
    }


def write_plan_outputs(plan: dict[str, Any], out: str | Path) -> tuple[Path, Path]:
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    report_path = out_path.with_name("reap_plan_report.md")
    report_path.write_text(render_plan_report(plan), encoding="utf-8")
    return out_path, report_path


def render_plan_report(plan: dict[str, Any]) -> str:
    lines = [
        "# REAP Plan Report",
        "",
        f"- Base model: `{plan['base_model']}`",
        f"- Strategy: `{plan['strategy']}`",
        f"- Source experts/top-k: `{plan['source']['num_experts']}` / `{plan['source']['num_experts_per_tok']}`",
        f"- Target experts/top-k: `{plan['target']['num_experts']}` / `{plan['target']['num_experts_per_tok']}`",
        f"- Observed tokens: `{plan['source'].get('observed_tokens', 0)}`",
        f"- Score weights: `{plan['weights']}`",
        "",
    ]
    for layer_key, layer in plan["layers"].items():
        kept = layer["keep_experts"]
        dropped = layer["drop_experts"]
        ranked = layer["score_rank"]
        lines.extend([
            f"## Layer {layer_key}",
            "",
            f"- Keep {len(kept)} experts: `{kept}`",
            f"- Drop {len(dropped)} experts: `{dropped}`",
            "",
            "| rank | expert | score | clipped_reap | raw_reap | freq | backup | spike_dep |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for rank, row in enumerate(ranked[: min(12, len(ranked))], start=1):
            lines.append(
                f"| {rank} | {row['expert']} | {row['score']:.6g} | "
                f"{row['clipped_reap']:.6g} | {row['reap']:.6g} | "
                f"{row['expert_frequency']} | {row['rank_backup_count']} | "
                f"{row['spike_dependency']:.4g} |"
            )
        if dropped:
            lines.extend(["", "Lowest kept/dropped boundary:"])
            boundary = ranked[max(0, len(kept) - 3): len(kept) + 3]
            for row in boundary:
                status = "keep" if row["expert"] in kept else "drop"
                lines.append(
                    f"- {status} expert {row['expert']}: score={row['score']:.6g}, "
                    f"clipped_reap={row['clipped_reap']:.6g}, "
                    f"backup={row['rank_backup_count']}, spike_dep={row['spike_dependency']:.4g}"
                )
        lines.append("")
    return "\n".join(lines) + "\n"
