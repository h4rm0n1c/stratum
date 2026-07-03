#!/usr/bin/env python3
"""Generate an inspectable REAP pruning plan from Stratum observation stats."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stratum.reap.plan import (  # noqa: E402
    PlanOptions,
    load_json,
    make_plan,
    resolve_stats_path,
    write_plan_outputs,
)
from stratum.reap.scoring import ScoreWeights  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True, help="Path to reap_stats.json or an observe output directory.")
    ap.add_argument("--router-stats", default=None, help="Path to router_stats.json. Defaults to sibling/dir file.")
    ap.add_argument("--hf-model", required=True)
    ap.add_argument("--target-total-b", type=float, default=None)
    ap.add_argument("--target-active-b", type=float, default=None)
    ap.add_argument("--target-top-k", type=int, default=None)
    ap.add_argument("--target-num-experts", type=int, default=None)
    ap.add_argument("--drop-experts-per-layer", type=int, default=None)
    ap.add_argument("--strategy", default="router_weighted_robust")
    ap.add_argument("--weight-reap", type=float, default=1.0)
    ap.add_argument("--weight-usage", type=float, default=0.10)
    ap.add_argument("--weight-backup", type=float, default=0.20)
    ap.add_argument("--weight-spike", type=float, default=0.15)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    stats_path = resolve_stats_path(args.stats, "reap_stats.json")
    router_path = (
        Path(args.router_stats)
        if args.router_stats
        else resolve_stats_path(args.stats, "router_stats.json")
    )
    reap_stats = load_json(stats_path)
    router_stats = load_json(router_path) if router_path.exists() else None
    if router_stats is None:
        print(json.dumps({
            "event": "reap_plan_warning",
            "warning": f"router stats not found at {router_path}; rank-backup bonus disabled",
        }), flush=True)

    options = PlanOptions(
        target_total_b=args.target_total_b,
        target_active_b=args.target_active_b,
        target_top_k=args.target_top_k,
        target_num_experts=args.target_num_experts,
        drop_experts_per_layer=args.drop_experts_per_layer,
        strategy=args.strategy,
        weights=ScoreWeights(
            reap=args.weight_reap,
            usage=args.weight_usage,
            backup=args.weight_backup,
            spike=args.weight_spike,
        ),
    )
    print(json.dumps({
        "event": "reap_plan_start",
        "stats": str(stats_path),
        "router_stats": str(router_path) if router_stats is not None else None,
        "hf_model": args.hf_model,
        "strategy": args.strategy,
    }), flush=True)
    plan = make_plan(
        reap_stats=reap_stats,
        router_stats=router_stats,
        hf_model=args.hf_model,
        options=options,
    )
    plan_path, report_path = write_plan_outputs(plan, args.out)
    print(json.dumps({
        "event": "reap_plan_done",
        "plan": str(plan_path),
        "report": str(report_path),
        "layers": len(plan["layers"]),
        "target_num_experts": plan["target"]["num_experts"],
        "target_top_k": plan["target"]["num_experts_per_tok"],
    }), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"event": "reap_plan_error", "error": str(exc)}), file=sys.stderr, flush=True)
        raise
