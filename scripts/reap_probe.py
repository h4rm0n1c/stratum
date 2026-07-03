#!/usr/bin/env python3
"""Probe a HF MoE checkpoint for Stratum REAP support."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stratum.reap.probe import probe_hf_model, write_probe_outputs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    summary = probe_hf_model(args.hf_model)
    write_probe_outputs(summary, args.out)
    print(json.dumps({
        "event": "reap_probe_done",
        "model": args.hf_model,
        "config_class": summary.get("config_class"),
        "architectures": summary.get("architectures"),
        "model_type": summary.get("model_type"),
        "text_model_type": summary.get("text_model_type"),
        "num_hidden_layers": summary.get("num_hidden_layers"),
        "num_experts": summary.get("num_experts"),
        "num_experts_per_tok": summary.get("num_experts_per_tok"),
        "hidden_size": summary.get("hidden_size"),
        "intermediate_size": summary.get("intermediate_size"),
        "moe_intermediate_size": summary.get("moe_intermediate_size"),
        "layer_count": summary.get("layer_count"),
        "router_gate_tensors": len(summary.get("router_gate_tensor_names", [])),
        "expert_tensors": len(summary.get("expert_tensor_names", [])),
        "adapter_compatibility": summary.get("adapter_compatibility"),
        "out": args.out,
    }), flush=True)


if __name__ == "__main__":
    main()
