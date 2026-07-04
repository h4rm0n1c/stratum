#!/usr/bin/env python3
"""Forward-only Stratum observer for REAP MoE calibration."""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
import time
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from stratum import build_pipeline
from stratum.output import set_verbose
from stratum.reap import (
    ObserverPostfix,
    ReapStatsAccumulator,
    RouterStatsAccumulator,
    write_reap_stats,
    write_router_stats,
)
from stratum.utils import get_device_info


def init_empty_weights_context():
    try:
        from transformers.modeling_utils import init_empty_weights
        return init_empty_weights()
    except ImportError:
        from accelerate import init_empty_weights
        return init_empty_weights()


class PretokJsonlDataset(torch.utils.data.Dataset):
    def __init__(self, path: str, max_seq_len: int, num_samples: int):
        self.rows = []
        self.counts_by_source: dict[str, int] = {}
        self.counts_by_bucket: dict[str, int] = {}
        self.skipped_too_long = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                n = len(row["input_ids"])
                if max_seq_len and n > max_seq_len:
                    self.skipped_too_long += 1
                    continue
                source = str(row.get("source") or row.get("magpie", {}).get("source") or "unknown")
                bucket = str(row.get("bucket") or row.get("magpie", {}).get("bucket") or "unknown")
                self.counts_by_source[source] = self.counts_by_source.get(source, 0) + 1
                self.counts_by_bucket[bucket] = self.counts_by_bucket.get(bucket, 0) + 1
                self.rows.append({
                    "input_ids": row["input_ids"],
                    "attention_mask": row.get("attention_mask", [1] * n),
                    "labels": row.get("labels", [-100] * n),
                })
                if num_samples and len(self.rows) >= num_samples:
                    break
        if not self.rows:
            raise RuntimeError(f"no calibration rows loaded from {path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        return {
            "input_ids": torch.tensor(row["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(row["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(row["labels"], dtype=torch.long),
        }


def collate_one(batch):
    from torch.nn.utils.rnn import pad_sequence

    return {
        "input_ids": pad_sequence([b["input_ids"] for b in batch], batch_first=True, padding_value=0),
        "attention_mask": pad_sequence([b["attention_mask"] for b in batch], batch_first=True, padding_value=0),
        "labels": pad_sequence([b["labels"] for b in batch], batch_first=True, padding_value=-100),
    }


def _safe_cache_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "model"


def _text_config(config):
    return getattr(config, "text_config", None) or config


def _compatible_model_arg(model_arg: str, config) -> None:
    text_config = _text_config(config)
    model_type = getattr(text_config, "model_type", "")
    if model_type == "qwen3_5_moe" and model_arg == "qwen3-moe":
        raise ValueError(
            "--model qwen3-moe is the wrong adapter for Qwen3.5/Ornith. "
            "Use --model ornith-1.0-35b or --model qwen3.5-moe."
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ornith-1.0-35b")
    ap.add_argument("--hf-model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--data-manifest", default=None, help="Optional calibration dataset manifest path to copy into output.")
    ap.add_argument("--tensor-split", type=float, nargs="+", default=None)
    ap.add_argument("--device-ids", type=int, nargs="+", default=None)
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-samples", type=int, default=4096)
    ap.add_argument("--router-topk-capture", type=int, default=8)
    ap.add_argument("--nf4-cache-dir", default="/workspace/cache/nf4-frozen")
    ap.add_argument("--nf4-min-numel", type=int, default=4096)
    ap.add_argument("--no-nf4", action="store_true")
    ap.add_argument("--no-low-rss-nf4-build", action="store_true")
    ap.add_argument("--reap-token-chunk-size", type=int, default=2048)
    ap.add_argument(
        "--reap-norm-clip-multiplier",
        type=float,
        default=8.0,
        help=(
            "Record clipped REAP saliency with expert-output norms capped at "
            "max(mean_norm, median_norm * multiplier). Set <=0 to disable clipped stats."
        ),
    )
    ap.add_argument("--renormalize-router-weights", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    set_verbose(args.verbose)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    events_path = out / "events.jsonl"

    def event(data: dict) -> None:
        with events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(data) + "\n")
        print(json.dumps(data), flush=True)

    devices = get_device_info()
    if not devices:
        raise RuntimeError("no CUDA devices found")
    if args.device_ids is None:
        args.device_ids = list(range(len(args.tensor_split or devices)))

    hf_attn_impl = "eager"
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(args.hf_model, trust_remote_code=True)
    _compatible_model_arg(args.model, config)
    config.use_cache = False
    config._attn_implementation = hf_attn_impl
    config.torch_dtype = torch.float16
    text_config = _text_config(config)
    num_layers = int(getattr(text_config, "num_hidden_layers"))
    num_experts = int(getattr(text_config, "num_experts"))
    num_experts_per_tok = int(getattr(text_config, "num_experts_per_tok"))

    low_rss = not args.no_low_rss_nf4_build
    if low_rss:
        with init_empty_weights_context():
            hf_model = AutoModelForCausalLM.from_config(
                config,
                trust_remote_code=True,
                dtype=torch.float16,
                attn_implementation=hf_attn_impl,
            )
        if hasattr(hf_model, "tie_weights"):
            hf_model.tie_weights()
        hf_model.name_or_path = args.hf_model
    else:
        hf_model = AutoModelForCausalLM.from_pretrained(
            args.hf_model,
            trust_remote_code=True,
            dtype=torch.float16,
            device_map="cpu",
            low_cpu_mem_usage=True,
            attn_implementation=hf_attn_impl,
        )
    for param in hf_model.parameters():
        param.requires_grad_(False)

    router_acc = RouterStatsAccumulator(
        model=args.hf_model,
        num_layers=num_layers,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        router_topk_capture=args.router_topk_capture,
        dtype_observed="nf4_runtime" if not args.no_nf4 else "fp16_runtime",
    )
    reap_acc = ReapStatsAccumulator(
        model=args.hf_model,
        num_layers=num_layers,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        router_topk_capture=args.router_topk_capture,
        dtype_observed="nf4_runtime" if not args.no_nf4 else "fp16_runtime",
    )
    observe_postfix = ObserverPostfix(router_acc, reap_acc)
    nf4_cache_dir = None
    if not args.no_nf4 and args.nf4_cache_dir:
        nf4_cache_dir = str(Path(args.nf4_cache_dir) / _safe_cache_component(args.hf_model))

    event({
        "event": "reap_observe_build_start",
        "model": args.model,
        "hf_model": args.hf_model,
        "num_layers": num_layers,
        "num_experts": num_experts,
        "num_experts_per_tok": num_experts_per_tok,
    })
    pipeline = build_pipeline(
        args.model,
        hf_model,
        tensor_split=args.tensor_split,
        device_ids=args.device_ids,
        use_nf4=not args.no_nf4,
        nf4_cache_dir=nf4_cache_dir,
        nf4_scope="all",
        nf4_min_numel=args.nf4_min_numel,
        checkpoint_decoder_layer=False,
        stage_memory_limit_gib=1.0,
        prefetch_nf4=True,
        offload_stage_inputs=False,
        hf_model_name_or_path=args.hf_model,
        dense_attention_masks=False,
        output_router_logits=True,
        output_reap_observations=True,
        reap_router_topk_capture=args.router_topk_capture,
        reap_renormalize_router_weights=args.renormalize_router_weights,
        reap_token_chunk_size=args.reap_token_chunk_size,
        reap_norm_clip_multiplier=args.reap_norm_clip_multiplier,
        postfix_override=observe_postfix,
        verbose=args.verbose,
    )
    pipeline.eval()

    input_device = pipeline.stages[0].device_id if pipeline.stages else args.device_ids[0]
    ds = PretokJsonlDataset(args.data, args.max_seq_len, args.num_samples)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_one, num_workers=0)

    event({"event": "reap_observe_forward_start", "rows": len(ds)})
    total_tokens = 0
    loop_t0 = time.perf_counter()
    batch_t0 = loop_t0
    with torch.inference_mode():
        for step, batch in enumerate(dl, start=1):
            input_ids = batch["input_ids"].cuda(input_device)
            attention_mask = batch["attention_mask"].cuda(input_device)
            with nullcontext():
                pipeline(input_ids=input_ids, attention_mask=attention_mask, labels=None)
            dt = time.perf_counter() - batch_t0
            tokens = int(input_ids.numel())
            total_tokens += tokens
            router_acc.update(
                observe_postfix.last_router_logits,
                sequences=int(input_ids.shape[0]),
                active_top_k=num_experts_per_tok,
            )
            reap_acc.update(
                observe_postfix.last_reap_observations,
                sequences=0,
            )
            tps = round(tokens / dt, 1) if dt > 0 else 0
            event({
                "event": "reap_observe_batch",
                "step": step,
                "sequences": int(input_ids.shape[0]),
                "tokens": tokens,
                "tokens_per_sec": tps,
                "elapsed_sec": round(dt, 2),
            })
            # Live TPS display on stderr (doesn't pollute JSONL stdout).
            cum_sec = round(time.perf_counter() - loop_t0, 1)
            cum_tps = round(total_tokens / cum_sec, 1) if cum_sec > 0 else 0
            print(
                f"step {step}  |  {tokens} tok  |  "
                f"{tps} tok/s  |  avg {cum_tps} tok/s  |  "
                f"{cum_sec}s elapsed",
                file=sys.stderr, flush=True,
            )
            batch_t0 = time.perf_counter()

    # REAP observations arrive once per MoE layer, so the accumulator's raw
    # token counter is layer-visit count.  The top-level file metadata should
    # report calibration corpus tokens, matching router stats and events.
    reap_acc.observed_sequences = router_acc.observed_sequences
    reap_acc.observed_tokens = router_acc.observed_tokens
    router_path = write_router_stats(router_acc, out / "router_stats.json")
    reap_path = write_reap_stats(reap_acc, out / "reap_stats.json")
    total_dt = time.perf_counter() - loop_t0
    manifest = {
        "event": "reap_observe_done",
        "model": args.model,
        "hf_model": args.hf_model,
        "router_stats": str(router_path),
        "reap_stats": str(reap_path),
        "observed_sequences": router_acc.observed_sequences,
        "observed_tokens": router_acc.observed_tokens,
        "elapsed_sec": round(total_dt, 2),
        "tokens_per_sec": round(total_tokens / total_dt, 1) if total_dt > 0 else 0,
        "reap_norm_clip_multiplier": args.reap_norm_clip_multiplier,
        "data": args.data,
        "data_manifest": args.data_manifest,
        "data_counts_by_source": ds.counts_by_source,
        "data_counts_by_bucket": ds.counts_by_bucket,
        "data_skipped_too_long": ds.skipped_too_long,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    event(manifest)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"event": "reap_observe_error", "error": str(exc)}), file=sys.stderr, flush=True)
        raise
