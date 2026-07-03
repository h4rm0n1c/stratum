"""Forward-only router/expert observation for REAP-style MoE pruning.

REAP is router-weighted expert activation pruning.  Router telemetry is useful
for diagnosis and later A3B->A4B planning, but the pruning saliency is the
router-weighted norm of expert outputs for routed tokens.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

try:
    from transformers.modeling_outputs import CausalLMOutputWithPast
except ModuleNotFoundError:  # pragma: no cover - host unit tests may not install transformers.
    class CausalLMOutputWithPast:  # type: ignore[no-redef]
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)


def _zeros(n: int) -> list[float]:
    return [0.0 for _ in range(n)]


def _zeros_int(n: int) -> list[int]:
    return [0 for _ in range(n)]


@dataclass
class RouterStatsAccumulator:
    """Accumulate per-layer, per-expert router statistics on CPU."""

    model: str
    num_layers: int
    num_experts: int
    num_experts_per_tok: int
    router_topk_capture: int
    dtype_observed: str = "unknown"

    def __post_init__(self) -> None:
        if self.num_layers <= 0:
            raise ValueError("num_layers must be > 0")
        if self.num_experts <= 0:
            raise ValueError("num_experts must be > 0")
        if self.router_topk_capture <= 0:
            raise ValueError("router_topk_capture must be > 0")
        self.router_topk_capture = min(self.router_topk_capture, self.num_experts)
        self.observed_sequences = 0
        self.observed_tokens = 0
        self.layers: dict[int, dict[str, Any]] = {
            idx: self._new_layer()
            for idx in range(self.num_layers)
        }

    def _new_layer(self) -> dict[str, Any]:
        return {
            "expert_token_count": _zeros_int(self.num_experts),
            "expert_prob_mass": _zeros(self.num_experts),
            "expert_prob_sq_mass": _zeros(self.num_experts),
            "expert_top1_count": _zeros_int(self.num_experts),
            "expert_topk_count": _zeros_int(self.num_experts),
            "expert_rank_hist": [
                _zeros_int(self.router_topk_capture)
                for _ in range(self.num_experts)
            ],
            "router_entropy_sum": 0.0,
            "router_margin_sum": _zeros(self.num_experts),
            "observed_tokens": 0,
        }

    @torch.no_grad()
    def update(
        self,
        router_logits: list[torch.Tensor] | tuple[torch.Tensor, ...],
        *,
        sequences: int = 0,
        active_top_k: int | None = None,
    ) -> None:
        """Update stats from one pipeline forward's per-layer router logits."""

        active_k = min(active_top_k or self.num_experts_per_tok, self.router_topk_capture)
        if len(router_logits) != self.num_layers:
            raise ValueError(
                f"expected {self.num_layers} router-logit tensors, got {len(router_logits)}"
            )
        if sequences:
            self.observed_sequences += int(sequences)

        batch_tokens = None
        for layer_idx, logits in enumerate(router_logits):
            if logits.ndim != 2:
                raise ValueError(
                    f"layer {layer_idx} router logits must be 2D, got shape {tuple(logits.shape)}"
                )
            if logits.shape[-1] != self.num_experts:
                raise ValueError(
                    f"layer {layer_idx} router logits last dim {logits.shape[-1]} "
                    f"!= num_experts {self.num_experts}"
                )
            probs = torch.softmax(logits.detach().float().cpu(), dim=-1)
            tokens = int(probs.shape[0])
            if batch_tokens is None:
                batch_tokens = tokens
                self.observed_tokens += tokens
            layer = self.layers[layer_idx]
            layer["observed_tokens"] += tokens

            prob_mass = probs.sum(dim=0)
            prob_sq_mass = (probs * probs).sum(dim=0)
            for expert, value in enumerate(prob_mass.tolist()):
                layer["expert_prob_mass"][expert] += float(value)
            for expert, value in enumerate(prob_sq_mass.tolist()):
                layer["expert_prob_sq_mass"][expert] += float(value)

            top_vals, top_idx = torch.topk(probs, k=self.router_topk_capture, dim=-1)
            top1 = top_idx[:, 0]
            top1_counts = torch.bincount(top1, minlength=self.num_experts)
            for expert, count in enumerate(top1_counts.tolist()):
                layer["expert_top1_count"][expert] += int(count)

            active_idx = top_idx[:, :active_k].reshape(-1)
            active_counts = torch.bincount(active_idx, minlength=self.num_experts)
            for expert, count in enumerate(active_counts.tolist()):
                layer["expert_token_count"][expert] += int(count)

            topk_counts = torch.bincount(top_idx.reshape(-1), minlength=self.num_experts)
            for expert, count in enumerate(topk_counts.tolist()):
                layer["expert_topk_count"][expert] += int(count)

            for rank in range(self.router_topk_capture):
                rank_counts = torch.bincount(top_idx[:, rank], minlength=self.num_experts)
                for expert, count in enumerate(rank_counts.tolist()):
                    layer["expert_rank_hist"][expert][rank] += int(count)

            entropy = -(probs * torch.clamp(probs, min=1e-30).log()).sum(dim=-1)
            layer["router_entropy_sum"] += float(entropy.sum().item())

            if self.router_topk_capture >= 2:
                margins = top_vals[:, 0] - top_vals[:, 1]
                margin_sum = torch.zeros(self.num_experts, dtype=torch.float32)
                margin_sum.scatter_add_(0, top1, margins)
                for expert, value in enumerate(margin_sum.tolist()):
                    layer["router_margin_sum"][expert] += float(value)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "dtype_observed": self.dtype_observed,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "router_topk_capture": self.router_topk_capture,
            "observed_sequences": self.observed_sequences,
            "observed_tokens": self.observed_tokens,
            "layers": {str(idx): data for idx, data in self.layers.items()},
        }


@dataclass
class ReapStatsAccumulator:
    """Accumulate canonical REAP pruning metrics on CPU.

    This mirrors the pruning-only state used by Cerebras REAP, but keeps sums
    and counts directly instead of an OnlineStatsTracker dependency:
    ``reap[e] = weighted_ean_sum[e] / expert_frequency[e]``.
    """

    model: str
    num_layers: int
    num_experts: int
    num_experts_per_tok: int
    router_topk_capture: int
    dtype_observed: str = "unknown"

    def __post_init__(self) -> None:
        if self.num_layers <= 0:
            raise ValueError("num_layers must be > 0")
        if self.num_experts <= 0:
            raise ValueError("num_experts must be > 0")
        self.router_topk_capture = min(max(1, self.router_topk_capture), self.num_experts)
        self.observed_sequences = 0
        self.observed_tokens = 0
        self.layers: dict[int, dict[str, Any]] = {
            idx: self._new_layer()
            for idx in range(self.num_layers)
        }

    def _new_layer(self) -> dict[str, Any]:
        return {
            "total_tokens": 0,
            "expert_frequency": _zeros_int(self.num_experts),
            "pairwise_expert_frequency": [
                _zeros_int(self.num_experts)
                for _ in range(self.num_experts)
            ],
            "ean_sum": _zeros(self.num_experts),
            "weighted_ean_sum": _zeros(self.num_experts),
            "clipped_ean_sum": _zeros(self.num_experts),
            "clipped_weighted_ean_sum": _zeros(self.num_experts),
            "weighted_expert_frequency_sum": _zeros(self.num_experts),
            "norm_clip_threshold": _zeros(self.num_experts),
            "norm_clip_count": _zeros_int(self.num_experts),
            "max_activations": _zeros(self.num_experts),
        }

    def update(
        self,
        observations: list[dict[str, Any]] | tuple[dict[str, Any], ...],
        *,
        sequences: int = 0,
    ) -> None:
        if sequences:
            self.observed_sequences += int(sequences)
        for observation in observations:
            layer_idx = int(observation["layer_idx"])
            if layer_idx not in self.layers:
                raise ValueError(f"unexpected REAP observation layer {layer_idx}")
            layer = self.layers[layer_idx]
            tokens = int(observation.get("total_tokens", 0))
            layer["total_tokens"] += tokens
            self.observed_tokens += tokens

            for key in (
                "expert_frequency",
                "ean_sum",
                "weighted_ean_sum",
                "clipped_ean_sum",
                "clipped_weighted_ean_sum",
                "weighted_expert_frequency_sum",
                "norm_clip_threshold",
                "norm_clip_count",
                "max_activations",
            ):
                values = observation.get(key)
                if values is None and key in {
                    "clipped_ean_sum",
                    "clipped_weighted_ean_sum",
                    "norm_clip_threshold",
                    "norm_clip_count",
                }:
                    values = _zeros_int(self.num_experts) if key == "norm_clip_count" else _zeros(self.num_experts)
                if values is None:
                    raise ValueError(f"REAP observation for layer {layer_idx} missing {key}")
                if len(values) != self.num_experts:
                    raise ValueError(
                        f"REAP observation {key} length {len(values)} != {self.num_experts}"
                    )
                if key in {"max_activations", "norm_clip_threshold"}:
                    for i, value in enumerate(values):
                        layer[key][i] = max(float(layer[key][i]), float(value))
                elif key in {"expert_frequency", "norm_clip_count"}:
                    for i, value in enumerate(values):
                        layer[key][i] += int(value)
                else:
                    for i, value in enumerate(values):
                        layer[key][i] += float(value)

            matrix = observation.get("pairwise_expert_frequency")
            if matrix is None:
                freq = [int(v) for v in observation["expert_frequency"]]
                matrix = [[a + b for b in freq] for a in freq]
            if len(matrix) != self.num_experts:
                raise ValueError("pairwise_expert_frequency has wrong row count")
            for row_idx, row in enumerate(matrix):
                if len(row) != self.num_experts:
                    raise ValueError("pairwise_expert_frequency has wrong column count")
                for col_idx, value in enumerate(row):
                    layer["pairwise_expert_frequency"][row_idx][col_idx] += int(value)

    def to_json_dict(self) -> dict[str, Any]:
        layers: dict[str, Any] = {}
        for idx, data in self.layers.items():
            freq = data["expert_frequency"]
            layers[str(idx)] = {
                **data,
                "ean_mean": [
                    (float(data["ean_sum"][i]) / freq[i]) if freq[i] else 0.0
                    for i in range(self.num_experts)
                ],
                "reap": [
                    (float(data["weighted_ean_sum"][i]) / freq[i]) if freq[i] else 0.0
                    for i in range(self.num_experts)
                ],
                "clipped_ean_mean": [
                    (float(data["clipped_ean_sum"][i]) / freq[i]) if freq[i] else 0.0
                    for i in range(self.num_experts)
                ],
                "clipped_reap": [
                    (float(data["clipped_weighted_ean_sum"][i]) / freq[i]) if freq[i] else 0.0
                    for i in range(self.num_experts)
                ],
                "spike_dependency": [
                    (
                        float(data["weighted_ean_sum"][i])
                        / max(float(data["clipped_weighted_ean_sum"][i]), 1e-12)
                    )
                    if freq[i] else 0.0
                    for i in range(self.num_experts)
                ],
            }
        return {
            "model": self.model,
            "dtype_observed": self.dtype_observed,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "router_topk_capture": self.router_topk_capture,
            "observed_sequences": self.observed_sequences,
            "observed_tokens": self.observed_tokens,
            "layers": layers,
        }


class ObserverPostfix(nn.Module):
    """Pipeline postfix that preserves observation side channels without lm_head."""

    def __init__(
        self,
        accumulator: RouterStatsAccumulator | None = None,
        reap_accumulator: ReapStatsAccumulator | None = None,
    ):
        super().__init__()
        self.accumulator = accumulator
        self.reap_accumulator = reap_accumulator
        self.last_router_logits: list[torch.Tensor] = []
        self.last_reap_observations: list[dict[str, Any]] = []

    def forward(self, input_data):
        hidden, _mask, _pos_ids, _pos_embeds, kwargs, labels, _lk = input_data
        router_logits = kwargs.get("_router_logits") or []
        self.last_router_logits = [
            tensor.detach()
            for tensor in router_logits
            if torch.is_tensor(tensor)
        ]
        self.last_reap_observations = list(kwargs.get("_reap_observations") or [])
        loss = hidden.sum() * 0.0
        return CausalLMOutputWithPast(loss=loss, logits=None)


def write_router_stats(accumulator: RouterStatsAccumulator, out: str | Path) -> Path:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(accumulator.to_json_dict(), indent=2) + "\n", encoding="utf-8")
    return path


def write_reap_stats(accumulator: ReapStatsAccumulator, out: str | Path) -> Path:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(accumulator.to_json_dict(), indent=2) + "\n", encoding="utf-8")
    return path
