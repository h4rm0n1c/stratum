"""MoE utilities: router logit capture and auxiliary load-balancing loss.

Ported from roundpipe/models/qwen3_moe.py and HF transformers.

Three utilities:
  1. ``patch_moe_block_for_packing(module)`` — wraps Lfm2MoeSparseMoeBlock so
     its forward accepts 2D packed hidden states (unsqueeze/squeeze).  Must be
     called whenever sample packing is active regardless of router logging.
  2. ``patch_moe_block_for_router_logits(module)`` — calls
     patch_moe_block_for_packing then also monkey-patches each block to record
     router logits as side-channel state for auxiliary load-balancing loss.
  3. ``load_balancing_loss_func(router_logits, num_experts, top_k)`` —
     computes the Switch Transformer auxiliary load-balancing loss.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from stratum.peer import to_device


_MOE_BLOCK_CLASSES = (
    ("transformers.models.lfm2_moe.modeling_lfm2_moe", "Lfm2MoeSparseMoeBlock"),
    ("transformers.models.qwen3_moe.modeling_qwen3_moe", "Qwen3MoeSparseMoeBlock"),
    ("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe", "Qwen3_5MoeSparseMoeBlock"),
    ("transformers.models.qwen3_next.modeling_qwen3_next", "Qwen3NextSparseMoeBlock"),
    ("transformers.models.qwen4_exp.modeling_qwen4_exp", "Qwen4ExpTextSparseMoeBlock"),
    ("transformers.models.qwen4_moe.modeling_qwen4_moe", "Qwen4MoeTextSparseMoeBlock"),
)


def _collect_moe_block_types() -> list:
    """Return available MoE block types from installed transformers."""
    import importlib

    types = []
    for module_name, class_name in _MOE_BLOCK_CLASSES:
        try:
            cls = getattr(importlib.import_module(module_name), class_name, None)
        except ImportError:
            continue
        if cls is not None:
            types.append(cls)
    return types


def _get_router(block: nn.Module) -> nn.Module | None:
    return getattr(block, "gate", None) or getattr(block, "router", None)


def _get_experts(block: nn.Module) -> nn.ModuleList | list[nn.Module] | nn.Module | None:
    experts = getattr(block, "experts", None)
    if experts is None:
        return None
    if hasattr(experts, "__iter__"):
        return experts
    if hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
        return experts
    return None


def _get_num_experts(block: nn.Module) -> int:
    for name in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"):
        value = getattr(block, name, None)
        if value is not None:
            return int(value)
    experts = _get_experts(block)
    if experts is not None:
        if hasattr(experts, "num_experts"):
            return int(experts.num_experts)
        if hasattr(experts, "gate_up_proj"):
            return int(experts.gate_up_proj.shape[0])
        return len(experts)
    router = _get_router(block)
    if router is not None and hasattr(router, "out_features"):
        return int(router.out_features)
    raise ValueError(f"cannot determine expert count for {block.__class__.__name__}")


def _get_top_k(block: nn.Module) -> int:
    for name in ("num_experts_per_tok", "top_k", "k", "moe_k"):
        value = getattr(block, name, None)
        if value is not None:
            return int(value)
    config = getattr(block, "config", None)
    if config is not None:
        for name in ("num_experts_per_tok", "top_k", "k", "moe_k"):
            value = getattr(config, name, None)
            if value is not None:
                return int(value)
    router = _get_router(block)
    if router is not None:
        for name in ("num_experts_per_tok", "top_k", "k", "moe_k"):
            value = getattr(router, name, None)
            if value is not None:
                return int(value)
    raise ValueError(f"cannot determine top-k for {block.__class__.__name__}")


def _call_router(router: nn.Module, flat_hidden: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    try:
        output = router(flat_hidden)
    except (TypeError, ValueError):
        output = router(hidden_states)
    if isinstance(output, tuple):
        num_experts = None
        if hasattr(router, "out_features"):
            num_experts = int(router.out_features)
        elif hasattr(router, "weight") and getattr(router.weight, "ndim", 0) >= 2:
            num_experts = int(router.weight.shape[0])
        for item in output:
            if (
                isinstance(item, torch.Tensor)
                and item.ndim >= 2
                and item.is_floating_point()
                and num_experts is not None
                and int(item.shape[-1]) == num_experts
            ):
                output = item
                break
        else:
            # Qwen-style gates return (logits, scores, indices). Without
            # weight metadata the supported convention is logits first;
            # choosing the final integer indices corrupts REAP observations.
            first = output[0] if output else None
            if not (isinstance(first, torch.Tensor) and first.ndim >= 2 and first.is_floating_point()):
                raise ValueError("router tuple must expose floating-point logits first or declare its expert dimension")
            output = first
    return output.reshape(-1, output.shape[-1])


def _run_expert(experts: nn.ModuleList | list[nn.Module] | nn.Module, expert_idx: int, hidden: torch.Tensor) -> torch.Tensor:
    if hasattr(experts, "__iter__"):
        return experts[expert_idx](hidden)  # type: ignore[index]
    if hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
        gate_up = F.linear(hidden, experts.gate_up_proj[expert_idx])
        gate, up = gate_up.chunk(2, dim=-1)
        act_fn = getattr(experts, "act_fn", F.silu)
        return F.linear(act_fn(gate) * up, experts.down_proj[expert_idx])
    raise RuntimeError(f"unsupported expert container {experts.__class__.__name__}")


def _to_float_list(tensor: torch.Tensor) -> list[float]:
    return [float(v) for v in tensor.detach().cpu().tolist()]


def _to_int_list(tensor: torch.Tensor) -> list[int]:
    return [int(v) for v in tensor.detach().cpu().tolist()]


def patch_moe_block_for_packing(module: nn.Module) -> int:
    """Wrap MoE sparse blocks so their forward accepts 2D packed hidden states.

    Lfm2MoeSparseMoeBlock.forward expects 3D (batch, seq, hidden) but in
    sample-packing mode hidden_states arrives as 2D (total_tokens, hidden).
    This wrapper unsqueezes to 3D before the block and squeezes back after.
    No-op for blocks already patched by patch_moe_block_for_router_logits.

    Must be called whenever packing is active, regardless of router logging.
    Returns the number of blocks newly wrapped.
    """
    _moe_block_types = _collect_moe_block_types()
    if not _moe_block_types:
        return 0

    patched = 0
    for sub in module.modules():
        if not any(isinstance(sub, t) for t in _moe_block_types):
            continue
        if getattr(sub, "_router_patched", False) or getattr(sub, "_packing_patched", False):
            continue
        orig_forward = sub.forward

        def _make_pack_forward(
            original_forward: Callable[[torch.Tensor], torch.Tensor | tuple],
        ) -> Callable[[torch.Tensor], torch.Tensor | tuple]:
            def patched_forward(hidden_states: torch.Tensor) -> torch.Tensor | tuple:
                _packed = hidden_states.dim() == 2
                hs_3d = hidden_states.unsqueeze(0) if _packed else hidden_states
                result = original_forward(hs_3d)
                if _packed and isinstance(result, torch.Tensor):
                    result = result.squeeze(0)
                return result
            return patched_forward

        sub.forward = _make_pack_forward(orig_forward)
        sub._packing_patched = True
        patched += 1

    return patched


def patch_moe_block_for_router_logits(module: nn.Module) -> int:
    """Monkey-patch MoE blocks to record router logits as side-channel state.

    The original HF ``Lfm2MoeSparseMoeBlock.forward()`` computes
    ``router_logits = self.gate(...)`` internally but discards them.  This
    patch re-wraps forward to capture the logits without changing the return
    value that the HF decoder layer expects, at the cost of one extra gate
    linear call.

    Supports multiple MoE block types via a registry check.  Currently:
    - ``Lfm2MoeSparseMoeBlock`` (LFM2.5)

    Args:
        module: A module that may contain MoE submodules.

    Returns:
        Number of MoE blocks patched.
    """
    _moe_block_types = _collect_moe_block_types()
    if not _moe_block_types:
        return 0

    patched = 0
    for sub in module.modules():
        if not any(isinstance(sub, t) for t in _moe_block_types):
            continue
        if getattr(sub, "_router_patched", False):
            continue
        # If only packing-patched, wrap the already-patched forward to add logit capture.
        orig_forward = sub.forward

        already_packing_patched = getattr(sub, "_packing_patched", False)

        def _make_patched_forward(
            block: nn.Module,
            original_forward: Callable[[torch.Tensor], torch.Tensor | tuple],
            packing_already_handled: bool,
        ) -> Callable[[torch.Tensor], torch.Tensor | tuple]:
            def patched_forward(hidden_states: torch.Tensor) -> torch.Tensor | tuple:
                if packing_already_handled:
                    # Packing (unsqueeze/squeeze) already done; just call and capture logits.
                    result = original_forward(hidden_states)
                    hidden_dim = hidden_states.shape[-1]
                    flat_hidden = hidden_states.reshape(-1, hidden_dim)
                else:
                    # Handle packed 2D hidden states inline.
                    _packed = hidden_states.dim() == 2
                    hs_3d = hidden_states.unsqueeze(0) if _packed else hidden_states
                    result = original_forward(hs_3d)
                    if _packed and isinstance(result, torch.Tensor):
                        result = result.squeeze(0)
                    hidden_dim = hidden_states.shape[-1]
                    flat_hidden = hidden_states.reshape(-1, hidden_dim)
                router = _get_router(block)
                if router is None:
                    raise RuntimeError(f"MoE block {block.__class__.__name__} has no gate/router")
                router_logits = _call_router(router, flat_hidden, hidden_states)
                block._last_router_logits = router_logits
                return result

            return patched_forward

        sub.forward = _make_patched_forward(sub, orig_forward, already_packing_patched)
        sub._router_patched = True
        sub._last_router_logits = None
        patched += 1

    return patched


def _compute_reap_observation(
    block: nn.Module,
    layer_idx: int | None,
    hidden_states: torch.Tensor,
    *,
    topk_capture: int | None = None,
    renormalize_router_weights: bool = False,
    token_chunk_size: int = 0,
    norm_clip_multiplier: float = 0.0,
) -> dict:
    router = _get_router(block)
    experts = _get_experts(block)
    if router is None:
        raise RuntimeError(f"MoE block {block.__class__.__name__} has no gate/router")
    if experts is None:
        raise RuntimeError(f"MoE block {block.__class__.__name__} has no iterable experts")

    hidden_dim = hidden_states.shape[-1]
    flat_hidden = hidden_states.reshape(-1, hidden_dim)
    router_logits = _call_router(router, flat_hidden, hidden_states)
    num_experts = _get_num_experts(block)
    active_top_k = _get_top_k(block)
    capture_k = min(int(topk_capture or active_top_k), num_experts)

    routing_weights = F.softmax(router_logits.float(), dim=-1)
    _, selected_active = torch.topk(routing_weights, k=active_top_k, dim=-1)
    if capture_k != active_top_k:
        _, selected_capture = torch.topk(routing_weights, k=capture_k, dim=-1)
    else:
        selected_capture = selected_active

    expert_frequency = torch.bincount(
        selected_active.reshape(-1),
        minlength=num_experts,
    ).to(torch.long)
    pairwise = expert_frequency.unsqueeze(0) + expert_frequency.unsqueeze(1)

    if renormalize_router_weights and selected_active.numel() > 0:
        denom = torch.gather(routing_weights, 1, selected_active).sum(dim=-1, keepdim=True)
        routing_weights = routing_weights / denom.clamp_min(torch.finfo(routing_weights.dtype).eps)
        routing_weights = torch.clamp(
            routing_weights,
            min=torch.finfo(routing_weights.dtype).eps,
        )

    ean_sum = torch.zeros(num_experts, dtype=torch.float64, device=flat_hidden.device)
    weighted_ean_sum = torch.zeros_like(ean_sum)
    clipped_ean_sum = torch.zeros_like(ean_sum)
    clipped_weighted_ean_sum = torch.zeros_like(ean_sum)
    weighted_freq_sum = torch.zeros_like(ean_sum)
    norm_clip_threshold = torch.zeros(num_experts, dtype=torch.float32, device=flat_hidden.device)
    norm_clip_count = torch.zeros(num_experts, dtype=torch.long, device=flat_hidden.device)
    max_activations = torch.zeros(num_experts, dtype=torch.float32, device=flat_hidden.device)

    chunk = int(token_chunk_size or 0)
    clip_multiplier = float(norm_clip_multiplier or 0.0)
    with torch.no_grad():
        for expert_idx in selected_active.unique().tolist():
            active_mask = (selected_active == int(expert_idx)).any(dim=-1)
            if not active_mask.any():
                continue
            token_indices = active_mask.nonzero(as_tuple=False).flatten()
            norms: list[torch.Tensor] = []
            for start in range(0, token_indices.numel(), chunk or token_indices.numel()):
                idx = token_indices[start:start + (chunk or token_indices.numel())]
                expert_out = _run_expert(
                    experts,
                    int(expert_idx),
                    flat_hidden.index_select(0, idx),
                )
                expert_out_float = expert_out.float()
                norms.append(torch.linalg.norm(expert_out_float, dim=-1))
                current_max = expert_out_float.max()
                if current_max > max_activations[int(expert_idx)]:
                    max_activations[int(expert_idx)] = current_max
            ean_norm = torch.cat(norms, dim=0)
            weights = routing_weights.index_select(0, token_indices)[:, int(expert_idx)]
            clipped_norm = ean_norm
            if clip_multiplier > 0.0 and ean_norm.numel() > 1:
                center = ean_norm.median()
                mean = ean_norm.mean()
                if center <= torch.finfo(ean_norm.dtype).eps:
                    center = mean
                threshold = torch.maximum(center * clip_multiplier, mean)
                clipped_norm = torch.minimum(ean_norm, threshold)
                norm_clip_threshold[int(expert_idx)] = threshold.float()
                norm_clip_count[int(expert_idx)] = (ean_norm > threshold).sum().long()
            ean_sum[int(expert_idx)] = ean_norm.double().sum()
            weighted_ean_sum[int(expert_idx)] = (ean_norm * weights).double().sum()
            clipped_ean_sum[int(expert_idx)] = clipped_norm.double().sum()
            clipped_weighted_ean_sum[int(expert_idx)] = (clipped_norm * weights).double().sum()
            weighted_freq_sum[int(expert_idx)] = weights.double().sum()

    return {
        "layer_idx": int(layer_idx if layer_idx is not None else -1),
        "total_tokens": int(flat_hidden.shape[0]),
        "num_experts": int(num_experts),
        "num_experts_per_tok": int(active_top_k),
        "router_topk_capture": int(capture_k),
        "expert_frequency": _to_int_list(expert_frequency),
        "pairwise_expert_frequency": [
            _to_int_list(row)
            for row in pairwise
        ],
        "ean_sum": _to_float_list(ean_sum),
        "weighted_ean_sum": _to_float_list(weighted_ean_sum),
        "clipped_ean_sum": _to_float_list(clipped_ean_sum),
        "clipped_weighted_ean_sum": _to_float_list(clipped_weighted_ean_sum),
        "weighted_expert_frequency_sum": _to_float_list(weighted_freq_sum),
        "norm_clip_threshold": _to_float_list(norm_clip_threshold),
        "norm_clip_count": _to_int_list(norm_clip_count),
        "max_activations": _to_float_list(max_activations),
        "router_topk_count": _to_int_list(
            torch.bincount(selected_capture.reshape(-1), minlength=num_experts)
        ),
    }


def patch_moe_block_for_reap_observation(
    module: nn.Module,
    *,
    topk_capture: int | None = None,
    renormalize_router_weights: bool = False,
    token_chunk_size: int = 0,
    norm_clip_multiplier: float = 0.0,
) -> int:
    """Patch MoE blocks to record active-expert REAP saliency observations.

    This intentionally avoids REAP's `[num_experts, tokens, hidden]` allocation.
    It recomputes only experts selected by the router for the current batch and
    stores CPU summaries on the block side channel.
    """
    _moe_block_types = _collect_moe_block_types()

    patched = 0
    for sub in module.modules():
        is_known_moe = bool(_moe_block_types) and any(isinstance(sub, t) for t in _moe_block_types)
        is_duck_moe = _get_router(sub) is not None and _get_experts(sub) is not None
        if not (is_known_moe or is_duck_moe):
            continue
        if getattr(sub, "_reap_observation_patched", False):
            continue
        orig_forward = sub.forward
        already_packing_patched = getattr(sub, "_packing_patched", False)

        def _make_patched_forward(
            block: nn.Module,
            original_forward: Callable[[torch.Tensor], torch.Tensor | tuple],
            packing_already_handled: bool,
        ) -> Callable[[torch.Tensor], torch.Tensor | tuple]:
            def patched_forward(hidden_states: torch.Tensor) -> torch.Tensor | tuple:
                if packing_already_handled:
                    result = original_forward(hidden_states)
                    observe_hidden = hidden_states
                else:
                    _packed = hidden_states.dim() == 2
                    hs_3d = hidden_states.unsqueeze(0) if _packed else hidden_states
                    result = original_forward(hs_3d)
                    if _packed and isinstance(result, torch.Tensor):
                        result = result.squeeze(0)
                    observe_hidden = hidden_states
                observation = _compute_reap_observation(
                    block,
                    getattr(block, "_stratum_layer_idx", None),
                    observe_hidden,
                    topk_capture=topk_capture,
                    renormalize_router_weights=renormalize_router_weights,
                    token_chunk_size=token_chunk_size,
                    norm_clip_multiplier=norm_clip_multiplier,
                )
                block._last_reap_observation = observation
                return result
            return patched_forward

        sub.forward = _make_patched_forward(sub, orig_forward, already_packing_patched)
        sub._reap_observation_patched = True
        sub._last_reap_observation = None
        patched += 1

    return patched


def pop_router_logits(module: nn.Module) -> list[torch.Tensor]:
    """Collect and clear router logits recorded by patched MoE blocks."""
    router_logits: list[torch.Tensor] = []
    for sub in module.modules():
        captured = getattr(sub, "_last_router_logits", None)
        if captured is not None:
            router_logits.append(captured)
            sub._last_router_logits = None
    return router_logits


def pop_reap_observations(module: nn.Module) -> list[dict]:
    """Collect and clear REAP observations recorded by patched MoE blocks."""
    observations: list[dict] = []
    for sub in module.modules():
        captured = getattr(sub, "_last_reap_observation", None)
        if captured is not None:
            observations.append(captured)
            sub._last_reap_observation = None
    return observations


def load_balancing_loss_func(
    router_logits: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
    num_experts: int,
    top_k: int,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute the Switch Transformer load-balancing aux loss.

    Ported from ``transformers.models.qwen3_moe.modeling_qwen3_moe``.

    Args:
        router_logits: Tuple of per-layer router logit tensors, each of shape
            ``(batch * seq, num_experts)``.
        num_experts: Total number of experts.
        top_k: Number of experts selected per token.
        attention_mask: Optional ``(batch, seq)`` mask.  Padding positions
            are excluded from the balancing computation.

    Returns:
        Scalar loss tensor encouraging uniform expert utilisation.
    """
    if router_logits is None or not isinstance(router_logits, tuple) or not router_logits:
        return torch.tensor(0.0)

    compute_device = router_logits[0].device
    concatenated_logits = torch.cat(
        [to_device(layer_gate, compute_device, non_blocking=False) for layer_gate in router_logits],
        dim=0,
    )
    routing_weights = F.softmax(concatenated_logits, dim=-1)
    _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
    expert_mask = F.one_hot(selected_experts, num_classes=num_experts)

    if attention_mask is None:
        tokens_per_expert = torch.mean(expert_mask.float(), dim=0)
        router_prob_per_expert = torch.mean(routing_weights, dim=0)
    else:
        attention_mask = to_device(attention_mask, compute_device, non_blocking=False)
        batch_size, sequence_length = attention_mask.shape
        num_hidden_layers = concatenated_logits.shape[0] // (batch_size * sequence_length)
        expert_attention_mask = (
            attention_mask[None, :, :, None, None]
            .expand((num_hidden_layers, batch_size, sequence_length, top_k, num_experts))
            .reshape(-1, top_k, num_experts)
        )
        tokens_per_expert = torch.sum(
            expert_mask.float() * expert_attention_mask,
            dim=0,
        ) / torch.sum(expert_attention_mask, dim=0)
        router_per_expert_attention_mask = (
            attention_mask[None, :, :, None]
            .expand((num_hidden_layers, batch_size, sequence_length, num_experts))
            .reshape(-1, num_experts)
        )
        router_prob_per_expert = torch.sum(
            routing_weights * router_per_expert_attention_mask,
            dim=0,
        ) / torch.sum(router_per_expert_attention_mask, dim=0)

    overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0))
    return overall_loss * num_experts
