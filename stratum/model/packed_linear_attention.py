"""Packing support for Qwen3.5 / Qwen3.8 Gated DeltaNet (linear attention) layers.

In packed training ``hidden_states`` are ``(total_tokens, hidden)`` and the
attention mask is ``{"cu_seqlens": ..., "max_seqlen": ...}``. A linear
attention layer must restart both its short causal convolution and its
delta-rule recurrence at every sample boundary, otherwise packed samples leak
state into each other.

HF's ``Qwen3_5GatedDeltaNet.forward`` already supports this for a
``(1, tokens, hidden)`` batch when given ``seq_idx`` (causal_conv1d) and
``cu_seq_lens_q`` (flash-linear-attention ``chunk_gated_delta_rule``). The
plain-PyTorch fallbacks ignore both, so in that case each sequence is run
separately, which keeps memory linear.
"""

from __future__ import annotations

import types
from typing import Any

import torch
import torch.nn as nn

from stratum.model.packed_attention import is_packed_mask

_PATCHED_ATTR = "_stratum_packing_forward"


def _boundary_aware_kernels(module: nn.Module) -> bool:
    """True when both kernels honour sequence boundaries."""
    if getattr(module, "causal_conv1d_fn", None) is None:
        return False
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
    except ImportError:  # pragma: no cover - transformers without qwen3_5
        return False
    fallback = getattr(hf, "torch_chunk_gated_delta_rule", None)
    return getattr(module, "chunk_gated_delta_rule", fallback) is not fallback


def seq_idx_from_cu_seqlens(cu_seqlens: torch.Tensor, total: int) -> torch.Tensor:
    """``(1, total)`` int32 sequence index per token, as causal_conv1d expects."""
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.long)
    ids = torch.arange(lengths.numel(), device=cu_seqlens.device, dtype=torch.int32)
    seq_idx = torch.repeat_interleave(ids, lengths)
    if seq_idx.numel() != total:
        raise ValueError(f"cu_seqlens covers {seq_idx.numel()} tokens but hidden has {total}")
    return seq_idx.unsqueeze(0)


def _packing_forward(self: nn.Module, hidden_states: torch.Tensor, *args: Any,
                     attention_mask: Any = None, **kwargs: Any):
    original = getattr(self, _PATCHED_ATTR)
    if not is_packed_mask(attention_mask):
        return original(hidden_states, *args, attention_mask=attention_mask, **kwargs)
    if hidden_states.dim() != 2:
        raise ValueError(
            f"packed Gated DeltaNet expects (tokens, hidden), got {tuple(hidden_states.shape)}"
        )
    if kwargs.get("cache_params") is not None or (args and args[0] is not None):
        raise NotImplementedError("packed Gated DeltaNet does not support KV/state caches")
    kwargs.pop("cache_params", None)
    for key in ("seq_idx", "cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"):
        kwargs.pop(key, None)

    cu_seqlens = attention_mask["cu_seqlens"]
    total = hidden_states.shape[0]
    if _boundary_aware_kernels(self):
        out = original(
            hidden_states.unsqueeze(0),
            cache_params=None,
            attention_mask=None,
            seq_idx=seq_idx_from_cu_seqlens(cu_seqlens, total),
            cu_seq_lens_q=cu_seqlens.to(torch.long),
            **kwargs,
        )
        return out.squeeze(0)

    # Fallback kernels ignore boundaries: run each sequence on its own.
    bounds = [int(x) for x in cu_seqlens.tolist()]
    if bounds[-1] != total:
        raise ValueError(f"cu_seqlens ends at {bounds[-1]} but hidden has {total} tokens")
    pieces = [
        original(hidden_states[s:e].unsqueeze(0), cache_params=None, attention_mask=None,
                 **kwargs).squeeze(0)
        for s, e in zip(bounds[:-1], bounds[1:]) if e > s
    ]
    return torch.cat(pieces, dim=0)


def patch_gated_deltanet_for_packing(model: nn.Module) -> int:
    """Make every Qwen3.5 Gated DeltaNet in *model* accept packed batches.

    Overrides the instance ``forward`` so module names, PEFT adapters and
    checkpoint keys are unchanged. Unpacked calls go straight to the original
    forward. Returns the number of modules newly patched.
    """
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
        types_: tuple[type, ...] = (Qwen3_5GatedDeltaNet,)
    except ImportError:  # pragma: no cover
        return 0
    try:
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedDeltaNet
        types_ = types_ + (Qwen3_5MoeGatedDeltaNet,)
    except ImportError:
        pass
    patched = 0
    for module in model.modules():
        if not isinstance(module, types_) or hasattr(module, _PATCHED_ATTR):
            continue
        setattr(module, _PATCHED_ATTR, module.forward)
        module.forward = types.MethodType(_packing_forward, module)
        patched += 1
    return patched
