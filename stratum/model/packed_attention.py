"""Packed (varlen) causal attention shared by dense decoder adapters.

In packed training ``hidden_states`` arrive as ``(total_tokens, hidden)`` and
the attention mask is ``{"cu_seqlens": ..., "max_seqlen": ...}`` from
``stratum.packing``. This helper projects Q/K/V, applies RoPE, and runs the
capability-dispatched varlen kernel (flash, flash_attn_v100 or SDPA
memory-efficient) with QK-Clip statistics. Non-CUDA devices use an eager
per-sequence path for tests only.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from stratum.attention_backend import select_attention_backend
from stratum.qk_clip import flash_attention_with_qk_clip_stats, record_qk_clip_stats


def is_packed_mask(attention_mask: Any) -> bool:
    return isinstance(attention_mask, dict) and "cu_seqlens" in attention_mask


def _eager_varlen(q, k, v, cu_seqlens, scaling):
    """CPU/test-only per-sequence causal attention on (tokens, heads, dim)."""
    groups = q.shape[1] // k.shape[1]
    if groups > 1:
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    bounds = [int(x) for x in cu_seqlens.tolist()]
    out = []
    for s, e in zip(bounds[:-1], bounds[1:]):
        if e == s:
            continue
        o = F.scaled_dot_product_attention(
            q[s:e].transpose(0, 1), k[s:e].transpose(0, 1), v[s:e].transpose(0, 1),
            is_causal=True, scale=scaling,
        )
        out.append(o.transpose(0, 1))
    return torch.cat(out, dim=0)


def packed_causal_attention(
    module: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: dict,
    *,
    apply_rotary_pos_emb: Callable,
    model_name: str,
    q_norm: Optional[nn.Module] = None,
    k_norm: Optional[nn.Module] = None,
) -> torch.Tensor:
    """Return pre-``o_proj`` attention output of shape (total_tokens, heads*dim)."""
    if hidden_states.dim() != 2:
        raise ValueError(
            f"packed {model_name} attention expects (tokens, hidden), got {tuple(hidden_states.shape)}"
        )
    if getattr(module, "sliding_window", None) is not None:
        raise NotImplementedError(
            f"{model_name} layer {module.layer_idx}: packed sliding-window attention is not "
            "supported; use --no-packing"
        )
    n_tot = hidden_states.shape[0]
    head_dim = module.head_dim
    q = module.q_proj(hidden_states).view(n_tot, -1, head_dim)
    k = module.k_proj(hidden_states).view(n_tot, -1, head_dim)
    v = module.v_proj(hidden_states).view(n_tot, -1, head_dim)
    if q_norm is not None:
        q = q_norm(q)
    if k_norm is not None:
        k = k_norm(k)

    # HF RoPE expects (batch, heads, seq, dim); packed cos/sin are (1, tokens, dim).
    cos, sin = position_embeddings
    q4, k4 = apply_rotary_pos_emb(
        q.unsqueeze(0).transpose(1, 2), k.unsqueeze(0).transpose(1, 2), cos, sin
    )
    q = q4.transpose(1, 2).squeeze(0).contiguous()
    k = k4.transpose(1, 2).squeeze(0).contiguous()
    v = v.contiguous()

    cu_seqlens = attention_mask["cu_seqlens"]
    max_seqlen = attention_mask["max_seqlen"]
    backend = select_attention_backend(hidden_states.device, varlen=True)
    if backend is None:
        if hidden_states.device.type == "cuda":
            raise RuntimeError(
                f"no varlen attention backend for {model_name} layer {module.layer_idx} "
                f"on {hidden_states.device}; not falling back to quadratic eager attention"
            )
        record_qk_clip_stats(module, q, k, scaling=module.scaling)
        out = _eager_varlen(q, k, v, cu_seqlens, module.scaling)
        return out.reshape(n_tot, -1)

    if not getattr(module, "_stratum_flash_backend_logged", False):
        from stratum.output import vprint
        vprint({
            "event": "flash_attention_backend",
            "model": model_name,
            "layer": int(module.layer_idx),
            "backend": backend.name,
            "device": str(hidden_states.device),
        })
        module._stratum_flash_backend_logged = True
    try:
        out = flash_attention_with_qk_clip_stats(
            module, backend.name, backend.fn, q, k, v,
            query_states=q, key_states=k, scaling=module.scaling,
            cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen, max_seqlen_k=max_seqlen,
            dropout_p=0.0, softmax_scale=module.scaling, causal=True,
        )
    except RuntimeError as exc:
        raise RuntimeError(
            f"{backend.name} failed for {model_name} layer {module.layer_idx}: {exc}"
        ) from exc
    return out.reshape(n_tot, -1)
