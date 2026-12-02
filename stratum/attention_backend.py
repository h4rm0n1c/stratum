"""Capability-dispatched, non-quadratic attention backends.

Every model wrapper calls :func:`select_attention_backend` to pick the kernel
for the device holding the layer:

- sm_70 (V100): ``flash_attn_v100``
- sm_80+ (Ampere and newer): ``flash_attn``
- other CUDA devices from sm_50 up (for example sm_60 P100, sm_61 Pascal, or
  sm_75 Turing): PyTorch SDPA restricted to the memory-efficient kernel

The SDPA backend is limited to ``SDPBackend.EFFICIENT_ATTENTION``. If that
kernel cannot handle the inputs (wrong dtype for the architecture, unsupported
head dim, and so on), PyTorch raises instead of quietly using the quadratic
math kernel. It accepts flash-attn calling conventions, using the
``(batch, seq, heads, head_dim)`` layout and native GQA head counts, so model
wrappers treat it like any other flash backend.

sm_70 and sm_80+ still require their flash packages. A missing package there
returns ``None`` and the model wrapper fails loudly; it does not drop down to
SDPA.
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

import torch
import torch.nn.functional as F


SDPA_EFFICIENT = "sdpa_efficient"
SDPA_EFFICIENT_VARLEN = "sdpa_efficient_varlen"
_SDPA_MIN_CAPABILITY = (5, 0)


class AttentionBackend(NamedTuple):
    name: str
    fn: Callable[..., torch.Tensor]


def select_attention_backend(
    device: torch.device, *, varlen: bool = False
) -> AttentionBackend | None:
    """Return the non-quadratic attention backend for *device*, or ``None``.

    ``None`` means "no CUDA kernel": non-CUDA devices (whose model wrappers may
    use eager attention for tests), or CUDA devices whose required flash
    package is not installed.
    """
    if device.type != "cuda":
        return None
    try:
        sm = torch.cuda.get_device_capability(device)
    except (RuntimeError, AssertionError):
        return None
    return _backend_for_capability(tuple(sm), varlen=varlen)


def _backend_for_capability(sm: tuple[int, int], *, varlen: bool) -> AttentionBackend | None:
    if sm == (7, 0):
        try:
            if varlen:
                from flash_attn_v100 import flash_attn_varlen_func as fn
                return AttentionBackend("flash_attn_v100_varlen", fn)
            from flash_attn_v100 import flash_attn_func as fn
            return AttentionBackend("flash_attn_v100", fn)
        except ImportError:
            return None
    if sm[0] >= 8:
        try:
            if varlen:
                from flash_attn import flash_attn_varlen_func as fn
                return AttentionBackend("flash_attn_varlen", fn)
            from flash_attn import flash_attn_func as fn
            return AttentionBackend("flash_attn", fn)
        except ImportError:
            return None
    if sm >= _SDPA_MIN_CAPABILITY:
        if varlen:
            return AttentionBackend(SDPA_EFFICIENT_VARLEN, sdpa_efficient_varlen_func)
        return AttentionBackend(SDPA_EFFICIENT, sdpa_efficient_func)
    return None


# ---------------------------------------------------------------------------
# SDPA memory-efficient backend with flash-attn calling conventions
# ---------------------------------------------------------------------------

def _check_window(window_size: Any) -> None:
    if window_size is None:
        return
    if tuple(window_size) != (-1, -1):
        raise RuntimeError(
            f"{SDPA_EFFICIENT} does not support sliding-window attention "
            f"(window_size={tuple(window_size)}); refusing to run full attention instead"
        )


def _expand_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, head_dim_axis: int):
    hq = q.shape[head_dim_axis]
    hk = k.shape[head_dim_axis]
    if hk == hq:
        return k, v
    if hk == 0 or hq % hk != 0:
        raise RuntimeError(f"query heads ({hq}) not divisible by key/value heads ({hk})")
    groups = hq // hk
    return (
        k.repeat_interleave(groups, dim=head_dim_axis),
        v.repeat_interleave(groups, dim=head_dim_axis),
    )


def _efficient_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    dropout_p: float,
    softmax_scale: float | None,
    causal: bool,
) -> torch.Tensor:
    """Run SDPA on (batch, heads, seq, dim) tensors, memory-efficient kernel only."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    try:
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            return F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=dropout_p,
                is_causal=causal,
                scale=softmax_scale,
            )
    except RuntimeError as exc:
        hint = ""
        if q.is_cuda and q.dtype == torch.bfloat16:
            sm = torch.cuda.get_device_capability(q.device)
            if sm < (8, 0):
                hint = (
                    f" bf16 memory-efficient attention needs sm_80+, but this device is "
                    f"sm_{sm[0]}{sm[1]}; train in fp16 (with GradScaler) on this GPU."
                )
        raise RuntimeError(
            f"{SDPA_EFFICIENT}: memory-efficient SDPA kernel rejected "
            f"q={tuple(q.shape)} dtype={q.dtype} on {q.device}; not falling back to "
            f"quadratic math attention.{hint}"
        ) from exc


def sdpa_efficient_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: Any = None,
) -> torch.Tensor:
    """``flash_attn_func`` replacement: (batch, seq, heads, dim) in and out."""
    _check_window(window_size)
    k, v = _expand_gqa(q, k, v, head_dim_axis=2)
    out = _efficient_sdpa(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
    )
    return out.transpose(1, 2)


def sdpa_efficient_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: Any = None,
) -> torch.Tensor:
    """``flash_attn_varlen_func`` replacement: (total_tokens, heads, dim).

    Runs one memory-efficient SDPA call per packed sequence, so memory stays
    linear in sequence length (a block-diagonal mask would be quadratic).
    """
    _check_window(window_size)
    bounds_q = [int(x) for x in cu_seqlens_q.tolist()]
    bounds_k = bounds_q if cu_seqlens_k is cu_seqlens_q else [int(x) for x in cu_seqlens_k.tolist()]
    if len(bounds_q) != len(bounds_k):
        raise RuntimeError("cu_seqlens_q and cu_seqlens_k describe different sequence counts")
    k, v = _expand_gqa(q, k, v, head_dim_axis=1)
    outputs = []
    for i in range(len(bounds_q) - 1):
        qs, qe = bounds_q[i], bounds_q[i + 1]
        ks, ke = bounds_k[i], bounds_k[i + 1]
        if qe == qs:
            continue
        # (L, H, D) -> (1, H, L, D)
        out = _efficient_sdpa(
            q[qs:qe].transpose(0, 1).unsqueeze(0),
            k[ks:ke].transpose(0, 1).unsqueeze(0),
            v[ks:ke].transpose(0, 1).unsqueeze(0),
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
        )
        outputs.append(out.squeeze(0).transpose(0, 1))
    if bounds_q[-1] != q.shape[0]:
        raise RuntimeError(
            f"cu_seqlens_q ends at {bounds_q[-1]} but q has {q.shape[0]} tokens"
        )
    if not outputs:
        return q.new_empty(q.shape[0], q.shape[1], v.shape[-1])
    return torch.cat(outputs, dim=0)


# SDPA cannot return exact per-head max logits; QK-Clip uses the norm-product
# bound in ``auto`` mode and fails loudly in ``exact_flash`` mode.
sdpa_efficient_func.supports_return_max_logits = False  # type: ignore[attr-defined]
sdpa_efficient_varlen_func.supports_return_max_logits = False  # type: ignore[attr-defined]
