"""Weight upload: NF4 streaming for frozen 2D weights, FP16 for everything else.

Ported from roundpipe_nf4.py.

Two-phase:
  Phase 1 — prepare_nf4(): quantize frozen 2D weights to NF4, attach payload,
             drop original FP16 data (frees CPU RAM).
  Phase 2 — upload_stream()/ensure_weights(): upload NF4 payload compressed to
             GPU, dequantize into the staged parameter data for use, then let
             free_weights() drop the materialized GPU copy after the stage.
             Non-NF4 params upload as regular tensors.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, cast

import torch
from stratum.utils import log_event
from stratum.layer_transfer import copy_tensor_chunked, DEFAULT_CHUNK_UPLOAD_BYTES

NF4_ATTR = "roundpipe_nf4_payload"
FP16_ATTR = "stratum_fp16_staged"


@dataclass
class NF4Stats:
    """Structured NF4 preparation statistics (ported from roundpipe_nf4.py)."""
    tensors: int = 0
    source_bytes: int = 0
    payload_bytes: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    cache_writes: int = 0

    @property
    def compression(self) -> float:
        if self.payload_bytes == 0:
            return 0.0
        return self.source_bytes / self.payload_bytes


def _pin_cpu(t: torch.Tensor) -> torch.Tensor:
    """Copy *t* to a pinned CPU buffer (faster H2D)."""
    t = t.detach().contiguous().cpu()
    if t.is_pinned():
        return t
    pinned = torch.empty_like(t, device=torch.device("cpu"), pin_memory=True)
    pinned.copy_(t)
    return pinned


def _payload_bytes(*tensors: torch.Tensor) -> int:
    return sum(t.numel() * t.element_size() for t in tensors)


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _dtype_from_name(name: str) -> torch.dtype:
    return cast(torch.dtype, getattr(torch, name.removeprefix("torch.")))


@dataclass
class NF4Payload:
    """NF4-quantized weight payload kept on CPU between steps.

    Fields:
        quantized:   NF4-quantized 4-bit data (uint8, 1/2 the element count of shape).
        absmax:      Per-block absolute max values for dequantization.
        code:        Quantization codebook (256 FP16 values).
        shape:       Original weight shape (tuple).
        dtype:       Original weight dtype.
        blocksize:   NF4 quantization block size.
        quant_type:  bitsandbytes quantization type.
        source_numel: Original weight element count.
        source_bytes: Original weight size in bytes (for reporting).
        payload_bytes: Compressed payload size in bytes.
    """
    quantized: torch.Tensor
    absmax: torch.Tensor
    code: torch.Tensor
    shape: tuple
    dtype: torch.dtype
    blocksize: int
    quant_type: str
    source_numel: int
    source_bytes: int
    payload_bytes: int


@dataclass
class FP16StagedPayload:
    """FP16 frozen weight kept on CPU for per-step upload (analogous to NF4Payload).

    Used by the --no-nf4 runtime path: frozen params are pinned on CPU and
    uploaded to GPU each step via copy_tensor_chunked, then freed after backward.
    """
    data: torch.Tensor
    shape: tuple
    dtype: torch.dtype
    source_bytes: int


@torch.no_grad()
def prepare_fp16_staged(
    module: torch.nn.Module,
    *,
    min_numel: int = 4096,
    verbose: bool = True,
) -> int:
    """Pin frozen params for per-step FP16 upload (non-NF4 analogue of prepare_nf4).

    Marks each qualifying frozen parameter with FP16_ATTR and sets param.data to
    empty(0), matching the NF4 lifecycle. ensure_weights() will upload the pinned
    CPU tensor to GPU each step; free_weights() will release the GPU copy afterward.

    Only 2D-or-larger params above min_numel are staged; small params (biases,
    small norms) and trainable params are left as-is and uploaded permanently.
    """
    count = 0
    for name, param in module.named_parameters():
        if param.requires_grad:
            continue
        if param.numel() < min_numel:
            continue
        if param.ndim < 2:
            continue
        if hasattr(param, NF4_ATTR) or hasattr(param, FP16_ATTR):
            continue
        if param.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            continue
        cpu_data = _pin_cpu(param.data)
        payload = FP16StagedPayload(
            data=cpu_data,
            shape=tuple(param.shape),
            dtype=param.dtype,
            source_bytes=param.numel() * param.element_size(),
        )
        setattr(param, FP16_ATTR, payload)
        param.data = torch.empty(0, dtype=param.dtype, device=param.device)
        count += 1
    if verbose:
        total_bytes = sum(
            getattr(p, FP16_ATTR).source_bytes
            for p in module.parameters()
            if hasattr(p, FP16_ATTR)
        )
        print(
            f"  fp16 staged: {count} tensors, "
            f"{total_bytes / 1024**3:.2f} GiB to upload per step",
            flush=True,
        )
    return count


@dataclass
class _PrefetchEntry:
    param: torch.nn.Parameter
    payload: NF4Payload
    quantized: torch.Tensor
    absmax: torch.Tensor
    code: torch.Tensor
    owner: Optional[torch.nn.Module] = None
    pname: Optional[str] = None


@dataclass
class NF4Prefetch:
    """Pending async NF4 payload upload for one module.

    `finalize()` fences the copy stream and dequantizes the prefetched payloads
    into parameter data. This mirrors RoundPipe's upload-before-use event model
    while preserving Stratum's existing in-place module layout.
    """
    entries: list[_PrefetchEntry]
    device: torch.device
    stream: Optional[torch.cuda.Stream] = None
    event: Optional[torch.cuda.Event] = None

    def finalize(self) -> int:
        if not self.entries:
            return 0
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError(f"CUDA is not available for NF4 prefetch finalize on {self.device}")

        from bitsandbytes.functional import QuantState, dequantize_4bit

        current = torch.cuda.current_stream(device=self.device)
        if self.event is not None:
            current.wait_event(self.event)

        tensors = 0
        with torch.cuda.device(self.device), torch.cuda.stream(current), torch.no_grad():
            for entry in self.entries:
                if entry.param.data.numel() > 0:
                    if entry.param.data.device == self.device:
                        continue
                    _replace_param_data(
                        entry.param,
                        torch.empty(0, dtype=entry.param.dtype, device=entry.param.device),
                        owner=entry.owner, pname=entry.pname,
                    )
                payload = entry.payload
                # Payloads were copied on the prefetch stream and are read here.
                for _t in (entry.quantized, entry.absmax, entry.code):
                    _t.record_stream(current)
                q_state = QuantState(
                    absmax=entry.absmax,
                    shape=payload.shape,
                    code=entry.code,
                    blocksize=payload.blocksize,
                    quant_type=payload.quant_type,
                    dtype=payload.dtype,
                )
                _dequantized = dequantize_4bit(entry.quantized, q_state).contiguous()
                _record_consumer_streams(_dequantized)
                _replace_param_data(
                    entry.param,
                    _dequantized,
                    owner=entry.owner, pname=entry.pname,
                )
                tensors += 1
        return tensors

    def wait(self) -> int:
        return self.finalize()


def _canonical_param_name(name: str) -> str:
    """Return the checkpoint/cache name for parameters inside transparent wrappers."""
    return name.replace(".module.", ".")


def _cache_path(cache_dir: Path, name: str) -> Path:
    name = _canonical_param_name(name)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[-160:]
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:12]
    return cache_dir / f"{digest}-{safe}.pt"


NF4_CACHE_VERSION = 2


def _build_global_name_fn(module: torch.nn.Module):
    """Return ``global_name(local_name)`` for NF4 cache keys.

    Stage and substage modules number their layers locally (``layers.0``,
    ``layers.1``...). Keying the cache by those names made every substage
    share one set of files, so most decoder layers loaded another layer's
    weights. Wrapped layers carry their global index as ``idx``; map
    ``<path>.layer.`` to ``model.layers.<idx>.``.
    """
    prefixes: list[tuple[str, str]] = []
    for module_name, submodule in module.named_modules():
        layer_idx = getattr(submodule, "idx", None)
        if isinstance(layer_idx, int) and hasattr(submodule, "layer"):
            prefix = f"{module_name}.layer." if module_name else "layer."
            prefixes.append((prefix, f"model.layers.{layer_idx}."))

    def global_name(name: str) -> str:
        name = _canonical_param_name(name)
        for prefix, global_prefix in prefixes:
            if name.startswith(prefix):
                return global_prefix + name[len(prefix):]
        return name

    return global_name


def _load_payload_from_cache(
    path: Path,
    param: torch.nn.Parameter,
    *,
    blocksize: int,
    quant_type: str,
    name: str,
) -> Optional[NF4Payload]:
    if not path.exists():
        return None
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return None

    expected = {
        "version": NF4_CACHE_VERSION,
        "name": name,
        "shape": tuple(param.shape),
        "dtype": _dtype_name(param.dtype),
        "blocksize": int(blocksize),
        "quant_type": str(quant_type),
        "source_numel": int(param.numel()),
        "source_bytes": int(param.numel() * param.element_size()),
    }
    for key, value in expected.items():
        if obj.get(key) != value:
            return None

    quantized = cast(torch.Tensor, obj["quantized"])
    absmax = cast(torch.Tensor, obj["absmax"])
    code = cast(torch.Tensor, obj["code"])
    return NF4Payload(
        quantized=_pin_cpu(quantized),
        absmax=_pin_cpu(absmax),
        code=_pin_cpu(code),
        shape=tuple(obj["shape"]),
        dtype=_dtype_from_name(str(obj["dtype"])),
        blocksize=int(obj["blocksize"]),
        quant_type=str(obj["quant_type"]),
        source_numel=int(obj["source_numel"]),
        source_bytes=int(obj["source_bytes"]),
        payload_bytes=_payload_bytes(quantized, absmax, code),
    )


def _save_payload_to_cache(path: Path, payload: NF4Payload, *, name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    torch.save({
        "version": NF4_CACHE_VERSION,
        "name": name,
        "shape": tuple(payload.shape),
        "dtype": _dtype_name(payload.dtype),
        "blocksize": int(payload.blocksize),
        "quant_type": str(payload.quant_type),
        "source_numel": int(payload.source_numel),
        "source_bytes": int(payload.source_bytes),
        "quantized": payload.quantized.detach().contiguous().cpu(),
        "absmax": payload.absmax.detach().contiguous().cpu(),
        "code": payload.code.detach().contiguous().cpu(),
    }, tmp)
    tmp.replace(path)


@torch.no_grad()
def prepare_nf4(
    module: torch.nn.Module,
    *,
    min_numel: int = 4096,
    cache_dir: Optional[Path | str] = None,
    verbose: bool = True,
    blocksize: int = 64,
    quant_type: str = "nf4",
) -> NF4Stats:
    """Phase 1: quantize frozen weights (2D and higher), attach NF4 payload, drop originals.

    Ported from roundpipe_nf4.py::prepare_nf4_frozen_params(). Drops original
    FP16 weight data (param.data = empty(0)) after quantizing.

    Handles stacked MoE expert weight tensors (ndim > 2, e.g. [N, A, B]) by
    reshaping to 2D for bitsandbytes quantization; payload.shape retains the
    original tensor shape so all dequant paths reconstruct the correct rank.

    Returns NF4Stats with tensors/bytes/cache counts.
    """
    stats = NF4Stats()
    global_name = _build_global_name_fn(module)
    for name, param in module.named_parameters():
        if param.requires_grad:
            continue
        if param.ndim < 2:
            continue
        if param.numel() < min_numel:
            continue
        if param.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            continue
        if hasattr(param, NF4_ATTR):
            payload = cast(NF4Payload, getattr(param, NF4_ATTR))
            stats.tensors += 1
            stats.source_bytes += payload.source_bytes
            stats.payload_bytes += payload.payload_bytes
            continue

        cache_name = global_name(name)
        cache_path = _cache_path(Path(cache_dir), cache_name) if cache_dir else None
        payload = (
            _load_payload_from_cache(
                cache_path, param, blocksize=blocksize, quant_type=quant_type,
                name=cache_name,
            )
            if cache_path is not None
            else None
        )
        if payload is not None:
            stats.cache_hits += 1

        if payload is None:
            from bitsandbytes.functional import quantize_4bit

            if cache_path is not None:
                stats.cache_misses += 1
            orig_shape = tuple(param.shape)
            weight = param.detach().contiguous().cpu()
            # bitsandbytes quantize_4bit requires a 2D contiguous input; higher-rank
            # stacked weight tensors (e.g. MoE gate_up_proj [N, A, B]) are reshaped
            # to [-1, last_dim] for quantization and restored via payload.shape at
            # dequant time.
            if weight.ndim > 2:
                weight = weight.reshape(-1, weight.shape[-1])
            quantized, q_state = quantize_4bit(
                weight, blocksize=blocksize, compress_statistics=False, quant_type=quant_type,
            )
            payload = NF4Payload(
                quantized=_pin_cpu(quantized),
                absmax=_pin_cpu(q_state.absmax),
                code=_pin_cpu(q_state.code),
                shape=orig_shape,
                dtype=q_state.dtype,
                blocksize=int(q_state.blocksize),
                quant_type=str(q_state.quant_type),
                source_numel=int(param.numel()),
                source_bytes=int(param.numel() * param.element_size()),
                payload_bytes=_payload_bytes(quantized, q_state.absmax, q_state.code),
            )
            if cache_path:
                _save_payload_to_cache(cache_path, payload, name=cache_name)
                stats.cache_writes += 1

        setattr(param, NF4_ATTR, payload)
        param.data = torch.empty(0, dtype=payload.dtype, device=param.device)
        stats.tensors += 1
        stats.source_bytes += payload.source_bytes
        stats.payload_bytes += payload.payload_bytes

    if verbose:
        print(f"  nf4 total: {stats.tensors} tensors, "
              f"{stats.source_bytes/1024**3:.2f} GiB -> {stats.payload_bytes/1024**3:.2f} GiB payload "
              f"(compression {stats.compression:.2f}x, "
              f"cache hits={stats.cache_hits} misses={stats.cache_misses} writes={stats.cache_writes})",
              flush=True)
    return stats


@torch.no_grad()
def estimate_module_upload_gib(module: torch.nn.Module) -> float:
    """Estimate GPU upload footprint for a module, counting NF4 params after dequant.

    Ported from roundpipe_nf4.py::estimate_module_upload_gib().
    """
    total = 0
    seen: set[int] = set()
    for param in module.parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        payload = getattr(param, NF4_ATTR, None)
        if payload is not None:
            total += payload.source_bytes
        else:
            total += param.numel() * param.element_size()
        if param.grad is not None:
            total += param.grad.numel() * param.grad.element_size()
    for buf in module.buffers():
        total += buf.numel() * buf.element_size()
    return total / 10**9


def _build_ckpt_key_fn(module: torch.nn.Module):
    """Return a callable ``ckpt_keys(pname) -> list[str]`` for *module*.

    Generates candidate HF checkpoint key variants for a pipeline parameter
    name, accounting for ``.layer.``, ``.base_layer.``, and ``.inner.``
    wrappers inserted by Stratum/PEFT.
    """
    import re as _re

    _layer_prefixes: list[tuple[str, str]] = []
    for _module_name, _submodule in module.named_modules():
        _layer_idx = getattr(_submodule, "idx", None)
        if isinstance(_layer_idx, int) and hasattr(_submodule, "layer"):
            _prefix = f"{_module_name}.layer." if _module_name else "layer."
            _layer_prefixes.append((_prefix, f"model.layers.{_layer_idx}."))

    def _without_peft_base_layer(name: str) -> str:
        return name.replace(".base_layer.", ".")

    def _ckpt_keys(pname: str) -> list[str]:
        keys: list[str] = []
        pname = _canonical_param_name(pname)

        def _add(name: str) -> None:
            _variants = [name]
            _no_inner = name.replace(".inner.", ".")
            if _no_inner != name:
                _variants.append(_no_inner)
            for _v in _variants:
                keys.append(_v)
                keys.append(_without_peft_base_layer(_v))
                _stripped = _re.sub(r'\.layer\.(?!layer)', '.', _v)
                keys.append(_stripped)
                keys.append(_without_peft_base_layer(_stripped))
                keys.append(f"model.{_v}")
                keys.append(f"model.{_without_peft_base_layer(_v)}")
                keys.append(f"model.{_stripped}")
                keys.append(f"model.{_without_peft_base_layer(_stripped)}")
                keys.append(f"model.language_model.{_v}")
                keys.append(f"model.language_model.{_without_peft_base_layer(_v)}")
                keys.append(f"model.language_model.{_stripped}")
                keys.append(f"model.language_model.{_without_peft_base_layer(_stripped)}")

        for _prefix, _global_prefix in _layer_prefixes:
            if pname.startswith(_prefix):
                # Parameters under a wrapped layer must only resolve through the
                # layer's global index. Stage/substage modules number layers
                # locally, so the raw name (``layers.1.layer.conv...``) would
                # also match ``model.layers.1.conv...`` in the checkpoint and
                # silently load another layer's weights.
                _add(_global_prefix + pname[len(_prefix):])
                _add("model.language_model." + _global_prefix.removeprefix("model.") + pname[len(_prefix):])
                return list(dict.fromkeys(keys))
        _add(pname)
        if pname == "lm_head.weight":
            _add("model.embed_tokens.weight")
            _add("embed_tokens.weight")
        return list(dict.fromkeys(keys))

    return _ckpt_keys


def _try_load_fused_experts(
    handle,
    keys: set[str],
    pname: str,
    param: torch.nn.Parameter,
    ckpt_key_fn,
) -> "torch.Tensor | None":
    """Reconstruct a fused MoE expert tensor from per-expert checkpoint keys.

    Returns the stacked tensor or ``None`` if *pname* is not a fused-expert
    parameter or the required per-expert keys are not present.
    """
    pname = _canonical_param_name(pname)
    suffixes = {
        ".feed_forward.experts.gate_up_proj": ("gate_up",),
        ".feed_forward.experts.down_proj": ("down",),
        ".mlp.experts.gate_up_proj": ("qwen_gate_up",),
        ".mlp.experts.down_proj": ("qwen_down",),
    }
    matched_suffix = None
    for suffix in suffixes:
        if pname.endswith(suffix):
            matched_suffix = suffix
            break
    if matched_suffix is None or param.ndim != 3:
        return None

    for candidate in ckpt_key_fn(pname):
        if not candidate.endswith(matched_suffix):
            continue
        base = candidate[: -len(matched_suffix)]
        n_experts = int(param.shape[0])
        if matched_suffix == ".feed_forward.experts.gate_up_proj":
            base = base + ".feed_forward.experts"
            required = [
                key
                for expert_idx in range(n_experts)
                for key in (
                    f"{base}.{expert_idx}.w1.weight",
                    f"{base}.{expert_idx}.w3.weight",
                )
            ]
            if not all(key in keys for key in required):
                continue
            expert_tensors = []
            for expert_idx in range(n_experts):
                w1 = handle.get_tensor(f"{base}.{expert_idx}.w1.weight")
                w3 = handle.get_tensor(f"{base}.{expert_idx}.w3.weight")
                expert_tensors.append(torch.cat([w1, w3], dim=0))
            return torch.stack(expert_tensors, dim=0)

        if matched_suffix == ".feed_forward.experts.down_proj":
            base = base + ".feed_forward.experts"
            required = [
                f"{base}.{expert_idx}.w2.weight"
                for expert_idx in range(n_experts)
            ]
            if not all(key in keys for key in required):
                continue
            return torch.stack([handle.get_tensor(key) for key in required], dim=0)

        if matched_suffix == ".mlp.experts.gate_up_proj":
            base = base + ".mlp.experts"
            required = [
                key
                for expert_idx in range(n_experts)
                for key in (
                    f"{base}.{expert_idx}.gate_proj.weight",
                    f"{base}.{expert_idx}.up_proj.weight",
                )
            ]
            if not all(key in keys for key in required):
                continue
            expert_tensors = []
            for expert_idx in range(n_experts):
                gate = handle.get_tensor(f"{base}.{expert_idx}.gate_proj.weight")
                up = handle.get_tensor(f"{base}.{expert_idx}.up_proj.weight")
                expert_tensors.append(torch.cat([gate, up], dim=0))
            return torch.stack(expert_tensors, dim=0)

        if matched_suffix == ".mlp.experts.down_proj":
            base = base + ".mlp.experts"
            required = [
                f"{base}.{expert_idx}.down_proj.weight"
                for expert_idx in range(n_experts)
            ]
            if not all(key in keys for key in required):
                continue
            return torch.stack([handle.get_tensor(key) for key in required], dim=0)

    return None


def _try_load_fused_experts_sharded(
    base_path,
    weight_map: dict[str, str],
    pname: str,
    param: torch.nn.Parameter,
    ckpt_key_fn,
    resolve_shard_path=None,
) -> "torch.Tensor | None":
    """Reconstruct a fused MoE expert tensor from a sharded checkpoint index."""
    from safetensors import safe_open

    def _load_keys(required: list[str]) -> dict[str, torch.Tensor] | None:
        by_shard: dict[str, list[str]] = {}
        for key in required:
            shard = weight_map.get(key)
            if shard is None:
                return None
            by_shard.setdefault(shard, []).append(key)

        out: dict[str, torch.Tensor] = {}
        for shard, keys in by_shard.items():
            shard_path = resolve_shard_path(shard) if resolve_shard_path else base_path / shard
            if shard_path is None:
                return None
            if not shard_path.exists():
                return None
            with safe_open(str(shard_path), framework="pt") as handle:
                for key in keys:
                    out[key] = handle.get_tensor(key)
        return out

    pname = _canonical_param_name(pname)
    suffixes = (
        ".feed_forward.experts.gate_up_proj",
        ".feed_forward.experts.down_proj",
        ".mlp.experts.gate_up_proj",
        ".mlp.experts.down_proj",
    )
    matched_suffix = next((suffix for suffix in suffixes if pname.endswith(suffix)), None)
    if matched_suffix is None or param.ndim != 3:
        return None

    n_experts = int(param.shape[0])
    for candidate in ckpt_key_fn(pname):
        if not candidate.endswith(matched_suffix):
            continue
        base = candidate[: -len(matched_suffix)]

        if matched_suffix == ".feed_forward.experts.gate_up_proj":
            expert_base = base + ".feed_forward.experts"
            required = [
                key
                for expert_idx in range(n_experts)
                for key in (
                    f"{expert_base}.{expert_idx}.w1.weight",
                    f"{expert_base}.{expert_idx}.w3.weight",
                )
            ]
            tensors = _load_keys(required)
            if tensors is None:
                continue
            return torch.stack(
                [
                    torch.cat(
                        [
                            tensors[f"{expert_base}.{expert_idx}.w1.weight"],
                            tensors[f"{expert_base}.{expert_idx}.w3.weight"],
                        ],
                        dim=0,
                    )
                    for expert_idx in range(n_experts)
                ],
                dim=0,
            )

        if matched_suffix == ".feed_forward.experts.down_proj":
            expert_base = base + ".feed_forward.experts"
            required = [
                f"{expert_base}.{expert_idx}.w2.weight"
                for expert_idx in range(n_experts)
            ]
            tensors = _load_keys(required)
            if tensors is None:
                continue
            return torch.stack([tensors[key] for key in required], dim=0)

        if matched_suffix == ".mlp.experts.gate_up_proj":
            expert_base = base + ".mlp.experts"
            required = [
                key
                for expert_idx in range(n_experts)
                for key in (
                    f"{expert_base}.{expert_idx}.gate_proj.weight",
                    f"{expert_base}.{expert_idx}.up_proj.weight",
                )
            ]
            tensors = _load_keys(required)
            if tensors is None:
                continue
            return torch.stack(
                [
                    torch.cat(
                        [
                            tensors[f"{expert_base}.{expert_idx}.gate_proj.weight"],
                            tensors[f"{expert_base}.{expert_idx}.up_proj.weight"],
                        ],
                        dim=0,
                    )
                    for expert_idx in range(n_experts)
                ],
                dim=0,
            )

        if matched_suffix == ".mlp.experts.down_proj":
            expert_base = base + ".mlp.experts"
            required = [
                f"{expert_base}.{expert_idx}.down_proj.weight"
                for expert_idx in range(n_experts)
            ]
            tensors = _load_keys(required)
            if tensors is None:
                continue
            return torch.stack([tensors[key] for key in required], dim=0)

    return None


@torch.no_grad()
def load_module_fp16_from_checkpoint(
    module: torch.nn.Module,
    hf_model_name: str,
    *,
    verbose: bool = False,
) -> bool:
    """Load FP16 weights for one pipeline *module* from the HF checkpoint.

    Uses ``safetensors.safe_open`` to stream individual tensors — never
    materialises the full checkpoint into RAM.  The module's meta-device
    parameters are populated with their trained FP16 values, ready for
    ``prepare_nf4()`` to quantise.

    Pipeline parameter names (e.g. ``layers.0.layer.self_attn.q_proj.weight``)
    differ from checkpoint keys (``model.layers.0.self_attn.q_proj.weight``).
    This function tries the pipeline name and a suffix-matched key.

    Returns ``True`` if every module parameter was loaded, ``False`` on
    any failure.
    """
    import json as _json
    from pathlib import Path as _Path
    from safetensors import safe_open
    from transformers.utils.hub import cached_file as _cached_file

    # Find checkpoint files.
    try:
        _idx = _cached_file(hf_model_name, "model.safetensors.index.json", cache_dir=None)
    except OSError:
        _idx = None

    # Build a list of (pipeline_name, parameter) for params still on meta.
    _needed: list[tuple[str, torch.nn.Parameter]] = []
    for _n, _p in module.named_parameters():
        if _p.device.type != "meta":
            continue
        if _p.requires_grad:
            continue  # LoRA adapter — initialised by PEFT
        _needed.append((_n, _p))

    if not _needed:
        return True  # nothing to load
    _owner_map = _build_param_owner_map(module)
    _ckpt_keys = _build_ckpt_key_fn(module)

    if _idx is not None and _Path(_idx).exists():
        # Sharded checkpoint.
        _base = _Path(_idx).parent
        with open(_idx) as _f:
            _wm = _json.load(_f)["weight_map"]
        # Group by shard for efficient loading.
        _shard_reqs: dict[str, list[tuple[str, torch.nn.Parameter]]] = {}
        for _n, _p in _needed:
            _found = False
            for _ck in _ckpt_keys(_n):
                if _ck in _wm:
                    _s = _wm[_ck]
                    _shard_reqs.setdefault(_s, []).append((_ck, _p))
                    _found = True
                    break
            if not _found:
                if verbose:
                    print(f"  load_module: no checkpoint key for {_n}", flush=True)
                return False
        for _s, _items in _shard_reqs.items():
            _sp = _base / _s
            if not _sp.exists():
                return False
            with safe_open(str(_sp), framework="pt") as _f:
                for _ck, _p in _items:
                    _t = _f.get_tensor(_ck)
                    try:
                        _owner, _pname = _owner_map.get(id(_p), (None, None))
                        _replace_param_data(
                            _p,
                            _t.to(device="cpu", dtype=_p.dtype, non_blocking=True),
                            owner=_owner,
                            pname=_pname,
                        )
                    except (RuntimeError, TypeError):
                        if verbose:
                            print(f"  load_module: can't set data for {_ck}", flush=True)
                        return False
    else:
        # Single-file checkpoint.
        try:
            _sf = _cached_file(hf_model_name, "model.safetensors", cache_dir=None)
        except OSError:
            _sf = None
        if _sf is None or not _Path(_sf).exists():
            return False
        with safe_open(str(_sf), framework="pt") as _f:
            _all = set(_f.keys())
            for _n, _p in _needed:
                _found = False
                for _ck in _ckpt_keys(_n):
                    if _ck in _all:
                        _t = _f.get_tensor(_ck)
                        try:
                            _owner, _pname = _owner_map.get(id(_p), (None, None))
                            _replace_param_data(
                                _p,
                                _t.to(device="cpu", dtype=_p.dtype, non_blocking=True),
                                owner=_owner,
                                pname=_pname,
                            )
                        except (RuntimeError, TypeError):
                            if verbose:
                                print(f"  load_module: can't set data for {_ck}", flush=True)
                            return False
                        _found = True
                        break
                if not _found:
                    _fused = _try_load_fused_experts(_f, _all, _n, _p, _ckpt_keys)
                    if _fused is None:
                        if verbose:
                            print(f"  load_module: no checkpoint key for {_n}", flush=True)
                        return False
                    try:
                        _owner, _pname = _owner_map.get(id(_p), (None, None))
                        _replace_param_data(
                            _p,
                            _fused.to(device="cpu", dtype=_p.dtype, non_blocking=True),
                            owner=_owner,
                            pname=_pname,
                        )
                    except (RuntimeError, TypeError):
                        if verbose:
                            print(f"  load_module: can't set fused data for {_n}", flush=True)
                        return False

    return True


@torch.no_grad()
def stream_load_and_quantize_module(
    module: torch.nn.Module,
    hf_model_name: str,
    *,
    min_numel: int = 4096,
    cache_dir: Optional[Path | str] = None,
    blocksize: int = 64,
    quant_type: str = "nf4",
    verbose: bool = False,
) -> Optional[NF4Stats]:
    """Load and NF4-quantize a meta-device module in a single streaming pass.

    Replaces the two-step ``load_module_fp16_from_checkpoint`` + ``prepare_nf4``
    sequence used in the ``--low-rss-nf4-build`` path.  For each frozen param:

    - NF4-eligible + cache hit  → load tiny cache file, skip FP16 load entirely
    - NF4-eligible + cache miss → load single FP16 tensor, quantize immediately,
      free FP16 before moving to next param
    - Non-eligible (small/grad) → load FP16, keep

    Peak RSS = accumulated NF4 payloads so far + one FP16 tensor, rather than
    the entire module in FP16 simultaneously.

    Returns ``NF4Stats`` on success, ``None`` on any checkpoint key miss.
    """
    import json as _json
    from pathlib import Path as _Path
    from safetensors import safe_open
    from transformers.utils.hub import cached_file as _cached_file
    from bitsandbytes.functional import quantize_4bit

    try:
        _idx = _cached_file(hf_model_name, "model.safetensors.index.json", cache_dir=None)
    except OSError:
        _idx = None

    cache_root = _Path(cache_dir) if cache_dir else None
    _owner_map = _build_param_owner_map(module)
    _ckpt_keys = _build_ckpt_key_fn(module)
    _global_name = _build_global_name_fn(module)

    def _nf4_eligible(param: torch.nn.Parameter) -> bool:
        return (
            param.ndim >= 2
            and param.numel() >= min_numel
            and param.dtype in (torch.float16, torch.bfloat16, torch.float32)
        )

    def _quantize_and_attach(
        name: str, param: torch.nn.Parameter, data: torch.Tensor, stats: NF4Stats,
    ) -> None:
        orig_shape = tuple(data.shape)
        weight = data.contiguous()
        if weight.ndim > 2:
            weight = weight.reshape(-1, weight.shape[-1])
        quantized, q_state = quantize_4bit(
            weight, blocksize=blocksize, compress_statistics=False, quant_type=quant_type,
        )
        del weight
        payload = NF4Payload(
            quantized=_pin_cpu(quantized),
            absmax=_pin_cpu(q_state.absmax),
            code=_pin_cpu(q_state.code),
            shape=orig_shape,
            dtype=q_state.dtype,
            blocksize=int(q_state.blocksize),
            quant_type=str(q_state.quant_type),
            source_numel=int(param.numel()),
            source_bytes=int(param.numel() * param.element_size()),
            payload_bytes=_payload_bytes(quantized, q_state.absmax, q_state.code),
        )
        cache_path = _cache_path(cache_root, _global_name(name)) if cache_root else None
        if cache_path:
            _save_payload_to_cache(cache_path, payload, name=_global_name(name))
            stats.cache_writes += 1
            stats.cache_misses += 1
        setattr(param, NF4_ATTR, payload)
        _owner, _pname = _owner_map.get(id(param), (None, None))
        _replace_param_data(
            param, torch.empty(0, dtype=payload.dtype, device="cpu"),
            owner=_owner, pname=_pname,
        )
        stats.tensors += 1
        stats.source_bytes += payload.source_bytes
        stats.payload_bytes += payload.payload_bytes

    def _attach_from_cache(
        name: str, param: torch.nn.Parameter, stats: NF4Stats,
    ) -> bool:
        if cache_root is None:
            return False
        payload = _load_payload_from_cache(
            _cache_path(cache_root, _global_name(name)), param, blocksize=blocksize,
            quant_type=quant_type, name=_global_name(name),
        )
        if payload is None:
            return False
        setattr(param, NF4_ATTR, payload)
        _owner, _pname = _owner_map.get(id(param), (None, None))
        _replace_param_data(
            param, torch.empty(0, dtype=payload.dtype, device="cpu"),
            owner=_owner, pname=_pname,
        )
        stats.tensors += 1
        stats.source_bytes += payload.source_bytes
        stats.payload_bytes += payload.payload_bytes
        stats.cache_hits += 1
        return True

    # Collect params that need attention: on meta device, not LoRA, not already processed.
    _needed: list[tuple[str, torch.nn.Parameter]] = []
    for _n, _p in module.named_parameters():
        if _p.requires_grad:
            continue
        if hasattr(_p, NF4_ATTR):
            _s = cast(NF4Payload, getattr(_p, NF4_ATTR))
            # Already quantized — count it in stats at the end.
            continue
        if _p.device.type != "meta" and _p.data.numel() != 0:
            continue  # already populated non-NF4 param
        _needed.append((_n, _p))

    stats = NF4Stats()

    # Count already-attached payloads from a prior prepare_nf4_from_cache pass.
    for _n, _p in module.named_parameters():
        if hasattr(_p, NF4_ATTR):
            _pl = cast(NF4Payload, getattr(_p, NF4_ATTR))
            stats.tensors += 1
            stats.source_bytes += _pl.source_bytes
            stats.payload_bytes += _pl.payload_bytes

    if not _needed:
        if verbose:
            print(
                f"  stream_nf4: {stats.tensors} tensors already processed "
                f"({stats.source_bytes/1024**3:.2f} GiB -> {stats.payload_bytes/1024**3:.2f} GiB)",
                flush=True,
            )
        return stats

    if _idx is not None and _Path(_idx).exists():
        # Sharded checkpoint.
        _base = _Path(_idx).parent
        with open(_idx) as _f:
            _wm = _json.load(_f)["weight_map"]

        def _resolve_shard_path(shard: str) -> _Path | None:
            path = _base / shard
            if path.exists():
                return path
            try:
                fetched = _cached_file(hf_model_name, shard, cache_dir=None)
            except OSError:
                return None
            fetched_path = _Path(fetched)
            return fetched_path if fetched_path.exists() else None

        # Phase 1: serve cache hits without touching the checkpoint shards.
        _load_needed: list[tuple[str, torch.nn.Parameter, str]] = []
        for _n, _p in _needed:
            if _nf4_eligible(_p) and _attach_from_cache(_n, _p, stats):
                continue
            _found = False
            for _ck in _ckpt_keys(_n):
                if _ck in _wm:
                    _load_needed.append((_n, _p, _ck))
                    _found = True
                    break
            if not _found:
                _fused = _try_load_fused_experts_sharded(
                    _base,
                    _wm,
                    _n,
                    _p,
                    _ckpt_keys,
                    resolve_shard_path=_resolve_shard_path,
                )
                if _fused is None:
                    if verbose:
                        print(f"  stream_nf4: no checkpoint key for {_n}", flush=True)
                    return None
                _fused = _fused.to(device="cpu", dtype=_p.dtype)
                if _nf4_eligible(_p):
                    _quantize_and_attach(_n, _p, _fused, stats)
                    del _fused
                    continue
                _owner, _pname = _owner_map.get(id(_p), (None, None))
                try:
                    _replace_param_data(_p, _fused, owner=_owner, pname=_pname)
                except (RuntimeError, TypeError):
                    if verbose:
                        print(f"  stream_nf4: can't set fused data for {_n}", flush=True)
                    return None

        # Phase 2: open each shard once, process tensor by tensor.
        _shard_groups: dict[str, list[tuple[str, torch.nn.Parameter, str]]] = {}
        for _n, _p, _ck in _load_needed:
            _shard_groups.setdefault(_wm[_ck], []).append((_n, _p, _ck))

        for _shard, _items in _shard_groups.items():
            _sp = _resolve_shard_path(_shard)
            if _sp is None or not _sp.exists():
                return None
            with safe_open(str(_sp), framework="pt") as _f:
                for _n, _p, _ck in _items:
                    _t = _f.get_tensor(_ck).to(device="cpu", dtype=_p.dtype)
                    if _nf4_eligible(_p):
                        _quantize_and_attach(_n, _p, _t, stats)
                        del _t
                    else:
                        _owner, _pname = _owner_map.get(id(_p), (None, None))
                        try:
                            _replace_param_data(_p, _t, owner=_owner, pname=_pname)
                        except (RuntimeError, TypeError):
                            if verbose:
                                print(f"  stream_nf4: can't set data for {_n}", flush=True)
                            return None
    else:
        # Single-file checkpoint.
        try:
            _sf = _cached_file(hf_model_name, "model.safetensors", cache_dir=None)
        except OSError:
            _sf = None
        if _sf is None or not _Path(_sf).exists():
            return None

        with safe_open(str(_sf), framework="pt") as _f:
            _all = set(_f.keys())
            for _n, _p in _needed:
                # Cache hit: skip FP16 load entirely.
                if _nf4_eligible(_p) and _attach_from_cache(_n, _p, stats):
                    continue
                # Load from checkpoint.
                _t = None
                for _ck in _ckpt_keys(_n):
                    if _ck in _all:
                        _t = _f.get_tensor(_ck).to(device="cpu", dtype=_p.dtype)
                        break
                if _t is None:
                    _t = _try_load_fused_experts(_f, _all, _n, _p, _ckpt_keys)
                    if _t is not None:
                        _t = _t.to(device="cpu", dtype=_p.dtype)
                if _t is None:
                    if verbose:
                        print(f"  stream_nf4: no checkpoint key for {_n}", flush=True)
                    return None
                if _nf4_eligible(_p):
                    _quantize_and_attach(_n, _p, _t, stats)
                    del _t
                else:
                    _owner, _pname = _owner_map.get(id(_p), (None, None))
                    try:
                        _replace_param_data(_p, _t, owner=_owner, pname=_pname)
                    except (RuntimeError, TypeError):
                        if verbose:
                            print(f"  stream_nf4: can't set data for {_n}", flush=True)
                        return None

    if verbose:
        print(
            f"  nf4 total: {stats.tensors} tensors, "
            f"{stats.source_bytes/1024**3:.2f} GiB -> {stats.payload_bytes/1024**3:.2f} GiB payload "
            f"(compression {stats.compression:.2f}x, "
            f"cache hits={stats.cache_hits} misses={stats.cache_misses} writes={stats.cache_writes})",
            flush=True,
        )
    return stats


@torch.no_grad()
def upload_stream(
    module: torch.nn.Module,
    device_id: int,
    *,
    verbose: bool = True,
) -> int:
    """Phase 2: upload all params/buffers of *module* to *device_id*.

    NF4-eligible frozen parameters are uploaded compressed and dequantized into
    the existing Parameter data on the target GPU. Everything else uploads as a
    regular tensor.

    Ported from roundpipe_nf4.py::upload_layers_nf4().
    """
    from bitsandbytes.functional import QuantState, dequantize_4bit

    device = torch.device(f"cuda:{device_id}")
    tensors = 0
    t0 = time.time()

    for name, param in module.named_parameters():
        if param.data.device == device:
            continue

        payload = getattr(param, NF4_ATTR, None)
        if payload is not None:
            quantized_cpu, absmax_cpu, code_cpu = payload.quantized, payload.absmax, payload.code
            shape, dtype = payload.shape, payload.dtype

            q_gpu = quantized_cpu.to(device, non_blocking=False)
            a_gpu = absmax_cpu.to(device, non_blocking=False)
            c_gpu = code_cpu.to(device, non_blocking=False)
            q_state = QuantState(
                absmax=a_gpu, shape=shape, code=c_gpu,
                blocksize=payload.blocksize, quant_type=payload.quant_type, dtype=dtype,
            )

            # Dequant NF4 to FP16 on GPU (same as RoundPipe's upload_layers_nf4)
            weight = dequantize_4bit(q_gpu, q_state).contiguous()
            param.data = weight
            tensors += 1

            if verbose:
                mib = quantized_cpu.numel() * quantized_cpu.element_size() / 1024**2
                print(f"  stream {name}: nf4 {list(shape)} -> {mib:.1f} MiB on GPU", flush=True)
        else:
            param.data = param.data.to(device, non_blocking=False)
            tensors += 1

    for buf in module.buffers():
        if buf.data.device == device:
            continue
        buf.data = buf.data.to(device, non_blocking=False)

    dt = time.time() - t0
    log_event("upload_stream", device=device_id, tensors=tensors, seconds=round(dt, 1))
    if verbose:
        print(f"  device {device_id}: {tensors} tensors in {dt:.1f}s", flush=True)
    return tensors


def _record_consumer_streams(t: torch.Tensor) -> None:
    """Tell the caching allocator which streams read *t* besides its allocator.

    Weights are materialized on side streams (param_upstream, NF4 prefetch)
    but read by kernels on the default/compute stream. Without
    ``record_stream`` a later ``free_weights`` returns the block to the
    allocating stream's pool immediately, and the next layer's upload on that
    stream can overwrite it while queued compute kernels still read it. That
    corruption only appears when nothing synchronizes (no timing events, no
    ``.item()``), which is how it hid in timing-enabled runs.
    """
    if not t.is_cuda or t.numel() == 0:
        return
    device = t.device
    current = torch.cuda.current_stream(device)
    default = torch.cuda.default_stream(device)
    t.record_stream(default)
    if current != default:
        t.record_stream(current)


@torch.no_grad()
def ensure_weights(module: torch.nn.Module, device_id: int) -> int:
    """Upload NF4 payloads to GPU and dequant to FP16 for all params in *module*.

    Opposite of free_weights(). Called before a stage's forward pass.
    Only affects params that still have NF4 payload attached and empty data.
    """
    device = torch.device(f"cuda:{device_id}")
    tensors = 0
    dequantize_4bit = None
    QuantState = None
    _ensure_owner_map = _build_param_owner_map(module)
    for name, param in module.named_parameters():
        fp16_payload = getattr(param, FP16_ATTR, None)
        if fp16_payload is not None:
            if param.data.numel() > 0:
                if param.data.device == device:
                    continue
                # Shared FP16-staged param reached from a different device context:
                # drop the current materialization and re-upload for this device.
                param.data = torch.empty(0, dtype=param.dtype, device=param.device)
            dst = torch.empty(fp16_payload.shape, dtype=fp16_payload.dtype, device=device)
            copy_tensor_chunked(fp16_payload.data, dst, chunk_bytes=DEFAULT_CHUNK_UPLOAD_BYTES, non_blocking=True)
            param.data = dst
            _record_consumer_streams(dst)
            tensors += 1
            continue
        payload = getattr(param, NF4_ATTR, None)
        if payload is None:
            if param.data.numel() > 0 and param.data.device != device:
                if param.requires_grad:
                    raise RuntimeError(
                        f"trainable shared parameter {name!r} is on {param.data.device}, "
                        f"but module is running on {device}; Stratum cannot safely move "
                        "trainable parameters between stages"
                    )
                param.data = param.data.to(device, non_blocking=True)
                _record_consumer_streams(param.data)
                tensors += 1
            continue
        if param.data.numel() > 0:
            if param.data.device == device:
                continue  # already has FP16 data on the target device
            # Shared frozen weights can be used by prefix and postfix on
            # different GPUs. Re-materialize from the CPU NF4 payload instead
            # of trying to keep one Parameter's data on two devices.
            # For meta-device params (from cache fast-path), force CPU.
            _target_dev = "cpu" if param.device.type == "meta" else param.device
            _owner, _pname = _ensure_owner_map.get(id(param), (None, None))
            _replace_param_data(
                param,
                torch.empty(0, dtype=param.dtype, device=_target_dev),
                owner=_owner, pname=_pname,
            )
        if dequantize_4bit is None or QuantState is None:
            from bitsandbytes.functional import QuantState as _QuantState
            from bitsandbytes.functional import dequantize_4bit as _dequantize_4bit
            QuantState = _QuantState
            dequantize_4bit = _dequantize_4bit
        quantized_cpu, absmax_cpu, code_cpu = payload.quantized, payload.absmax, payload.code
        shape, dtype = payload.shape, payload.dtype
        q_gpu = quantized_cpu.to(device, non_blocking=True)
        a_gpu = absmax_cpu.to(device, non_blocking=True)
        c_gpu = code_cpu.to(device, non_blocking=True)
        q_state = QuantState(
            absmax=a_gpu, shape=shape, code=c_gpu,
            blocksize=payload.blocksize, quant_type=payload.quant_type, dtype=dtype,
        )
        _owner2, _pname2 = _ensure_owner_map.get(id(param), (None, None))
        _dequantized = dequantize_4bit(q_gpu, q_state).contiguous()
        _record_consumer_streams(_dequantized)
        _replace_param_data(
            param,
            _dequantized,
            owner=_owner2, pname=_pname2,
        )
        tensors += 1
    for buf in module.buffers():
        _buf_replaced = False
        if buf.device.type == "meta":
            # Meta buffer — materialize a CPU buffer of the same shape.
            try:
                buf.data = torch.empty(buf.shape, dtype=buf.dtype, device="cpu")
            except (RuntimeError, TypeError):
                # Direct .data replacement blocked — find the owner module
                # and replace via register_buffer.
                for _m_name, _submod in module.named_modules():
                    for _b_name, _b in _submod.named_buffers(recurse=False):
                        if _b is buf:
                            new_b = torch.empty(buf.shape, dtype=buf.dtype, device="cpu")
                            _submod.register_buffer(_b_name, new_b)
                            buf = new_b
                            _buf_replaced = True
                            break
                    else:
                        continue
                    break
        if _buf_replaced:
            # Already on CPU from register_buffer above.
            buf.data = buf.data.to(device, non_blocking=True)
            _record_consumer_streams(buf.data)
            tensors += 1
        elif buf.data.device != device:
            buf.data = buf.data.to(device, non_blocking=True)
            _record_consumer_streams(buf.data)
            tensors += 1
    return tensors


@torch.no_grad()
def prefetch_weights(module: torch.nn.Module, device_id: int) -> NF4Prefetch:
    """Start async NF4 payload H2D copies for empty streamed params.

    This does not mutate parameter data. Call `NF4Prefetch.finalize()` before
    running the module to fence the copy stream and dequantize into FP16 data.
    If there is nothing to upload, the returned object is a cheap no-op.
    """
    device = torch.device(f"cuda:{device_id}")
    owner_map = _build_param_owner_map(module)
    entries: list[_PrefetchEntry] = []
    for name, param in module.named_parameters():
        payload = getattr(param, NF4_ATTR, None)
        if payload is None:
            continue
        if param.data.numel() > 0 and param.data.device == device:
            continue
        _owner, _pname = owner_map.get(id(param), (None, None))
        entries.append(
            _PrefetchEntry(
                param=param,
                payload=cast(NF4Payload, payload),
                quantized=cast(NF4Payload, payload).quantized,
                absmax=cast(NF4Payload, payload).absmax,
                code=cast(NF4Payload, payload).code,
                owner=_owner,
                pname=_pname,
            )
        )

    if not entries:
        return NF4Prefetch([], device)

    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is not available for NF4 prefetch to {device}")

    stream = torch.cuda.Stream(device=device)
    prefetched: list[_PrefetchEntry] = []
    with torch.cuda.device(device), torch.cuda.stream(stream):
        for entry in entries:
            prefetched.append(
                _PrefetchEntry(
                    param=entry.param,
                    payload=entry.payload,
                    quantized=entry.quantized.to(device, non_blocking=True),
                    absmax=entry.absmax.to(device, non_blocking=True),
                    code=entry.code.to(device, non_blocking=True),
                    owner=entry.owner,
                    pname=entry.pname,
                )
            )
        event = torch.cuda.Event()
        stream.record_event(event)
    return NF4Prefetch(prefetched, device=device, stream=stream, event=event)


@torch.no_grad()
def ensure_prefetched_weights(
    module: torch.nn.Module,
    device_id: int,
    prefetch: Optional[NF4Prefetch],
) -> int:
    """Finalize a matching prefetch or fall back to synchronous ensure."""
    if prefetch is None:
        return ensure_weights(module, device_id)
    if prefetch.device != torch.device(f"cuda:{device_id}"):
        raise ValueError(f"prefetch device {prefetch.device} does not match cuda:{device_id}")
    # Prefetch only stages NF4 payload tensors. The regular ensure path still
    # has to move non-NF4 frozen params and buffers, matching upload_stream().
    return prefetch.finalize() + ensure_weights(module, device_id)


@torch.no_grad()
def free_weights(module: torch.nn.Module) -> int:
    """Free FP16 weight data for NF4-eligible params in *module*.

    Opposite of ensure_weights(). Called after a stage's backward pass.
    Resets param.data to empty(0), keeping NF4 payload for next upload.
    """
    tensors = 0
    for name, param in module.named_parameters():
        if not hasattr(param, NF4_ATTR) and not hasattr(param, FP16_ATTR):
            continue
        if param.data.numel() == 0:
            continue
        # Defer allocator reuse until work already queued on the default and
        # freeing streams (which may read this weight) has finished.
        _record_consumer_streams(param.data)
        param.data = torch.empty(0, dtype=param.dtype, device=param.device)
        tensors += 1
    return tensors


@torch.no_grad()
def snapshot_module_buffers(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Clone all non-empty buffers to CPU for recompute restore.

    Call this before a group's forward pass.  Pass the result to
    ``restore_module_buffers`` inside the recompute closure so the recompute
    sees the same pre-forward buffer state as the original forward.

    Buffers that could be mutated during a forward pass (e.g. BatchNorm running
    statistics, causal-conv hidden state) must be restored before recompute or
    the recomputed activations will differ from the originals, producing wrong
    gradients.  All non-empty buffers are snapshotted regardless of device so
    the mechanism works in both CUDA and CPU (test) environments.
    """
    snap: dict[str, torch.Tensor] = {}
    for name, buf in module.named_buffers():
        if buf.numel() > 0:
            snap[name] = buf.detach().to("cpu", non_blocking=False).clone()
    return snap


@torch.no_grad()
def restore_module_buffers(
    module: torch.nn.Module,
    snapshot: dict[str, torch.Tensor],
) -> int:
    """Restore buffers from a pre-forward snapshot before a recompute pass.

    Each entry in *snapshot* is copied back to the buffer's current device so
    the recompute forward sees the same buffer values as the original forward.
    Returns the number of buffers restored.
    """
    if not snapshot:
        return 0
    buf_map = dict(module.named_buffers())
    restored = 0
    for name, cpu_clone in snapshot.items():
        buf = buf_map.get(name)
        if buf is None:
            continue
        buf.data.copy_(cpu_clone.to(buf.device, non_blocking=False))
        restored += 1
    return restored


@torch.no_grad()
def prepare_nf4_from_cache(
    module: torch.nn.Module,
    cache_dir: str | Path | None,
    *,
    min_numel: int = 4096,
    blocksize: int = 64,
    quant_type: str = "nf4",
    verbose: bool = True,
) -> NF4Stats | None:
    """Load NF4 payloads from cache for all qualifying parameters in *module*.

    Unlike ``prepare_nf4()``, this does NOT require the original FP16 weight
    data — it works on meta-device parameters (shape/dtype metadata only).
    This allows loading a model directly into NF4 format without ever
    materialising the FP16 weights, saving ~2x model size in host RAM.

    Returns ``NF4Stats`` if every qualifying parameter had a cache hit.
    Returns ``None`` on any cache miss — the caller should fall back to
    the normal FP16 load + ``prepare_nf4()`` path.

    Parameters are left with ``data = empty(0)`` on CPU after a payload is
    attached, matching the contract of ``prepare_nf4()``.
    """
    if cache_dir is None:
        return None

    cache_root = Path(cache_dir)
    stats = NF4Stats()
    _owner_map = _build_param_owner_map(module)

    _global_name = _build_global_name_fn(module)
    for name, param in module.named_parameters():
        if param.requires_grad:
            continue
        if param.ndim < 2:
            continue
        if param.numel() < min_numel:
            continue
        if param.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            continue
        if hasattr(param, NF4_ATTR):
            payload = cast(NF4Payload, getattr(param, NF4_ATTR))
            stats.tensors += 1
            stats.source_bytes += payload.source_bytes
            stats.payload_bytes += payload.payload_bytes
            continue

        cache_name = _global_name(name)
        cache_path = _cache_path(cache_root, cache_name)
        payload = _load_payload_from_cache(
            cache_path, param, blocksize=blocksize, quant_type=quant_type,
            name=cache_name,
        )
        if payload is None:
            if verbose:
                print(f"  nf4 cache miss: {name} — requires FP16 load", flush=True)
            return None  # caller must fall back

        stats.cache_hits += 1
        setattr(param, NF4_ATTR, payload)
        # Move param from meta to CPU with empty data so downstream
        # ensure_weights() can set gpu-dequantized tensor data.
        _owner, _pname = _owner_map.get(id(param), (None, None))
        _replace_param_data(
            param,
            torch.empty(0, dtype=payload.dtype, device="cpu"),
            owner=_owner, pname=_pname,
        )
        stats.tensors += 1
        stats.source_bytes += payload.source_bytes
        stats.payload_bytes += payload.payload_bytes

    if verbose:
        print(f"  nf4 from cache: {stats.tensors} tensors, "
              f"{stats.source_bytes/1024**3:.2f} GiB source -> "
              f"{stats.payload_bytes/1024**3:.2f} GiB payload "
              f"(cache hits={stats.cache_hits})",
              flush=True)
    return stats


def _replace_param_data(
    param: torch.nn.Parameter,
    new_data: torch.Tensor,
    owner: torch.nn.Module | None = None,
    pname: str | None = None,
) -> None:
    """Set *param*'s data to *new_data*, handling custom Parameter subclasses.

    Standard ``torch.nn.Parameter`` instances accept ``param.data = tensor``.
    Custom subclasses (PEFT LoRA, bitsandbytes quantized, etc.) may reject
    direct ``.data`` assignment.  When *owner* and *pname* are provided the
    param is replaced in the parent module's ``_parameters`` OrderdDict,
    which works for all parameter types.
    """
    try:
        param.data = new_data
        return
    except (RuntimeError, TypeError):
        pass
    if owner is not None and pname is not None:
        new_param = torch.nn.Parameter(new_data, requires_grad=param.requires_grad)
        for attr in (NF4_ATTR, FP16_ATTR):
            if hasattr(param, attr):
                setattr(new_param, attr, getattr(param, attr))
        owner.register_parameter(pname, new_param)


def _build_param_owner_map(
    module: torch.nn.Module,
) -> dict[int, tuple[torch.nn.Module, str]]:
    """Build a dict mapping parameter ids to ``(owner_module, param_name)``."""
    pmap: dict[int, tuple[torch.nn.Module, str]] = {}
    for _m_name, _submodule in module.named_modules():
        for _p_name, _p in _submodule.named_parameters(recurse=False):
            pmap[id(_p)] = (_submodule, _p_name)
    return pmap


def checkpoint_tensor_files(hf_model_name: str) -> dict[str, str]:
    """Map every tensor name in a HF safetensors checkpoint to its local file."""
    import json as _json
    import struct as _struct
    from transformers.utils.hub import cached_file as _cached_file

    try:
        index = _cached_file(hf_model_name, "model.safetensors.index.json", cache_dir=None)
    except OSError:
        index = None
    if index and Path(index).exists():
        weight_map = _json.loads(Path(index).read_text())["weight_map"]
        files = {f: _cached_file(hf_model_name, f, cache_dir=None) for f in sorted(set(weight_map.values()))}
        return {k: str(files[f]) for k, f in weight_map.items()}
    single = _cached_file(hf_model_name, "model.safetensors", cache_dir=None)
    with open(single, "rb") as fh:
        header = _json.loads(fh.read(_struct.unpack("<Q", fh.read(8))[0]))
    return {k: str(single) for k in header if k != "__metadata__"}


@torch.no_grad()
def load_persistent_buffers(module: torch.nn.Module, hf_model_name: str, *, verbose: bool = True) -> int:
    """Copy every persistent buffer stored in the checkpoint into *module*.

    The streaming (meta-device) build loads parameters only. Buffers keep their
    constructor values, which is wrong for trained buffers such as LFM2-MoE's
    router ``expert_bias``: left at zero, tokens route to different experts.
    Returns the number of buffers loaded.
    """
    from safetensors import safe_open

    ckpt_keys = _build_ckpt_key_fn(module)
    files = checkpoint_tensor_files(hf_model_name)
    # Wrappers such as CheckpointedModule report an inner module's buffers
    # under their own names (so checkpoint keys resolve), so update the
    # tensor in place, or, for meta buffers, every module that really owns it.
    owners: dict[int, list[tuple[torch.nn.Module, str]]] = {}
    for _, owner in module.named_modules():
        for bname, buf in owner._buffers.items():
            if buf is not None:
                owners.setdefault(id(buf), []).append((owner, bname))
    by_file: dict[str, list[tuple[torch.Tensor, str]]] = {}
    missing: list[str] = []
    for full, buf in module.named_buffers():
        entries = owners.get(id(buf), [])
        if not entries or all(b in o._non_persistent_buffers_set for o, b in entries):
            continue
        key = next((k for k in ckpt_keys(full) if k in files), None)
        if key is None:
            missing.append(full)
            continue
        by_file.setdefault(files[key], []).append((buf, key))
    loaded = 0
    for path, items in by_file.items():
        with safe_open(path, framework="pt") as handle:
            for buf, key in items:
                value = handle.get_tensor(key)
                if value.shape != buf.shape:
                    raise RuntimeError(f"buffer {key}: checkpoint shape {tuple(value.shape)} "
                                       f"!= module shape {tuple(buf.shape)}")
                if buf.device.type == "meta":
                    value = value.to(device="cpu", dtype=buf.dtype)
                    for owner, bname in owners[id(buf)]:
                        owner._buffers[bname] = value
                else:
                    buf.copy_(value.to(dtype=buf.dtype))
                loaded += 1
    if verbose and (loaded or missing):
        note = f", not in checkpoint (kept as built): {missing[:5]}" if missing else ""
        print(f"  stream buffers: loaded {loaded}{note}", flush=True)
    return loaded


@torch.no_grad()
def populate_from_hf_checkpoint(
    model: torch.nn.Module,
    hf_model_name: str,
    nf4_cache_dir: str | Path | None = None,
    *,
    min_numel: int = 4096,
    verbose: bool = True,
) -> bool:
    """Populate a meta-device model from NF4 cache + HF checkpoint.

    For NF4-eligible frozen parameters (2D, numel >= min_numel):
    load pre-computed NF4 payloads from ``nf4_cache_dir``.

    For non-NF4 parameters (norms, biases): stream their values from
    the HF checkpoint files using ``safetensors.safe_open`` so only
    the individual tensor (a few KB) is loaded into memory, not the
    full shard.

    For trainable parameters (LoRA adapters): left as-is — they were
    initialised on CPU by ``get_peft_model``.

    Returns ``True`` on success.  Returns ``False`` if any NF4 cache
    entry is missing or the HF checkpoint cannot be read — caller
    should fall back to the normal FP16 load path.
    """
    import json
    from pathlib import Path

    from safetensors import safe_open
    from transformers.utils.hub import cached_file

    # 1. Determine which frozen params are NF4-eligible (will come from
    #    cache) and which need HF checkpoint data (norms, biases).
    non_nf4_params: dict[str, torch.nn.Parameter] = {}

    for name, param in model.named_parameters():
        if param.requires_grad:
            continue  # LoRA adapter — already on CPU
        if param.ndim >= 2 and param.numel() >= min_numel and param.dtype in (
            torch.float16, torch.bfloat16, torch.float32,
        ):
            continue  # NF4-eligible — handled by cache below
        # Small 1D param (norm, bias) — needs HF checkpoint data
        # Skip if already populated (e.g. LoRA was placed on CPU)
        if param.device.type != "meta":
            continue
        non_nf4_params[name] = param

    # 2. Load NF4 payloads from cache.
    if nf4_cache_dir is not None:
        result = prepare_nf4_from_cache(
            model, nf4_cache_dir,
            min_numel=min_numel,
            verbose=verbose,
        )
        if result is None:
            if verbose:
                print("  populate: NF4 cache miss — falling back to FP16 load",
                      flush=True)
            return False

    # 3. Load non-NF4 params from HF checkpoint (streaming, one tensor
    #    at a time — never loads a full shard into memory).
    if non_nf4_params:
        if verbose:
            print(f"  populate: loading {len(non_nf4_params)} non-NF4 params "
                  f"from HF checkpoint", flush=True)

        # Find the local checkpoint directory and its weight index.
        try:
            # cached_file returns the local path of the index file.
            index_path = cached_file(
                hf_model_name, "model.safetensors.index.json",
                cache_dir=None,
            )
        except OSError:
            index_path = None

        if index_path is not None and Path(index_path).exists():
            # Sharded checkpoint.
            base_dir = Path(index_path).parent
            with open(index_path) as f:
                weight_map = json.load(f)["weight_map"]
            # Group requested keys by shard file.
            shard_keys: dict[str, list[str]] = {}
            for pname in non_nf4_params:
                if pname in weight_map:
                    shard = weight_map[pname]
                    shard_keys.setdefault(shard, []).append(pname)
            for shard_file, keys in shard_keys.items():
                shard_path = base_dir / shard_file
                if not shard_path.exists():
                    if verbose:
                        print(f"  populate: shard not found: {shard_path}",
                              flush=True)
                    return False
                with safe_open(str(shard_path), framework="pt") as f:
                    for key in keys:
                        tensor = f.get_tensor(key)
                        non_nf4_params[key].data = tensor.to(
                            "cpu", non_blocking=True,
                        )
        else:
            # Single safetensors file.
            try:
                single_path = cached_file(
                    hf_model_name, "model.safetensors",
                    cache_dir=None,
                )
            except OSError:
                single_path = None
            if single_path is not None and Path(single_path).exists():
                with safe_open(str(single_path), framework="pt") as f:
                    keys_in_file = set(f.keys())
                    for pname, param in non_nf4_params.items():
                        if pname not in keys_in_file:
                            if verbose:
                                print(f"  populate: key {pname} not in "
                                      f"checkpoint", flush=True)
                            return False
                        tensor = f.get_tensor(pname)
                        param.data = tensor.to("cpu", non_blocking=True)
            else:
                if verbose:
                    print("  populate: no checkpoint files found", flush=True)
                return False

    if verbose:
        # Log total RSS impact (approximate).
        nf4_bytes = sum(
            getattr(p, NF4_ATTR).payload_bytes
            for p in model.parameters()
            if hasattr(p, NF4_ATTR)
        )
        small_bytes = sum(
            p.numel() * p.element_size()
            for p in model.parameters()
            if not hasattr(p, NF4_ATTR) and p.device.type != "meta"
        )
        print(f"  populate: loaded {nf4_bytes/1024**3:.2f} GiB NF4 + "
              f"{small_bytes/1024**3:.3f} GiB small params from cache+checkpoint",
              flush=True)

    return True
