"""Metadata-only probing for REAP-style MoE pruning."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any


_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h)\.(\d+)\.")


def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return dict(obj)
    if hasattr(obj, "to_dict"):
        return dict(obj.to_dict())
    return dict(getattr(obj, "__dict__", {}))


def _text_config(config: Any) -> Any:
    return getattr(config, "text_config", None) or config


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _load_config(hf_model: str) -> Any:
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(hf_model, trust_remote_code=True)


def _load_weight_map(hf_model: str) -> tuple[dict[str, str], str | None]:
    path = Path(hf_model)
    candidates = [
        path / "model.safetensors.index.json",
        path / "pytorch_model.bin.index.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            data = json.loads(candidate.read_text(encoding="utf-8"))
            return dict(data.get("weight_map", {})), str(candidate)

    try:
        from huggingface_hub import hf_hub_download
    except ModuleNotFoundError as exc:
        raise RuntimeError("huggingface_hub is required to inspect remote tensor names") from exc

    errors: list[str] = []
    for filename in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        try:
            index_path = hf_hub_download(hf_model, filename, local_files_only=False)
            data = json.loads(Path(index_path).read_text(encoding="utf-8"))
            return dict(data.get("weight_map", {})), index_path
        except Exception as exc:  # noqa: BLE001 - keep both attempts in the manifest.
            errors.append(f"{filename}: {exc}")
    raise RuntimeError("could not load HF weight index: " + "; ".join(errors))


def _sample(values: list[str], limit: int = 80) -> list[str]:
    return values[:limit]


def _layer_ids(names: list[str]) -> list[int]:
    ids: set[int] = set()
    for name in names:
        match = _LAYER_RE.search(name)
        if match:
            ids.add(int(match.group(1)))
    return sorted(ids)


def _module_prefix_before(name: str, marker: str) -> str:
    idx = name.find(marker)
    return name[:idx] if idx >= 0 else name


def _inspect_tensor_names(weight_names: list[str]) -> dict[str, Any]:
    router_names = sorted(
        name for name in weight_names
        if (
            ".gate." in name
            or ".router." in name
            or name.endswith(".gate.weight")
            or name.endswith(".router.weight")
        )
        and ".experts." not in name
    )
    expert_names = sorted(name for name in weight_names if ".experts." in name)
    moe_prefixes: set[str] = set()
    for name in router_names:
        if ".gate." in name:
            moe_prefixes.add(_module_prefix_before(name, ".gate."))
        elif ".router." in name:
            moe_prefixes.add(_module_prefix_before(name, ".router."))
    for name in expert_names:
        moe_prefixes.add(_module_prefix_before(name, ".experts."))

    layer_ids = _layer_ids(expert_names or router_names)
    return {
        "layer_count": len(layer_ids),
        "layer_ids": layer_ids,
        "moe_module_names": sorted(moe_prefixes),
        "router_gate_tensor_names": router_names,
        "expert_tensor_names": expert_names,
        "router_gate_tensor_name_sample": _sample(router_names),
        "expert_tensor_name_sample": _sample(expert_names),
    }


def _adapter_compatibility(config: Any, tensor_info: dict[str, Any]) -> dict[str, Any]:
    model_type = _get(config, "model_type", "")
    architectures = _get(config, "architectures", []) or []
    names = tensor_info.get("moe_module_names", [])
    has_language_model_prefix = any(".language_model." in name for name in names)
    if model_type == "qwen3_moe" and not has_language_model_prefix:
        return {
            "compatible_adapters": ["qwen3-moe"],
            "recommended_adapter": "qwen3-moe",
            "incompatible_adapters": [],
            "reason": "config model_type is qwen3_moe and tensors expose model.layers directly",
        }
    if (
        model_type in {"qwen3_5_moe", "qwen3_5_moe_text"}
        or any("Qwen3_5Moe" in arch for arch in architectures)
    ):
        recommended = "ornith-1.0-35b" if has_language_model_prefix else "qwen3.5-moe"
        return {
            "compatible_adapters": ["ornith-1.0-35b", "qwen3.5-moe"],
            "recommended_adapter": recommended,
            "incompatible_adapters": ["qwen3-moe"],
            "reason": (
                "Qwen3.5-MoE/Ornith uses the gated Qwen3.5 text stack"
                + (" under model.language_model" if has_language_model_prefix else "")
            ),
        }
    return {
        "compatible_adapters": [],
        "recommended_adapter": None,
        "incompatible_adapters": ["qwen3-moe", "qwen3.5-moe", "ornith-1.0-35b"],
        "reason": f"unrecognized MoE model_type={model_type!r}",
    }


def probe_hf_model(hf_model: str) -> dict[str, Any]:
    config = _load_config(hf_model)
    text_config = _text_config(config)
    weight_map, weight_index = _load_weight_map(hf_model)
    weight_names = sorted(weight_map)
    tensor_info = _inspect_tensor_names(weight_names)
    summary = {
        "model": hf_model,
        "probed_at_unix": time.time(),
        "config_class": type(config).__name__,
        "architectures": _get(config, "architectures", []),
        "model_type": _get(config, "model_type", None),
        "text_model_type": _get(text_config, "model_type", None),
        "num_hidden_layers": _get(text_config, "num_hidden_layers", None),
        "num_experts": _get(text_config, "num_experts", None),
        "num_experts_per_tok": _get(text_config, "num_experts_per_tok", None),
        "hidden_size": _get(text_config, "hidden_size", None),
        "intermediate_size": _get(text_config, "intermediate_size", None),
        "moe_intermediate_size": _get(text_config, "moe_intermediate_size", None),
        "weight_index": weight_index,
        "tensor_count": len(weight_names),
        **tensor_info,
    }
    summary["adapter_compatibility"] = _adapter_compatibility(text_config, tensor_info)
    return summary


def write_probe_outputs(summary: dict[str, Any], out: str | Path) -> None:
    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "probe.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    events = [
        {"event": "reap_probe_start", "model": summary["model"]},
        {"event": "reap_probe_config", **{k: summary.get(k) for k in (
            "config_class", "architectures", "model_type", "text_model_type",
            "num_hidden_layers", "num_experts", "num_experts_per_tok",
            "hidden_size", "intermediate_size", "moe_intermediate_size",
        )}},
        {"event": "reap_probe_tensors", "layer_count": summary.get("layer_count"),
         "router_gate_tensors": len(summary.get("router_gate_tensor_names", [])),
         "expert_tensors": len(summary.get("expert_tensor_names", []))},
        {"event": "reap_probe_adapter", **summary.get("adapter_compatibility", {})},
    ]
    with (out_path / "events.jsonl").open("w", encoding="utf-8") as f:
        for event in events:
            f.write(json.dumps(event) + "\n")

    compat = summary.get("adapter_compatibility", {})
    report = [
        "# REAP Probe Report",
        "",
        f"- Model: `{summary.get('model')}`",
        f"- Config class: `{summary.get('config_class')}`",
        f"- Architectures: `{summary.get('architectures')}`",
        f"- Model type: `{summary.get('model_type')}` / text `{summary.get('text_model_type')}`",
        f"- Layers: `{summary.get('num_hidden_layers')}` config, `{summary.get('layer_count')}` with MoE tensors",
        f"- Experts: `{summary.get('num_experts')}`",
        f"- Experts per token: `{summary.get('num_experts_per_tok')}`",
        f"- Hidden size: `{summary.get('hidden_size')}`",
        f"- Intermediate size: `{summary.get('intermediate_size')}`",
        f"- MoE intermediate size: `{summary.get('moe_intermediate_size')}`",
        f"- Compatible adapters: `{compat.get('compatible_adapters')}`",
        f"- Recommended adapter: `{compat.get('recommended_adapter')}`",
        f"- Incompatible adapters: `{compat.get('incompatible_adapters')}`",
        f"- Compatibility reason: {compat.get('reason')}",
        "",
        "## Router/Gate Tensor Sample",
        "",
        *[f"- `{name}`" for name in summary.get("router_gate_tensor_name_sample", [])[:40]],
        "",
        "## Expert Tensor Sample",
        "",
        *[f"- `{name}`" for name in summary.get("expert_tensor_name_sample", [])[:40]],
    ]
    (out_path / "probe_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
