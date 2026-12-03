"""Qwen3.5-MoE / Ornith model architecture adapter for Stratum.

Ornith-1.0-35B exposes a multimodal wrapper with the trainable text stack at
``model.language_model``.  This adapter points Stratum at that text stack,
reuses the Qwen3.5 gated/full-attention pipeline, and enables MoE router-logit
capture for auxiliary load-balancing loss.
"""

from __future__ import annotations

from typing import Any, Optional

import torch.nn as nn

from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeAttention

from stratum.model.packed_linear_attention import patch_gated_deltanet_for_packing
from stratum.model.registry import ModelArch, register
from stratum.model.mlp_opt import apply_mlp_optimizations
from stratum.output import vwrite
from stratum.model.qwen35 import (
    Qwen35FlashAttention,
    Qwen35ForCausalLMPrefix,
    Qwen35ForCausalLMWrappedLayer,
    Qwen35ForCausalLMPostfix,
)
from stratum.moe import (
    patch_moe_block_for_packing,
    patch_moe_block_for_reap_observation,
    patch_moe_block_for_router_logits,
)


def _unwrap_core(model: nn.Module) -> nn.Module:
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def _language_model(model: nn.Module) -> nn.Module:
    core = _unwrap_core(model)
    body = getattr(getattr(core, "model", None), "language_model", None)
    if body is not None:
        return body
    return core.model


def _text_config(model: nn.Module) -> Any:
    core = _unwrap_core(model)
    config = getattr(core, "config", None)
    text_config = getattr(config, "text_config", None)
    if text_config is not None:
        return text_config
    body_config = getattr(_language_model(core), "config", None)
    return body_config if body_config is not None else config


class _TextCoreProxy:
    """Expose a language_model body through the shape Qwen3.5 wrappers expect."""

    def __init__(self, core: nn.Module):
        self.model = _language_model(core)
        self.config = _text_config(core)
        self.lm_head = core.lm_head
        self.name_or_path = getattr(core, "name_or_path", None)


class Qwen35MoeFlashAttention(Qwen3_5MoeAttention):
    """Qwen3.5-MoE attention with the same gated flash path as Qwen3.5."""

    def __init__(self, *args, window_size: Optional[tuple[int, int]] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.window_size = window_size

    _select_flash_backend = Qwen35FlashAttention._select_flash_backend
    _select_varlen_flash_backend = Qwen35FlashAttention._select_varlen_flash_backend
    forward = Qwen35FlashAttention.forward


class Qwen35MoeForCausalLMPrefix(Qwen35ForCausalLMPrefix):
    def __init__(self, model, **kwargs):
        super().__init__(_TextCoreProxy(_unwrap_core(model)), **kwargs)


class Qwen35MoeForCausalLMWrappedLayer(Qwen35ForCausalLMWrappedLayer):
    pass


class Qwen35MoeForCausalLMPostfix(Qwen35ForCausalLMPostfix):
    def __init__(self, model, **kwargs):
        super().__init__(_TextCoreProxy(_unwrap_core(model)), **kwargs)


@register("ornith-1.0-35b")
@register("qwen3.5-moe")
class Qwen35MoeArch(ModelArch):
    def get_config(self, model):
        return _text_config(model)

    def get_num_layers(self, config):
        return config.num_hidden_layers

    def get_layers(self, model):
        return list(_language_model(model).layers)

    def build_prefix(self, model, **kwargs):
        return Qwen35MoeForCausalLMPrefix(
            model,
            dense_attention_masks=kwargs.get("dense_attention_masks", False),
            memory_telemetry=kwargs.get("memory_telemetry", False),
            output_router_logits=kwargs.get("output_router_logits", False),
            output_reap_observations=kwargs.get("output_reap_observations", False),
        )

    def build_wrapped_layer(self, layer, idx, **kwargs):
        return Qwen35MoeForCausalLMWrappedLayer(
            layer,
            idx=idx,
            checkpoint_decoder_layer=kwargs.get("checkpoint_decoder_layer", False),
            use_flash_attention=True,
            memory_telemetry=kwargs.get("memory_telemetry", False),
            debug_finite=kwargs.get("debug_finite", False),
        )

    def build_postfix(self, model, **kwargs):
        return Qwen35MoeForCausalLMPostfix(
            model,
            loss_token_chunk_size=kwargs.get("loss_token_chunk_size", 4096),
            postfix_loss_token_chunk_size=kwargs.get("postfix_loss_token_chunk_size", 0),
            memory_telemetry=kwargs.get("memory_telemetry", False),
            debug_finite=kwargs.get("debug_finite", False),
            torch_compile_loss=kwargs.get("torch_compile_loss", False),
            router_aux_loss_coef=kwargs.get("router_aux_loss_coef", 0.0),
        )

    def build(self, hf_model, tensor_split=None, device_ids=None, **kwargs):
        core = _unwrap_core(hf_model)
        text_model = _language_model(core)

        from stratum.telemetry import parse_int_set
        flash_layers_str = kwargs.get("flash_layers", "") or kwargs.get("volta_layers", "")
        if flash_layers_str.strip().lower() in {"none", "off", "false"}:
            raise ValueError("--flash-layers cannot disable flash attention")
        flash_layer_indices = parse_int_set(flash_layers_str) if flash_layers_str else None
        fwl = kwargs.get("flash_window_left", -1)
        fwr = kwargs.get("flash_window_right", 0)
        window_size = (fwl, fwr) if fwl >= 0 else None

        _patch_qwen35moe_attention(
            text_model,
            layer_indices=flash_layer_indices,
            window_size=window_size,
        )
        apply_mlp_optimizations(
            text_model,
            checkpoint_mlp=kwargs.get("checkpoint_mlp", False),
            memory_flat_frozen_mlp=kwargs.get("memory_flat_frozen_mlp", False),
            mlp_token_chunk_size=kwargs.get("mlp_token_chunk_size", 0),
        )

        n_linear = patch_gated_deltanet_for_packing(text_model)
        if n_linear > 0:
            vwrite(f"Gated DeltaNet packing forward: {n_linear} layers")
        n_packing = patch_moe_block_for_packing(text_model)
        if n_packing > 0:
            vwrite(f"Qwen3.5-MoE packing wrapper: {n_packing} sparse MoE blocks wrapped")

        if kwargs.get("output_router_logits", False):
            n_patched = patch_moe_block_for_router_logits(text_model)
            if n_patched > 0:
                vwrite(f"MoE router logit capture: patched {n_patched} Qwen3.5-MoE blocks")
            else:
                vwrite("MoE router logit capture: no Qwen3.5-MoE blocks found to patch")
        if kwargs.get("output_reap_observations", False):
            n_patched = patch_moe_block_for_reap_observation(
                text_model,
                topk_capture=kwargs.get("reap_router_topk_capture"),
                renormalize_router_weights=kwargs.get("reap_renormalize_router_weights", False),
                token_chunk_size=kwargs.get("reap_token_chunk_size", 0),
                norm_clip_multiplier=kwargs.get("reap_norm_clip_multiplier", 0.0),
            )
            if n_patched > 0:
                vwrite(f"MoE REAP observation: patched {n_patched} Qwen3.5-MoE blocks")
            else:
                vwrite("MoE REAP observation: no Qwen3.5-MoE blocks found to patch")

        return super().build(hf_model, tensor_split, device_ids, **kwargs)


def _patch_qwen35moe_attention(
    model,
    layer_indices: Optional[set[int]] = None,
    window_size: Optional[tuple[int, int]] = None,
):
    """Replace Qwen3_5MoeAttention with capability-dispatched flash attention."""
    patched = 0
    for idx, layer in enumerate(model.layers):
        if layer_indices is not None and idx not in layer_indices:
            continue
        if not hasattr(layer, "self_attn"):
            continue
        old_attn = layer.self_attn
        if not isinstance(old_attn, Qwen3_5MoeAttention):
            continue
        if isinstance(old_attn, Qwen35MoeFlashAttention):
            if layer_indices is None or idx in layer_indices:
                patched += 1
            continue

        new_attn = Qwen35MoeFlashAttention(
            old_attn.config, layer_idx=idx, window_size=window_size,
        )
        for attr in ["q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"]:
            if hasattr(old_attn, attr):
                setattr(new_attn, attr, getattr(old_attn, attr))
        new_attn.training = old_attn.training
        layer.self_attn = new_attn
        patched += 1

    vwrite(f"Patched {patched} Qwen3.5-MoE attention layers with capability-dispatched flash attention")
