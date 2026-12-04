"""Qwen4 MoE adapter (``qwen4_moe``, e.g. ``Qwen/Qwen4-35B-A3B``).

Plain Hugging Face transformers (``modeling_qwen4_moe`` / ``qwen4_exp``,
first released in 5.26) is the reference. Differences from Qwen3.5-MoE:

- **Hyper-connections.** The residual stream holds ``hc_count`` copies of the
  hidden state, so activations between layers are ``hc_count * hidden``
  wide. Each attention and MoE block reads a learned mix of the streams
  (``*_hyper_connection``) and writes back with learned per-stream weights.
  The final ``hyper_connection_mixer`` collapses the streams and replaces the
  usual final norm.
- **Per-layer n-gram embedding (PLE)** on the layers in ``ple_layer_ids``
  needs the raw token ids, which Stratum carries in the mask mapping under
  ``PLE_IDS_KEY`` so pipeline boundaries move them with the masks.
- **Qwen Sparse Attention (QSA).** On full-attention layers an indexer picks,
  per query, the top ``indexer_budget`` tokens from complete
  ``indexer_compress_ratio``-token blocks plus the query's own incomplete
  block. While a sequence is at most ``budget + ratio - 1`` tokens every block
  is selected, so QSA equals dense causal attention and the indexer has no
  effect on the loss or any gradient. Stratum runs the dense flash kernels in
  that range and refuses longer sequences instead of silently computing
  something else. A sparse kernel is future work.

The vision tower and MTP head are not loaded (``AutoModelForCausalLM`` builds
the text-only ``Qwen4MoeForCausalLM``).
"""

from __future__ import annotations

import types
from typing import Any, Optional

import torch
import torch.nn as nn

from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextAttention,
    Qwen4MoeTextDecoderLayer,
)

from stratum.attention_backend import AttentionBackend, select_attention_backend
from stratum.model.host_embedding import HostEmbedding, replace_with_host_embedding
from stratum.model.mlp_opt import apply_mlp_optimizations
from stratum.model.packed_attention import is_packed_mask
from stratum.model.packed_linear_attention import patch_gated_deltanet_for_packing
from stratum.model.qwen35 import (
    Qwen35FlashAttention,
    Qwen35ForCausalLMPostfix,
    Qwen35ForCausalLMPrefix,
    Qwen35ForCausalLMWrappedLayer,
)
from stratum.model.qwen35_moe import _language_model, _text_config, _unwrap_core
from stratum.model.registry import ModelArch, register
from stratum.moe import (
    patch_moe_block_for_packing,
    patch_moe_block_for_reap_observation,
    patch_moe_block_for_router_logits,
)
from stratum.output import vwrite

PLE_IDS_KEY = "_stratum_ple_input_ids"
_PATCHED_ATTR = "_stratum_qwen4_forward"


def qsa_dense_limit(config: Any) -> Optional[int]:
    """Longest sequence for which QSA selects every earlier token, or None
    when the config has no QSA indexer (plain causal attention)."""
    budget = getattr(config, "indexer_budget", None)
    ratio = getattr(config, "indexer_compress_ratio", None)
    if not budget or not ratio:
        return None
    return int(budget) + int(ratio) - 1


class Qwen4FlashAttention(Qwen4MoeTextAttention):
    """Qwen4 full-attention layer on the capability-dispatched flash path.

    The Q projection, sigmoid output gate, Q/K norms and partial RoPE match
    Qwen3.5, so the Qwen3.5 flash forward is reused unchanged. The QSA indexer
    is kept (its weights load and save) but not run: within
    :func:`qsa_dense_limit` it cannot change the result.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.window_size = None
        self.qsa_dense_limit = qsa_dense_limit(self.config)

    def _select_flash_backend(self, device: torch.device) -> AttentionBackend | None:
        return select_attention_backend(device)

    def _select_varlen_flash_backend(self, device: torch.device) -> AttentionBackend | None:
        return select_attention_backend(device, varlen=True)

    def _check_qsa_dense(self, hidden_states: torch.Tensor, attention_mask: Any) -> None:
        limit = self.qsa_dense_limit
        if limit is None:
            return
        if is_packed_mask(attention_mask):
            longest = int(attention_mask["max_seqlen"])
        else:
            longest = int(hidden_states.shape[-2])
        if longest > limit:
            raise NotImplementedError(
                f"Qwen4 layer {self.layer_idx}: a {longest}-token sequence exceeds the Qwen Sparse "
                f"Attention budget ({limit} tokens = indexer_budget {self.config.indexer_budget} + "
                f"compress_ratio {self.config.indexer_compress_ratio} - 1). Stratum runs QSA as dense "
                "attention, which is exact only up to that length; lower --max-seq-len (packing keeps "
                "longer rows of shorter samples)."
            )

    def forward(self, hidden_states, position_embeddings, attention_mask=None, **kwargs):
        self._check_qsa_dense(hidden_states, attention_mask)
        kwargs.pop("cache", None)
        return Qwen35FlashAttention.forward(
            self, hidden_states, position_embeddings, attention_mask=attention_mask, **kwargs
        )


def _ple_forward(ple: nn.Module, hidden_states: torch.Tensor, input_ids: torch.Tensor,
                 conv_mask: Optional[torch.Tensor], cu_seqlens: Optional[torch.Tensor]) -> torch.Tensor:
    """Run HF's PLE layer, one sequence at a time when packed.

    HF's n-gram hashing honours packed boundaries through ``seq_idx``, but its
    dilated causal convolution does not (causal_conv1d has no dilation, and
    the torch fallback ignores ``seq_idx``), so packed rows are split.
    """
    if input_ids is None:
        raise RuntimeError("Qwen4 PLE layer needs input ids; the prefix did not provide them")
    if cu_seqlens is None:
        return ple(hidden_states, input_ids, None, conv_mask=conv_mask)
    bounds = [int(x) for x in cu_seqlens.tolist()]
    ids = input_ids.reshape(-1)
    pieces = [
        ple(hidden_states[s:e].unsqueeze(0), ids[s:e].unsqueeze(0), None).squeeze(0)
        for s, e in zip(bounds[:-1], bounds[1:]) if e > s
    ]
    return torch.cat(pieces, dim=0)


def _inject(hyper_input: torch.Tensor, block_out: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return hyper_input + (block_out.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


def _qwen4_decoder_forward(self: nn.Module, hidden_states: torch.Tensor, attention_mask: Any = None,
                           position_embeddings: Any = None, **kwargs: Any) -> torch.Tensor:
    """HF ``Qwen4MoeTextDecoderLayer.forward`` with packed-batch support.

    ``attention_mask`` is the whole Stratum mask mapping: packed
    ``{"cu_seqlens", "max_seqlen", ...}`` or per-type masks, plus PLE ids.
    """
    masks = attention_mask if isinstance(attention_mask, dict) else {}
    packed = is_packed_mask(masks)
    if packed:
        conv_mask = attn_mask = masks
    else:
        conv_mask = masks.get("linear_attention")
        attn_mask = masks.get("indexed_attention", masks.get("full_attention"))

    if self.ple is not None:
        hidden_states = hidden_states + _ple_forward(
            self.ple, hidden_states, masks.get(PLE_IDS_KEY),
            None if packed else conv_mask, masks["cu_seqlens"] if packed else None,
        )

    mixed, hyper_input, weights = self.attn_hyper_connection(hidden_states)
    if hasattr(self, "linear_attn"):
        out = self.linear_attn(mixed, attention_mask=conv_mask)
    else:
        out, _ = self.self_attn(mixed, position_embeddings, attention_mask=attn_mask)
    hidden_states = _inject(hyper_input, out, weights)

    mixed, hyper_input, weights = self.mlp_hyper_connection(hidden_states)
    out = self.mlp(mixed)
    if isinstance(out, tuple):
        out = out[0]
    return _inject(hyper_input, out, weights)


def patch_qwen4_decoder_layers(model: nn.Module) -> int:
    patched = 0
    for module in model.modules():
        if not isinstance(module, Qwen4MoeTextDecoderLayer) or hasattr(module, _PATCHED_ATTR):
            continue
        setattr(module, _PATCHED_ATTR, module.forward)
        module.forward = types.MethodType(_qwen4_decoder_forward, module)
        patched += 1
    return patched


def _patch_qwen4_attention(text_model: nn.Module) -> int:
    patched = 0
    for idx, layer in enumerate(text_model.layers):
        old = getattr(layer, "self_attn", None)
        if not isinstance(old, Qwen4MoeTextAttention) or isinstance(old, Qwen4FlashAttention):
            continue
        new = Qwen4FlashAttention(old.config, layer_idx=idx)
        for name, child in old.named_children():
            setattr(new, name, child)
        new.training = old.training
        layer.self_attn = new
        patched += 1
    vwrite(f"Patched {patched} Qwen4 attention layers with capability-dispatched flash attention")
    return patched


def _host_ngram_embeddings(text_model: nn.Module, name_or_path: Optional[str]) -> int:
    """Move every PLE n-gram table to host memory (see stratum.model.host_embedding)."""
    replaced = 0
    for layer in text_model.layers:
        ple = getattr(layer, "ple", None)
        if ple is None:
            continue
        ngram = ple.ple_embedding
        if isinstance(ngram.ngram_embedding, HostEmbedding):
            continue
        old = ngram.ngram_embedding
        dtype = old.weight.dtype if old.weight.dtype in (torch.float16, torch.bfloat16) else torch.float16
        ngram.ngram_embedding = replace_with_host_embedding(
            old, layer_idx=ple.layer_idx, name_or_path=name_or_path, dtype=dtype,
        )
        replaced += 1
    return replaced


class _Qwen4CoreProxy:
    """The text stack in the shape the Qwen3.5 prefix/postfix expect, with
    the hyper-connection mixer standing in for the final norm."""

    def __init__(self, core: nn.Module):
        text_model = _language_model(core)
        self.model = types.SimpleNamespace(
            embed_tokens=text_model.embed_tokens,
            rotary_emb=text_model.rotary_emb,
            norm=text_model.hyper_connection_mixer,
            config=_text_config(core),
            has_sliding_layers=False,
        )
        self.config = _text_config(core)
        self.lm_head = core.lm_head
        self.name_or_path = getattr(core, "name_or_path", None)


class Qwen4MoeForCausalLMPrefix(Qwen35ForCausalLMPrefix):
    """Embedding, RoPE, PLE ids, and expansion to ``hc_count`` streams."""

    def __init__(self, model, **kwargs):
        super().__init__(_Qwen4CoreProxy(_unwrap_core(model)), **kwargs)
        self.hc_count = int(self.config.hc_count)
        self.needs_ple_ids = bool(getattr(self.config, "ple_layer_ids", None))
        eos = self.config.eos_token_id
        self.eos_token_id = eos[0] if isinstance(eos, (list, tuple)) else eos

    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                past_key_values=None, labels=None, **kwargs):
        if kwargs.get("inputs_embeds") is not None and self.needs_ple_ids:
            raise ValueError("Qwen4 PLE needs input_ids; inputs_embeds is not supported")
        padding_mask = attention_mask if torch.is_tensor(attention_mask) else None
        out = super().forward(input_ids=input_ids, attention_mask=attention_mask,
                              position_ids=position_ids, past_key_values=past_key_values,
                              labels=labels, **kwargs)
        hidden, mapping, *rest = out
        hidden = hidden.repeat(*([1] * (hidden.dim() - 1)), self.hc_count)
        if isinstance(mapping, dict):
            mapping = dict(mapping)
            if not is_packed_mask(mapping):
                # HF passes no recurrent mask when nothing is padded.
                if padding_mask is None or bool((padding_mask == 1).all()):
                    mapping["linear_attention"] = None
            if self.needs_ple_ids and PLE_IDS_KEY not in mapping:
                ple_ids = input_ids
                if padding_mask is not None and mapping.get("linear_attention") is not None:
                    ple_ids = torch.where(padding_mask.bool(), input_ids, self.eos_token_id)
                mapping[PLE_IDS_KEY] = ple_ids
        return (hidden, mapping, *rest)


class Qwen4MoeForCausalLMWrappedLayer(Qwen35ForCausalLMWrappedLayer):
    """Hands the whole mask mapping to the patched decoder layer, which
    picks the recurrent mask, attention mask and PLE ids it needs."""

    def forward(self, input_data):
        hidden, causal_mask, pos_ids, pos_embeds, kwargs, labels, lk = input_data
        attention_type = "linear_attention" if hasattr(self.layer, "linear_attn") else "full_attention"
        wrapped = {attention_type: causal_mask} if not is_packed_mask(causal_mask) else causal_mask
        out = super().forward((hidden, wrapped, pos_ids, pos_embeds, kwargs, labels, lk))
        return (out[0], causal_mask, *out[2:])


class Qwen4MoeForCausalLMPostfix(Qwen35ForCausalLMPostfix):
    """Hyper-connection mixer + lm_head. The mixer is registered under its HF
    name so checkpoint keys resolve (``model.hyper_connection_mixer.*``) and is
    exposed as ``norm`` for the shared Qwen3.5 loss code."""

    def __init__(self, model, **kwargs):
        super().__init__(_Qwen4CoreProxy(_unwrap_core(model)), **kwargs)
        self.hyper_connection_mixer = self._modules.pop("norm")

    @property
    def norm(self) -> nn.Module:
        return self.hyper_connection_mixer


@register("qwen4-moe")
class Qwen4MoeArch(ModelArch):
    def get_config(self, model):
        return _text_config(model)

    def get_num_layers(self, config):
        return config.num_hidden_layers

    def get_layers(self, model):
        return list(_language_model(model).layers)

    def build_prefix(self, model, **kwargs):
        return Qwen4MoeForCausalLMPrefix(
            model,
            dense_attention_masks=False,
            memory_telemetry=kwargs.get("memory_telemetry", False),
            output_router_logits=kwargs.get("output_router_logits", False),
            output_reap_observations=kwargs.get("output_reap_observations", False),
        )

    def build_wrapped_layer(self, layer, idx, **kwargs):
        return Qwen4MoeForCausalLMWrappedLayer(
            layer,
            idx=idx,
            checkpoint_decoder_layer=kwargs.get("checkpoint_decoder_layer", False),
            use_flash_attention=True,
            memory_telemetry=kwargs.get("memory_telemetry", False),
            debug_finite=kwargs.get("debug_finite", False),
        )

    def build_postfix(self, model, **kwargs):
        return Qwen4MoeForCausalLMPostfix(
            model,
            loss_token_chunk_size=kwargs.get("loss_token_chunk_size", 4096),
            postfix_loss_token_chunk_size=kwargs.get("postfix_loss_token_chunk_size", 0),
            memory_telemetry=kwargs.get("memory_telemetry", False),
            debug_finite=kwargs.get("debug_finite", False),
            torch_compile_loss=kwargs.get("torch_compile_loss", False),
            router_aux_loss_coef=kwargs.get("router_aux_loss_coef", 0.0),
        )

    def build(self, hf_model, tensor_split=None, device_ids=None, **kwargs):
        if kwargs.get("dense_attention_masks", False):
            raise ValueError("Qwen4 runs QSA through flash kernels; --dense-attention-masks is not supported")
        if kwargs.get("flash_window_left", -1) >= 0:
            raise ValueError("Qwen4 has no sliding-window layers; --flash-window-left is not supported")
        core = _unwrap_core(hf_model)
        text_model = _language_model(core)
        n_host = _host_ngram_embeddings(
            text_model, kwargs.get("hf_model_name_or_path") or getattr(core, "name_or_path", None)
        )
        if n_host:
            vwrite(f"Qwen4 n-gram embeddings served from host memory: {n_host} layers")
        _patch_qwen4_attention(text_model)
        n_layers = patch_qwen4_decoder_layers(text_model)
        vwrite(f"Qwen4 decoder forward (hyper-connections, PLE, packing): {n_layers} layers")
        apply_mlp_optimizations(
            text_model,
            checkpoint_mlp=kwargs.get("checkpoint_mlp", False),
            memory_flat_frozen_mlp=kwargs.get("memory_flat_frozen_mlp", False),
            mlp_token_chunk_size=kwargs.get("mlp_token_chunk_size", 0),
        )
        n_linear = patch_gated_deltanet_for_packing(text_model)
        if n_linear:
            vwrite(f"Gated DeltaNet packing forward: {n_linear} layers")
        n_moe = patch_moe_block_for_packing(text_model)
        if n_moe:
            vwrite(f"Qwen4 MoE packing wrapper: {n_moe} sparse MoE blocks")
        if kwargs.get("output_router_logits", False):
            n = patch_moe_block_for_router_logits(text_model)
            vwrite(f"MoE router logit capture: patched {n} Qwen4 MoE blocks")
        if kwargs.get("output_reap_observations", False):
            n = patch_moe_block_for_reap_observation(
                text_model,
                topk_capture=kwargs.get("reap_router_topk_capture"),
                renormalize_router_weights=kwargs.get("reap_renormalize_router_weights", False),
                token_chunk_size=kwargs.get("reap_token_chunk_size", 0),
                norm_clip_multiplier=kwargs.get("reap_norm_clip_multiplier", 0.0),
            )
            vwrite(f"MoE REAP observation: patched {n} Qwen4 MoE blocks")
        return super().build(hf_model, tensor_split, device_ids, **kwargs)
