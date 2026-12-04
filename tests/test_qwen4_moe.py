"""Qwen4 MoE adapter parity with plain Hugging Face transformers (tiny random model)."""

import copy
import unittest

import torch


def _has_qwen4() -> bool:
    try:
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig  # noqa: F401
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextAttention  # noqa: F401
    except Exception:
        return False
    return True


HAS_QWEN4 = _has_qwen4()
BUDGET, RATIO = 32, 4
LIMIT = BUDGET + RATIO - 1
VOCAB = 512
EOS = 1


def tiny_config(**over):
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig

    text = dict(
        vocab_size=VOCAB, hidden_size=64, num_hidden_layers=8, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, intermediate_size=64, moe_intermediate_size=32,
        shared_expert_intermediate_size=32, num_experts=8, num_experts_per_tok=2,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
        linear_value_head_dim=16, linear_conv_kernel_dim=4, full_attention_interval=4,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2,
        hc_count=4, hc_lowrank=16, ple_layer_ids=[2], ple_embed_dim=64, ple_conv_kernel_size=4,
        ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=1000,
        make_ngram_vocab_size_divisible_by=16, split_ngram_parts=2,
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=BUDGET,
        indexer_compress_ratio=RATIO,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [1, 1, 2], "mrope_interleaved": True},
        partial_rotary_factor=0.25, max_position_embeddings=4096, eos_token_id=EOS, bos_token_id=EOS,
        output_gate_type="sigmoid", rms_norm_eps=1e-6,
    )
    text.update(over)
    return Qwen4MoeConfig(text_config=text, vision_config={
        "depth": 1, "hidden_size": 32, "intermediate_size": 32, "num_heads": 2, "out_hidden_size": 64})


def tiny_model(seed=0, **over):
    from transformers import AutoModelForCausalLM

    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(tiny_config(**over), dtype=torch.float32)
    model.config.use_cache = False
    model.config._attn_implementation = "sdpa"
    with torch.no_grad():
        for name, param in model.named_parameters():
            # HF zero-initialises the PLE conv and RMSNorm offsets; random
            # values make boundary or norm mistakes visible.
            if param.dim() <= 1 or "conv1d" in name:
                param.add_(torch.randn_like(param) * 0.1)
    return model.eval()


def stratum_loss(model, input_ids, labels, attention_mask=None, position_ids=None):
    from stratum.model.qwen4_moe import (
        Qwen4MoeArch, _patch_qwen4_attention, patch_qwen4_decoder_layers,
    )
    from stratum.model.packed_linear_attention import patch_gated_deltanet_for_packing
    from stratum.model.qwen35_moe import _language_model
    from stratum.moe import patch_moe_block_for_packing

    model = copy.deepcopy(model)
    text = _language_model(model)
    _patch_qwen4_attention(text)
    patch_qwen4_decoder_layers(text)
    patch_gated_deltanet_for_packing(text)
    patch_moe_block_for_packing(text)
    arch = Qwen4MoeArch()
    prefix = arch.build_prefix(model)
    layers = [arch.build_wrapped_layer(layer, idx) for idx, layer in enumerate(text.layers)]
    postfix = arch.build_postfix(model)
    data = prefix(input_ids=input_ids, attention_mask=attention_mask,
                  position_ids=position_ids, labels=labels)
    for layer in layers:
        data = layer(data)
    return postfix(data).loss


def packed_batch(seqs):
    ids = torch.cat(seqs)
    labels = ids.clone()
    starts = torch.tensor([0] + [len(s) for s in seqs]).cumsum(0)
    labels[starts[1:-1]] = -100          # no prediction across a boundary
    pos = torch.cat([torch.arange(len(s)) for s in seqs])
    cu = starts.to(torch.int32)
    return ids, labels, {"cu_seqlens": cu, "max_seqlen": max(len(s) for s in seqs)}, pos


@unittest.skipUnless(HAS_QWEN4, "transformers with qwen4_moe required")
class Qwen4ParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_model()
        g = torch.Generator().manual_seed(1)
        cls.rows = [torch.randint(2, VOCAB, (n,), generator=g) for n in (LIMIT, 17, 9)]
        cls.rows[1][5] = EOS             # EOS resets the n-gram context inside a row

    def hf_loss(self, ids):
        with torch.no_grad():
            return self.model(input_ids=ids[None], labels=ids[None]).loss

    def test_unpacked_matches_hf_at_qsa_limit(self):
        ids = self.rows[0]
        with torch.no_grad():
            ours = stratum_loss(self.model, ids[None], ids[None])
        torch.testing.assert_close(ours, self.hf_loss(ids), atol=1e-5, rtol=1e-5)

    def test_batched_unpacked_matches_hf(self):
        ids = torch.stack([self.rows[1], self.rows[0][:17]])
        with torch.no_grad():
            ref = self.model(input_ids=ids, labels=ids).loss
            ours = stratum_loss(self.model, ids, ids)
        torch.testing.assert_close(ours, ref, atol=1e-5, rtol=1e-5)

    def test_packed_matches_hf_per_sequence(self):
        ids, labels, mask, pos = packed_batch(self.rows)
        total = sum(len(r) - 1 for r in self.rows)
        ref = sum(self.hf_loss(r) * (len(r) - 1) for r in self.rows) / total
        with torch.no_grad():
            ours = stratum_loss(self.model, ids, labels, attention_mask=mask, position_ids=pos)
        torch.testing.assert_close(ours, ref, atol=1e-5, rtol=1e-5)

    def test_packed_gradients_match_hf(self):
        ids, labels, mask, pos = packed_batch(self.rows[1:])
        hf = copy.deepcopy(self.model)
        total = sum(len(r) - 1 for r in self.rows[1:])
        sum(hf(input_ids=r[None], labels=r[None]).loss * (len(r) - 1) for r in self.rows[1:]).div(total).backward()
        ours_model = copy.deepcopy(self.model)
        stratum_loss(ours_model, ids, labels, attention_mask=mask, position_ids=pos)  # warm copy check
        # stratum_loss deep-copies; rebuild here to keep the graph on ours_model.
        from stratum.model.qwen35_moe import _language_model
        from stratum.model.qwen4_moe import Qwen4MoeArch, _patch_qwen4_attention, patch_qwen4_decoder_layers
        from stratum.model.packed_linear_attention import patch_gated_deltanet_for_packing
        from stratum.moe import patch_moe_block_for_packing
        text = _language_model(ours_model)
        _patch_qwen4_attention(text)
        patch_qwen4_decoder_layers(text)
        patch_gated_deltanet_for_packing(text)
        patch_moe_block_for_packing(text)
        arch = Qwen4MoeArch()
        data = arch.build_prefix(ours_model)(input_ids=ids, attention_mask=mask, position_ids=pos, labels=labels)
        for idx, layer in enumerate(text.layers):
            data = arch.build_wrapped_layer(layer, idx)(data)
        arch.build_postfix(ours_model)(data).loss.backward()
        ref = dict(hf.named_parameters())
        checked = 0
        for name, param in ours_model.named_parameters():
            if param.grad is None or "indexer" in name:
                continue
            torch.testing.assert_close(param.grad, ref[name].grad, atol=2e-5, rtol=1e-4, msg=name)
            checked += 1
        self.assertGreater(checked, 50)

    def test_longer_than_qsa_limit_is_refused(self):
        ids = torch.randint(2, VOCAB, (1, LIMIT + 1))
        with torch.no_grad(), self.assertRaisesRegex(NotImplementedError, "Sparse Attention budget"):
            stratum_loss(self.model, ids, ids)

    def test_qsa_limit_is_tight(self):
        # One token past the limit HF really drops tokens, so the refusal is
        # not overly cautious, and at the limit dense attention is exact.
        wide = tiny_model(indexer_budget=1024)
        ids = torch.randint(2, VOCAB, (1, LIMIT + 1 + 8))
        with torch.no_grad():
            sparse = self.model(input_ids=ids).logits
            dense = wide(input_ids=ids).logits
        torch.testing.assert_close(sparse[:, :LIMIT], dense[:, :LIMIT], atol=1e-5, rtol=1e-5)
        self.assertFalse(torch.allclose(sparse[:, LIMIT:], dense[:, LIMIT:], atol=1e-4))


if __name__ == "__main__":
    unittest.main()
