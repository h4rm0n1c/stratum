"""Packed (varlen) attention parity for dense adapters: packed == per-sequence."""

import unittest

import torch


def _has_real_transformers() -> bool:
    try:
        from transformers import LlamaConfig, Qwen3Config, Qwen3MoeConfig  # noqa: F401
        from transformers.models.qwen3 import modeling_qwen3  # noqa: F401
    except Exception:
        return False
    return True


HAS_TRANSFORMERS = _has_real_transformers()
LENS = [3, 5, 1]


def _small(cfg_cls, **extra):
    cfg = cfg_cls(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=64, **extra,
    )
    cfg._attn_implementation = "eager"
    return cfg


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers required")
class PackedAttentionParityTest(unittest.TestCase):
    def _check(self, attn_cls, rope_cls, cfg):
        torch.manual_seed(0)
        attn = attn_cls(cfg, layer_idx=0).eval()
        rope = rope_cls(cfg)
        total = sum(LENS)
        x = torch.randn(total, cfg.hidden_size)
        cu = torch.tensor([0] + list(torch.tensor(LENS).cumsum(0)), dtype=torch.int32)
        pos = torch.cat([torch.arange(n) for n in LENS]).unsqueeze(0)
        packed, _ = attn(
            x, rope(x, pos), attention_mask={"cu_seqlens": cu, "max_seqlen": max(LENS)},
        )
        self.assertEqual(packed.shape, (total, cfg.hidden_size))
        start = 0
        for n in LENS:
            xs = x[start:start + n].unsqueeze(0)
            p = torch.arange(n).unsqueeze(0)
            mask = torch.full((n, n), float("-inf")).triu(1)[None, None]
            ref, _ = attn(xs, rope(xs, p), attention_mask=mask)
            torch.testing.assert_close(packed[start:start + n], ref[0], atol=1e-5, rtol=1e-5)
            start += n

    def test_qwen3(self):
        from transformers import Qwen3Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
        from stratum.model.qwen3 import Qwen3FlashAttention
        self._check(Qwen3FlashAttention, Qwen3RotaryEmbedding, _small(Qwen3Config))

    def test_llama(self):
        from transformers import LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
        from stratum.model.llama import LlamaFlashAttention
        self._check(LlamaFlashAttention, LlamaRotaryEmbedding, _small(LlamaConfig))

    def test_qwen3_moe(self):
        from transformers import Qwen3MoeConfig
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeRotaryEmbedding
        from stratum.model.qwen3_moe import Qwen3MoeFlashAttention
        cfg = _small(Qwen3MoeConfig, num_experts=2, num_experts_per_tok=1, moe_intermediate_size=16)
        self._check(Qwen3MoeFlashAttention, Qwen3MoeRotaryEmbedding, cfg)


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers required")
class PackedPrefixTest(unittest.TestCase):
    def test_qwen3_prefix_keeps_packed_layout(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from stratum.model.qwen3 import Qwen3ForCausalLMPrefix

        model = Qwen3ForCausalLM(_small(Qwen3Config))
        prefix = Qwen3ForCausalLMPrefix(model)
        ids = torch.randint(0, 64, (9,))
        cu = torch.tensor([0, 3, 8, 9], dtype=torch.int32)
        pos = torch.tensor([0, 1, 2, 0, 1, 2, 3, 4, 0])
        hidden, mask, pos_out, (cos, sin), *_ = prefix(
            input_ids=ids, attention_mask={"cu_seqlens": cu, "max_seqlen": 5},
            position_ids=pos, labels=ids,
        )
        self.assertEqual(hidden.shape, (9, 32))
        self.assertIs(mask["cu_seqlens"], cu)
        self.assertEqual(pos_out.shape, (1, 9))
        self.assertEqual(cos.shape[-2], 9)

    def test_packed_without_position_ids_fails(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from stratum.model.qwen3 import Qwen3ForCausalLMPrefix

        prefix = Qwen3ForCausalLMPrefix(Qwen3ForCausalLM(_small(Qwen3Config)))
        with self.assertRaisesRegex(ValueError, "position_ids"):
            prefix(input_ids=torch.zeros(4, dtype=torch.long),
                   attention_mask={"cu_seqlens": torch.tensor([0, 4]), "max_seqlen": 4})


if __name__ == "__main__":
    unittest.main()
