"""Packed LFM2.5 ShortConv must equal running each sample separately."""

import unittest

import torch


def _available() -> bool:
    try:
        from transformers.models.lfm2_moe.configuration_lfm2_moe import Lfm2MoeConfig  # noqa: F401
        from transformers.models.lfm2_moe.modeling_lfm2_moe import Lfm2MoeShortConv  # noqa: F401
        import causal_conv1d  # noqa: F401
    except Exception:
        return False
    return torch.cuda.is_available()


@unittest.skipUnless(_available(), "CUDA, causal_conv1d and transformers lfm2_moe required")
class PackedShortConvTest(unittest.TestCase):
    def test_packed_matches_per_sample(self):
        from transformers.models.lfm2_moe.configuration_lfm2_moe import Lfm2MoeConfig
        from transformers.models.lfm2_moe.modeling_lfm2_moe import Lfm2MoeShortConv
        from stratum.model.lfm25 import Lfm25ShortConvPacked
        from stratum.packing import compute_seq_idx

        cfg = Lfm2MoeConfig(hidden_size=64, num_hidden_layers=2, layer_types=["conv", "full_attention"],
                            vocab_size=64, num_attention_heads=4, num_key_value_heads=2,
                            intermediate_size=64, moe_intermediate_size=32, num_experts=4,
                            num_experts_per_tok=2, num_dense_layers=2)
        torch.manual_seed(0)
        conv = Lfm2MoeShortConv(cfg, layer_idx=0).cuda().half()
        wrapper = Lfm25ShortConvPacked(conv)
        bounds = [0, 5, 16, 32]
        cu = torch.tensor(bounds, dtype=torch.int32, device="cuda")
        x = torch.randn(32, 64, device="cuda", dtype=torch.half)
        with torch.no_grad():
            packed = wrapper(x, seq_idx=compute_seq_idx(cu))   # 1-D, as packing produces
            ref = torch.cat([conv(x[s:e].unsqueeze(0)).squeeze(0) for s, e in zip(bounds[:-1], bounds[1:])])
            leaky = wrapper(x)                                  # no boundaries
        torch.testing.assert_close(packed, ref, atol=1e-3, rtol=1e-3)
        self.assertFalse(torch.allclose(leaky, ref, atol=1e-3))


if __name__ == "__main__":
    unittest.main()
