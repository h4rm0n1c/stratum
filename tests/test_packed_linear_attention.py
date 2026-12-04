"""Packed Qwen3.5 Gated DeltaNet must equal running each sequence separately."""

import unittest

import torch


def _has_qwen3_5() -> bool:
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet  # noqa: F401
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig  # noqa: F401
    except Exception:
        return False
    return True


HAS_QWEN3_5 = _has_qwen3_5()
LENS = [5, 11, 3]


def _deltanet(device, dtype):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    cfg = Qwen3_5TextConfig(
        hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, intermediate_size=64, vocab_size=64,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "full_attention"],
    )
    torch.manual_seed(0)
    return Qwen3_5GatedDeltaNet(cfg, layer_idx=0).to(device=device, dtype=dtype).eval()


def _cu(device):
    return torch.tensor([0] + list(torch.tensor(LENS).cumsum(0)), dtype=torch.int32, device=device)


@unittest.skipUnless(HAS_QWEN3_5, "transformers with qwen3_5 required")
class PackedDeltaNetTest(unittest.TestCase):
    def _check(self, device, dtype, atol, force_fallback=False):
        from stratum.model.packed_linear_attention import patch_gated_deltanet_for_packing

        module = _deltanet(device, dtype)
        if force_fallback:
            # Plain-PyTorch kernels ignore sequence boundaries (as on GPUs
            # without fla/causal_conv1d support), so packing must split.
            from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
            from stratum.model.packed_linear_attention import _AWARE_ATTR
            if hasattr(module, "causal_conv1d_fn"):  # transformers that store kernels on the module
                module.causal_conv1d_fn = None
                module.chunk_gated_delta_rule = hf.torch_chunk_gated_delta_rule
            setattr(module, _AWARE_ATTR, False)
        x = torch.randn(sum(LENS), 64, device=device, dtype=dtype)
        separate = []
        start = 0
        with torch.no_grad():
            for n in LENS:
                separate.append(module(x[start:start + n].unsqueeze(0)).squeeze(0))
                start += n
            self.assertEqual(patch_gated_deltanet_for_packing(module), 1)
            packed = module(x, attention_mask={"cu_seqlens": _cu(device), "max_seqlen": max(LENS)})
            # Unpacked calls still go to the original forward.
            plain = module(x[:LENS[0]].unsqueeze(0)).squeeze(0)
        self.assertEqual(packed.shape, x.shape)
        torch.testing.assert_close(packed.float(), torch.cat(separate).float(), atol=atol, rtol=atol)
        torch.testing.assert_close(plain.float(), separate[0].float(), atol=atol, rtol=atol)
        return module

    def test_fallback_kernels_run_each_sequence(self):
        # In environments with fla installed HF also uses a Triton gated norm,
        # so exercise the fallback split on CUDA when available.
        device = "cuda" if torch.cuda.is_available() else "cpu"
        module = self._check(device, torch.float32, 1e-4, force_fallback=True)
        from stratum.model.packed_linear_attention import _boundary_aware_kernels
        self.assertFalse(_boundary_aware_kernels(module))

    def test_cpu_probe_falls_back_to_each_sequence(self):
        # On CPU no kernel keeps packed sequences apart. Newer transformers
        # raise for packed kwargs; the patch must catch that and split.
        module = self._check("cpu", torch.float32, 1e-4)
        from stratum.model.packed_linear_attention import _boundary_aware_kernels
        self.assertFalse(_boundary_aware_kernels(module))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_boundary_aware_kernels(self):
        from stratum.model.packed_linear_attention import _boundary_aware_kernels
        dtype = torch.bfloat16 if torch.cuda.get_device_capability() >= (8, 0) else torch.float16
        module = self._check("cuda", dtype, 3e-2)
        if not _boundary_aware_kernels(module):
            self.skipTest("fla/causal_conv1d kernels not available; fallback covered separately")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_without_boundaries_sequences_would_leak(self):
        # Guard against a vacuous test: one unsegmented pass must differ.
        module = _deltanet("cuda", torch.float32 if torch.cuda.get_device_capability() < (8, 0)
                           else torch.bfloat16)
        x = torch.randn(sum(LENS), 64, device="cuda", dtype=next(module.parameters()).dtype)
        with torch.no_grad():
            whole = module(x.unsqueeze(0)).squeeze(0)
            second = module(x[LENS[0]:LENS[0] + LENS[1]].unsqueeze(0)).squeeze(0)
        self.assertFalse(torch.allclose(whole[LENS[0]:LENS[0] + LENS[1]].float(), second.float(),
                                        atol=1e-3))

    def test_seq_idx_from_cu_seqlens(self):
        from stratum.model.packed_linear_attention import seq_idx_from_cu_seqlens
        idx = seq_idx_from_cu_seqlens(_cu("cpu"), sum(LENS))
        self.assertEqual(idx.dtype, torch.int32)
        self.assertEqual(idx.tolist(), [[0] * 5 + [1] * 11 + [2] * 3])
        with self.assertRaises(ValueError):
            seq_idx_from_cu_seqlens(_cu("cpu"), sum(LENS) + 1)


@unittest.skipUnless(HAS_QWEN3_5, "transformers with qwen3_5 required")
class Qwen35LayerTypeRoutingTest(unittest.TestCase):
    def test_linear_layers_are_not_treated_as_full_attention(self):
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer
        from stratum.model.qwen35 import Qwen35ForCausalLMWrappedLayer

        cfg = Qwen3_5TextConfig(
            hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, intermediate_size=64, vocab_size=64, linear_num_key_heads=2,
            linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
            layer_types=["linear_attention", "full_attention"],
        )
        seen = {}
        layer = Qwen3_5DecoderLayer(cfg, layer_idx=0)
        layer.forward = lambda hs, attention_mask=None, **kw: seen.setdefault("mask", attention_mask) or hs
        wrapped = Qwen35ForCausalLMWrappedLayer(layer, idx=0)
        dense = {"full_attention": "FULL", "linear_attention": "LINEAR"}
        wrapped((torch.zeros(1, 2, 64), dense, None, None, {}, None, 0))
        self.assertEqual(seen["mask"], "LINEAR")


if __name__ == "__main__":
    unittest.main()
