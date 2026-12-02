"""Tests for capability-dispatched attention backends and the SDPA path."""

import sys
import types
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

import stratum.attention_backend as ab
from stratum.qk_clip import (
    QK_CLIP_ENABLED_ATTR,
    QK_CLIP_STAT_MODE_ATTR,
    QK_CLIP_STAT_SOURCE_ATTR,
    QK_CLIP_STATS_ATTR,
    flash_attention_with_qk_clip_stats,
    record_qk_clip_stats,
)



def _has_real_transformers() -> bool:
    # Other test modules may install a stub ``transformers`` without a spec.
    try:
        from transformers import Lfm2MoeConfig  # noqa: F401
        from transformers.models.lfm2_moe import modeling_lfm2_moe  # noqa: F401
    except Exception:
        return False
    return True


HAS_TRANSFORMERS = _has_real_transformers()


def _math_attention(q, k, v, *, dropout_p, softmax_scale, causal):
    """Reference (B, H, S, D) attention using the plain math formula."""
    return F.scaled_dot_product_attention(
        q, k, v, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale
    )


def _reference_flash_layout(q, k, v, scale):
    """(B, S, H, D) causal attention with GQA, computed eagerly."""
    groups = q.shape[2] // k.shape[2]
    k = k.repeat_interleave(groups, dim=2)
    v = v.repeat_interleave(groups, dim=2)
    qh, kh, vh = (t.transpose(1, 2) for t in (q, k, v))
    scores = (qh @ kh.transpose(-1, -2)) * scale
    s = q.shape[1]
    mask = torch.ones(s, s, dtype=torch.bool, device=q.device).tril()
    scores = scores.masked_fill(~mask, float("-inf"))
    return (scores.softmax(-1) @ vh).transpose(1, 2)


def _fake_flash_modules():
    def fn(*a, **k):
        raise AssertionError("not called")

    def varlen(*a, **k):
        raise AssertionError("not called")

    mods = {}
    for name in ("flash_attn", "flash_attn_v100"):
        m = types.ModuleType(name)
        m.flash_attn_func = fn
        m.flash_attn_varlen_func = varlen
        mods[name] = m
    return mods


class CapabilityDispatchTest(unittest.TestCase):
    def test_cpu_device_has_no_cuda_backend(self):
        self.assertIsNone(ab.select_attention_backend(torch.device("cpu")))
        self.assertIsNone(ab.select_attention_backend(torch.device("cpu"), varlen=True))

    def test_flash_capabilities_keep_flash_kernels(self):
        with mock.patch.dict(sys.modules, _fake_flash_modules()):
            self.assertEqual(ab._backend_for_capability((7, 0), varlen=False).name, "flash_attn_v100")
            self.assertEqual(ab._backend_for_capability((7, 0), varlen=True).name, "flash_attn_v100_varlen")
            self.assertEqual(ab._backend_for_capability((8, 6), varlen=False).name, "flash_attn")
            self.assertEqual(ab._backend_for_capability((9, 0), varlen=True).name, "flash_attn_varlen")

    def test_flash_capability_without_package_does_not_use_sdpa(self):
        with mock.patch.dict(sys.modules, {"flash_attn": None, "flash_attn_v100": None}):
            self.assertIsNone(ab._backend_for_capability((7, 0), varlen=False))
            self.assertIsNone(ab._backend_for_capability((8, 6), varlen=True))

    def test_pascal_and_turing_use_efficient_sdpa(self):
        for sm in [(6, 0), (6, 1), (7, 5), (5, 2)]:
            backend = ab._backend_for_capability(sm, varlen=False)
            self.assertEqual(backend.name, ab.SDPA_EFFICIENT, sm)
            self.assertIs(backend.fn, ab.sdpa_efficient_func)
            varlen = ab._backend_for_capability(sm, varlen=True)
            self.assertEqual(varlen.name, ab.SDPA_EFFICIENT_VARLEN, sm)
            self.assertIs(varlen.fn, ab.sdpa_efficient_varlen_func)

    def test_pre_maxwell_has_no_backend(self):
        self.assertIsNone(ab._backend_for_capability((3, 7), varlen=False))


class SdpaLayoutTest(unittest.TestCase):
    """Layout, GQA, and varlen logic, with the kernel swapped for math on CPU."""

    def setUp(self):
        patcher = mock.patch.object(ab, "_efficient_sdpa", _math_attention)
        patcher.start()
        self.addCleanup(patcher.stop)
        torch.manual_seed(0)

    def test_batched_matches_reference_with_gqa(self):
        q = torch.randn(2, 7, 4, 8)
        k = torch.randn(2, 7, 2, 8)
        v = torch.randn(2, 7, 2, 8)
        out = ab.sdpa_efficient_func(q, k, v, dropout_p=0.0, softmax_scale=0.3, causal=True)
        self.assertEqual(out.shape, q.shape)
        torch.testing.assert_close(out, _reference_flash_layout(q, k, v, 0.3))

    def test_varlen_matches_per_sequence_reference(self):
        lens = [3, 5, 1]
        cu = torch.tensor([0, 3, 8, 9], dtype=torch.int32)
        q = torch.randn(9, 4, 8)
        k = torch.randn(9, 2, 8)
        v = torch.randn(9, 2, 8)
        out = ab.sdpa_efficient_varlen_func(
            q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=5, max_seqlen_k=5,
            dropout_p=0.0, softmax_scale=0.25, causal=True,
        )
        self.assertEqual(out.shape, q.shape)
        start = 0
        for n in lens:
            sl = slice(start, start + n)
            ref = _reference_flash_layout(q[sl][None], k[sl][None], v[sl][None], 0.25)[0]
            torch.testing.assert_close(out[sl], ref)
            start += n

    def test_varlen_rejects_mismatched_token_count(self):
        cu = torch.tensor([0, 3], dtype=torch.int32)
        q = torch.randn(4, 2, 8)
        with self.assertRaisesRegex(RuntimeError, "cu_seqlens_q ends at 3"):
            ab.sdpa_efficient_varlen_func(q, q, q, cu, cu, causal=True)

    def test_sliding_window_is_refused(self):
        q = torch.randn(1, 4, 2, 8)
        with self.assertRaisesRegex(RuntimeError, "sliding-window"):
            ab.sdpa_efficient_func(q, q, q, causal=True, window_size=(128, 0))
        # The full-attention sentinel is accepted.
        ab.sdpa_efficient_func(q, q, q, causal=True, window_size=(-1, -1))


class SdpaKernelRestrictionTest(unittest.TestCase):
    def test_kernel_failure_is_loud_not_math_fallback(self):
        # CPU has no memory-efficient kernel, so the restricted call must fail
        # rather than run the math kernel.
        q = torch.randn(1, 4, 2, 8)
        with self.assertRaisesRegex(RuntimeError, "not falling back to quadratic math"):
            ab.sdpa_efficient_func(q, q, q, causal=True)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class SdpaCudaParityTest(unittest.TestCase):
    def test_forward_backward_parity_fp16(self):
        torch.manual_seed(0)
        dev = torch.device("cuda")
        q = torch.randn(2, 64, 4, 64, device=dev, dtype=torch.float16, requires_grad=True)
        k = torch.randn(2, 64, 2, 64, device=dev, dtype=torch.float16, requires_grad=True)
        v = torch.randn(2, 64, 2, 64, device=dev, dtype=torch.float16, requires_grad=True)
        out = ab.sdpa_efficient_func(q, k, v, softmax_scale=0.125, causal=True)
        out.float().square().sum().backward()
        grads = [t.grad.clone() for t in (q, k, v)]

        qr, kr, vr = (t.detach().float().requires_grad_() for t in (q, k, v))
        ref = _reference_flash_layout(qr, kr, vr, 0.125)
        ref.square().sum().backward()
        torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
        for g, r in zip(grads, (qr.grad, kr.grad, vr.grad)):
            torch.testing.assert_close(g.float(), r, atol=5e-2, rtol=5e-2)

    def test_varlen_parity_fp16(self):
        torch.manual_seed(0)
        dev = torch.device("cuda")
        cu = torch.tensor([0, 40, 41, 96], dtype=torch.int32, device=dev)
        q = torch.randn(96, 4, 64, device=dev, dtype=torch.float16)
        k = torch.randn(96, 2, 64, device=dev, dtype=torch.float16)
        out = ab.sdpa_efficient_varlen_func(q, k, k, cu, cu, 55, 55, softmax_scale=0.125, causal=True)
        for s, e in [(0, 40), (40, 41), (41, 96)]:
            ref = _reference_flash_layout(
                q[s:e][None].float(), k[s:e][None].float(), k[s:e][None].float(), 0.125
            )[0]
            torch.testing.assert_close(out[s:e].float(), ref, atol=2e-2, rtol=2e-2)


class QkClipWithoutFlashTest(unittest.TestCase):
    def _module(self, mode):
        module = torch.nn.Module()
        setattr(module, QK_CLIP_ENABLED_ATTR, True)
        setattr(module, QK_CLIP_STAT_MODE_ATTR, mode)
        return module

    def test_auto_mode_uses_exact_recompute_and_calls_sdpa_once(self):
        module = self._module("auto")
        calls = []

        def fake_sdpa(q, k, v, **kwargs):
            calls.append(kwargs)
            return q

        fake_sdpa.supports_return_max_logits = False
        q = torch.full((1, 3, 2, 4), 2.0)  # (B, S, H, D) -> |q| = 4
        k = torch.full((1, 3, 1, 4), 1.0)  # |k| = 2
        flash_attention_with_qk_clip_stats(
            module, ab.SDPA_EFFICIENT, fake_sdpa, q, k, k,
            query_states=q.transpose(1, 2), key_states=k.transpose(1, 2),
            scaling=0.5, causal=True,
        )
        self.assertEqual(len(calls), 1)
        self.assertNotIn("return_max_logits", calls[0])
        self.assertEqual(getattr(module, QK_CLIP_STAT_SOURCE_ATTR), "exact_recompute")
        torch.testing.assert_close(getattr(module, QK_CLIP_STATS_ATTR), torch.tensor([4.0, 4.0]))

    def test_real_sdpa_backend_is_marked_without_max_logits(self):
        self.assertIs(ab.sdpa_efficient_func.supports_return_max_logits, False)
        self.assertIs(ab.sdpa_efficient_varlen_func.supports_return_max_logits, False)

    def test_exact_flash_mode_refuses_sdpa(self):
        module = self._module("exact_flash")
        q = torch.ones(1, 2, 1, 2)
        with self.assertRaisesRegex(RuntimeError, "cannot return per-head max logits"):
            flash_attention_with_qk_clip_stats(
                module, ab.SDPA_EFFICIENT, ab.sdpa_efficient_func, q, q, q,
                query_states=q, key_states=q, scaling=1.0,
            )

    def test_exact_flash_mode_refuses_eager_bound_path(self):
        module = self._module("exact_flash")
        q = torch.ones(1, 1, 2, 2)
        with self.assertRaisesRegex(RuntimeError, "exact_flash"):
            record_qk_clip_stats(module, q, q, scaling=1.0)
        self.assertFalse(hasattr(module, QK_CLIP_STATS_ATTR))

    def test_disabled_qk_clip_ignores_mode(self):
        module = self._module("exact_flash")
        setattr(module, QK_CLIP_ENABLED_ATTR, False)
        q = torch.ones(1, 1, 2, 2)
        record_qk_clip_stats(module, q, q, scaling=1.0)  # no raise


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers required")
class Lfm25BatchedAttentionLayoutTest(unittest.TestCase):
    """The unpacked flash path must match eager attention numerically."""

    def _attention(self):
        from transformers import Lfm2MoeConfig
        from stratum.model.lfm25 import Lfm25FlashAttention

        config = Lfm2MoeConfig(
            vocab_size=32, hidden_size=32, intermediate_size=32, moe_intermediate_size=16,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            num_experts=2, num_experts_per_tok=1, layer_types=["full_attention"],
        )
        config._attn_implementation = "eager"
        torch.manual_seed(0)
        return Lfm25FlashAttention(config, layer_idx=0).eval(), config

    def test_unpacked_flash_path_matches_eager(self):
        from transformers.models.lfm2_moe.modeling_lfm2_moe import Lfm2MoeRotaryEmbedding

        attn, config = self._attention()
        b, s = 2, 6
        x = torch.randn(b, s, config.hidden_size)
        pos = torch.arange(s).unsqueeze(0).expand(b, -1)
        cos_sin = Lfm2MoeRotaryEmbedding(config)(x, pos)
        causal = torch.full((s, s), float("-inf")).triu(1)[None, None].expand(b, 1, s, s)

        eager_out, _ = attn(x, cos_sin, attention_mask=causal)

        backend = ab.AttentionBackend("fake_flash", ab.sdpa_efficient_func)
        with mock.patch.object(ab, "_efficient_sdpa", _math_attention), \
                mock.patch.object(type(attn), "_select_flash_backend", lambda self, d: backend):
            flash_out, _ = attn(x, cos_sin, attention_mask=None)
        torch.testing.assert_close(flash_out, eager_out, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
