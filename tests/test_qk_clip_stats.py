"""Exact QK-Clip statistics, bound mode, LoRA baseline guard, recompute skip."""

import unittest

import torch
import torch.nn as nn

from stratum.qk_clip import (
    QK_CLIP_ENABLED_ATTR,
    QK_CLIP_STAT_MODE_ATTR,
    QK_CLIP_STAT_SOURCE_ATTR,
    QK_CLIP_STATS_ATTR,
    apply_qk_clip_to_modules,
    exact_max_logits,
    record_qk_clip_stats,
)


def brute_force(q, k, scale, window_left=-1):
    """(B, H, S, D) causal per-head max logit with GQA."""
    k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    scores = (q @ k.transpose(-1, -2)) * scale
    s = q.shape[2]
    i = torch.arange(s)[:, None]
    j = torch.arange(s)[None, :]
    valid = j <= i
    if window_left >= 0:
        valid &= j >= i - window_left
    return scores.masked_fill(~valid, float("-inf")).amax(dim=(0, 2, 3))


class ExactMaxLogitsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_batched_gqa_causal_matches_brute_force_with_small_chunks(self):
        q = torch.randn(2, 4, 13, 8)
        k = torch.randn(2, 2, 13, 8)
        got = exact_max_logits(q, k, scaling=0.35, chunk_elements=50)
        torch.testing.assert_close(got, brute_force(q, k, 0.35))

    def test_causal_mask_excludes_future_keys(self):
        q = torch.zeros(1, 1, 3, 1)
        k = torch.zeros(1, 1, 3, 1)
        q[0, 0, 0, 0] = 1.0
        k[0, 0, 2, 0] = 100.0  # only visible to query 2, whose q is 0
        self.assertEqual(float(exact_max_logits(q, k, scaling=1.0)[0]), 0.0)

    def test_sliding_window(self):
        q = torch.randn(1, 2, 9, 4)
        k = torch.randn(1, 2, 9, 4)
        got = exact_max_logits(q, k, scaling=1.0, window_size=(2, 0), chunk_elements=20)
        torch.testing.assert_close(got, brute_force(q, k, 1.0, window_left=2))

    def test_packed_sequences_do_not_see_each_other(self):
        q = torch.randn(9, 4, 8)
        k = torch.randn(9, 2, 8)
        cu = torch.tensor([0, 4, 9])
        got = exact_max_logits(q, k, scaling=0.5, cu_seqlens=cu)
        ref = torch.maximum(
            brute_force(q[:4].permute(1, 0, 2)[None], k[:4].permute(1, 0, 2)[None], 0.5),
            brute_force(q[4:].permute(1, 0, 2)[None], k[4:].permute(1, 0, 2)[None], 0.5),
        )
        torch.testing.assert_close(got, ref)

    def test_exact_is_never_above_bound(self):
        q = torch.randn(1, 4, 16, 8)
        k = torch.randn(1, 4, 16, 8)
        exact = exact_max_logits(q, k, scaling=1.0)
        bound = q.norm(dim=-1).amax(dim=(0, 2)) * k.norm(dim=-1).amax(dim=(0, 2))
        self.assertTrue(bool((exact <= bound + 1e-5).all()))


def _module(mode):
    m = nn.Module()
    setattr(m, QK_CLIP_ENABLED_ATTR, True)
    setattr(m, QK_CLIP_STAT_MODE_ATTR, mode)
    return m


class RecordModesTest(unittest.TestCase):
    def test_bound_mode_records_bound(self):
        m = _module("bound")
        q = torch.full((1, 1, 2, 2), 1.0)
        record_qk_clip_stats(m, q, -q, scaling=1.0)  # exact would be negative
        self.assertEqual(getattr(m, QK_CLIP_STAT_SOURCE_ATTR), "bound")
        torch.testing.assert_close(getattr(m, QK_CLIP_STATS_ATTR), torch.tensor([2.0]))

    def test_auto_mode_records_exact(self):
        m = _module("auto")
        q = torch.full((1, 1, 2, 2), 1.0)
        record_qk_clip_stats(m, q, -q, scaling=1.0)
        self.assertEqual(getattr(m, QK_CLIP_STAT_SOURCE_ATTR), "exact_recompute")
        torch.testing.assert_close(getattr(m, QK_CLIP_STATS_ATTR), torch.tensor([-2.0]))

    def test_stats_skipped_during_checkpoint_recompute(self):
        m = _module("auto")
        calls = []

        def fn(x):
            calls.append(1)
            record_qk_clip_stats(m, x, x, scaling=1.0)
            return x * x  # saves x, so backward must recompute fn

        x = torch.randn(1, 1, 3, 2, requires_grad=True)
        y = torch.utils.checkpoint.checkpoint(fn, x, use_reentrant=False)
        first = getattr(m, QK_CLIP_STATS_ATTR).clone()
        delattr(m, QK_CLIP_STATS_ATTR)
        y.sum().backward()
        self.assertEqual(len(calls), 2)  # forward + recompute really happened
        self.assertFalse(hasattr(m, QK_CLIP_STATS_ATTR))  # recompute recorded nothing
        self.assertEqual(first.numel(), 1)


class _Attn(nn.Module):
    def __init__(self, frozen_base: bool):
        super().__init__()
        self.head_dim = 1
        self.num_heads = 2
        self.q_proj = nn.Linear(2, 2, bias=False)
        self.k_proj = nn.Linear(2, 2, bias=False)
        for p in (self.q_proj.weight, self.k_proj.weight):
            p.requires_grad_(not frozen_base)
        if frozen_base:
            self.q_proj.lora_B = nn.Linear(1, 2, bias=False)
            self.k_proj.lora_B = nn.Linear(1, 2, bias=False)
            nn.init.ones_(self.q_proj.lora_B.weight)
            nn.init.ones_(self.k_proj.lora_B.weight)


class LoraBaselineGuardTest(unittest.TestCase):
    def _apply(self, m, smax):
        setattr(m, QK_CLIP_STATS_ATTR, torch.tensor(smax))
        setattr(m, QK_CLIP_STAT_SOURCE_ATTR, "exact_recompute")
        return apply_qk_clip_to_modules([m], threshold=100.0, cpu_offload=False)

    def test_frozen_base_heads_above_threshold_are_not_clipped_at_base_level(self):
        m = _Attn(frozen_base=True)
        stats = self._apply(m, [400.0, 50.0])  # first observation = base level
        self.assertEqual(stats["heads"], 0)
        self.assertEqual(stats["baseline_heads"], 1)
        torch.testing.assert_close(m.q_proj.lora_B.weight, torch.ones(2, 1))
        # Same base level later: still no clipping, so the adapter is not eroded.
        self.assertEqual(self._apply(m, [400.0, 60.0])["heads"], 0)

    def test_frozen_base_growth_above_base_level_is_clipped(self):
        m = _Attn(frozen_base=True)
        self._apply(m, [400.0, 50.0])
        stats = self._apply(m, [800.0, 50.0])
        self.assertEqual(stats["heads"], 1)
        self.assertAlmostEqual(stats["min_gamma"], 0.5)

    def test_trainable_base_uses_plain_threshold(self):
        m = _Attn(frozen_base=False)
        stats = self._apply(m, [400.0, 50.0])
        self.assertEqual(stats["heads"], 1)
        self.assertEqual(stats["baseline_heads"], 0)
        self.assertAlmostEqual(stats["min_gamma"], 0.25)


if __name__ == "__main__":
    unittest.main()
