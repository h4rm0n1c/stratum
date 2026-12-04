"""Streaming-build pieces that read a safetensors checkpoint directly."""

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn


def _has_safetensors() -> bool:
    try:
        import safetensors.torch  # noqa: F401
        # Some test modules stub ``transformers``; require the real package.
        from transformers.utils.hub import cached_file  # noqa: F401
    except Exception:
        return False
    return True


class _Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(4, 8))
        self.register_buffer("expert_bias", torch.zeros(4))
        self.register_buffer("scratch", torch.zeros(2), persistent=False)


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        from stratum.model.mlp_opt import CheckpointedModule
        self.feed_forward = CheckpointedModule(_Router())


class _Wrapped(nn.Module):
    """Mimics a Stratum wrapped decoder layer (global ``idx`` + ``layer``)."""

    def __init__(self, idx):
        super().__init__()
        self.idx = idx
        self.layer = _Layer()


@unittest.skipUnless(_has_safetensors(), "safetensors and transformers required")
class PersistentBufferLoadTest(unittest.TestCase):
    def test_loads_buffer_behind_wrapper_into_the_module_that_uses_it(self):
        # Regression: LFM2-MoE's router expert_bias sits behind
        # CheckpointedModule, which reports it without ".module.". Loading
        # must update the tensor the router reads, not a new wrapper buffer.
        from safetensors.torch import save_file
        from stratum.upload import load_persistent_buffers

        with tempfile.TemporaryDirectory() as tmp:
            bias = torch.tensor([0.4, -0.1, 0.0, 0.25])
            save_file({"model.layers.7.feed_forward.expert_bias": bias,
                       "model.layers.7.feed_forward.weight": torch.ones(4, 8)},
                      str(Path(tmp) / "model.safetensors"))
            stage = nn.Module()
            stage.layers = nn.ModuleList([_Wrapped(7)])
            loaded = load_persistent_buffers(stage, tmp, verbose=False)
            router = stage.layers[0].layer.feed_forward.module
            self.assertEqual(loaded, 1)
            torch.testing.assert_close(router.expert_bias, bias)
            self.assertNotIn("expert_bias", stage.layers[0].layer.feed_forward._buffers)
            torch.testing.assert_close(router.scratch, torch.zeros(2))  # non-persistent untouched

    def test_meta_buffer_is_materialised_on_its_owner(self):
        from safetensors.torch import save_file
        from stratum.upload import load_persistent_buffers

        with tempfile.TemporaryDirectory() as tmp:
            save_file({"model.layers.0.feed_forward.expert_bias": torch.arange(4.0)},
                      str(Path(tmp) / "model.safetensors"))
            stage = nn.Module()
            stage.layers = nn.ModuleList([_Wrapped(0)])
            router = stage.layers[0].layer.feed_forward.module
            router._buffers["expert_bias"] = torch.empty(4, device="meta")
            load_persistent_buffers(stage, tmp, verbose=False)
            torch.testing.assert_close(router.expert_bias, torch.arange(4.0))


@unittest.skipUnless(_has_safetensors(), "safetensors and transformers required")
class HostEmbeddingTest(unittest.TestCase):
    def test_mapped_shards_match_concatenated_table(self):
        from safetensors.torch import save_file
        from stratum.model.host_embedding import HostEmbedding, mapped_ngram_shards

        torch.manual_seed(0)
        table = torch.randn(23, 6).to(torch.bfloat16)
        pieces = {"model.layers.3.ple.ple_embedding.ngram_embedding.shard_%d.weight" % i: t
                  for i, t in enumerate(table.split([10, 7, 6]))}
        with tempfile.TemporaryDirectory() as tmp:
            save_file(pieces, str(Path(tmp) / "model.safetensors"))
            shards = mapped_ngram_shards(tmp, 3)
            self.assertEqual([s.rows for s in shards], [10, 7, 6])
            mapped = HostEmbedding(23, 6, torch.float16, shards=shards)
            memory = HostEmbedding(23, 6, torch.float16, table=table.to(torch.float16))
            ids = torch.tensor([[0, 9, 10, 22], [16, 17, 3, 3]])
            torch.testing.assert_close(mapped(ids), memory(ids))
            torch.testing.assert_close(mapped(ids), table.to(torch.float16)[ids])
            self.assertEqual(list(mapped.parameters()), [])
            self.assertEqual(list(mapped.buffers()), [])
            with self.assertRaises(KeyError):
                mapped_ngram_shards(tmp, 4)


if __name__ == "__main__":
    unittest.main()
