"""Frozen embedding tables served from host memory.

Qwen4's per-layer n-gram embedding is ~20B parameters (~41 GB in bf16) but
each token reads only ``2 * heads_per_ngram`` rows. Streaming it to a GPU every
step, or quantizing it, would be wasteful, so Stratum keeps it on the host and
gathers only the rows a batch needs.

:class:`HostEmbedding` replaces an ``nn.Embedding``. Its ``weight`` is a
plain (non-parameter) CPU tensor, so Stratum's NF4/FP16 staging and
``ensure_weights`` never see it, and HF's n-gram module, which runs the lookup
on ``ngram_embedding.weight.device`` and moves the result back, does a host
gather without changes. Rows come either from an in-memory table or from a
memory map of the checkpoint's safetensors files, so the table costs page
cache instead of process memory.
"""

from __future__ import annotations

import json
import re
import struct
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from stratum.upload import checkpoint_tensor_files

_ST_DTYPES = {
    "BF16": (np.uint16, torch.bfloat16),
    "F16": (np.uint16, torch.float16),
    "F32": (np.float32, torch.float32),
}


class _MappedTensor:
    """Read-only memory map of one 2D tensor inside a safetensors file."""

    def __init__(self, path: str, name: str):
        with open(path, "rb") as fh:
            header_len = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(header_len))
        meta = header[name]
        if meta["dtype"] not in _ST_DTYPES:
            raise ValueError(f"{name}: unsupported safetensors dtype {meta['dtype']}")
        np_dtype, self.torch_dtype = _ST_DTYPES[meta["dtype"]]
        rows, cols = meta["shape"]
        start = 8 + header_len + meta["data_offsets"][0]
        self.rows, self.cols = int(rows), int(cols)
        self.array = np.memmap(path, dtype=np_dtype, mode="r", offset=start, shape=(self.rows, self.cols))

    def gather(self, idx: np.ndarray) -> torch.Tensor:
        out = torch.from_numpy(np.ascontiguousarray(self.array[idx]))
        return out.view(self.torch_dtype)


class HostEmbedding(nn.Module):
    """Frozen ``nn.Embedding`` replacement whose table stays in host memory."""

    def __init__(self, num_embeddings: int, embedding_dim: int, dtype: torch.dtype, *,
                 table: Optional[torch.Tensor] = None,
                 shards: Optional[Sequence[_MappedTensor]] = None):
        super().__init__()
        if (table is None) == (shards is None):
            raise ValueError("pass exactly one of table or shards")
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.dtype = dtype
        # Plain attribute, not a Parameter/buffer: invisible to staging, PEFT
        # and .to(); HF only reads ``weight.device`` to place the ids.
        self.weight = table.detach().cpu() if table is not None else torch.empty(0, dtype=dtype)
        self._shards = list(shards) if shards is not None else None
        if self._shards is not None:
            starts = np.cumsum([0] + [s.rows for s in self._shards])
            self._starts = starts
            if int(starts[-1]) < self.num_embeddings:
                raise ValueError(
                    f"n-gram shards hold {int(starts[-1])} rows, need {self.num_embeddings}"
                )

    def extra_repr(self) -> str:
        source = "memory" if self._shards is None else f"mmap x{len(self._shards)}"
        return f"{self.num_embeddings}, {self.embedding_dim}, source={source}"

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).to("cpu", torch.long)
        if self._shards is None:
            rows = self.weight.index_select(0, flat)
        else:
            idx = flat.numpy()
            rows = torch.empty(idx.shape[0], self.embedding_dim, dtype=self._shards[0].torch_dtype)
            shard_of = np.searchsorted(self._starts, idx, side="right") - 1
            for s in np.unique(shard_of):
                sel = np.nonzero(shard_of == s)[0]
                rows[torch.from_numpy(sel)] = self._shards[s].gather(idx[sel] - self._starts[s])
        return rows.to(self.dtype).view(*ids.shape, self.embedding_dim)


def mapped_ngram_shards(name_or_path: str, layer_idx: int) -> list[_MappedTensor]:
    """Memory maps for layer *layer_idx*'s n-gram table, in row order.

    The checkpoint stores it as ``ngram_embedding.shard_<i>.weight`` pieces that
    HF concatenates along rows, or as one ``ngram_embedding.weight``.
    """
    pattern = re.compile(
        rf"(?:^|\.)layers\.{layer_idx}\.ple\.ple_embedding\.ngram_embedding\.(?:shard_(\d+)\.)?weight$"
    )
    found = []
    for key, path in checkpoint_tensor_files(name_or_path).items():
        m = pattern.search(key)
        if m:
            found.append((int(m.group(1)) if m.group(1) is not None else -1, key, path))
    if not found:
        raise KeyError(f"no n-gram embedding for layer {layer_idx} in {name_or_path}")
    found.sort()
    if found[0][0] == -1 and len(found) > 1:
        raise ValueError(f"layer {layer_idx}: both sharded and unsharded n-gram tables found")
    return [_MappedTensor(path, key) for _, key, path in found]


def replace_with_host_embedding(embedding: nn.Embedding, *, layer_idx: int,
                                name_or_path: Optional[str], dtype: torch.dtype) -> HostEmbedding:
    """A :class:`HostEmbedding` with *embedding*'s rows: its in-memory weight,
    or a memory map of the checkpoint when the model was built on meta."""
    weight = embedding.weight
    if weight.device.type != "meta":
        return HostEmbedding(weight.shape[0], weight.shape[1], dtype, table=weight.data.to(dtype))
    if not name_or_path:
        raise RuntimeError("n-gram embedding is on meta and no checkpoint path is known")
    return HostEmbedding(weight.shape[0], weight.shape[1], dtype,
                         shards=mapped_ngram_shards(name_or_path, layer_idx))
