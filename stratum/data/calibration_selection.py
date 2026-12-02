"""Reproducible source/bucket-balanced REAP sampling without prefix bias.

Two passes over disk keep only the selected token rows in memory. This balances
declared metadata, not semantic capability coverage or quality. Exact/semantic
deduplication and capability evaluation remain separate composition work.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import heapq
import json
from pathlib import Path
from typing import Any


def canonical_json(value: Any) -> str:
    """Stable JSON identity for seeded ranking (matches normalization.canonical_json)."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _stratum(row):
    return (str(row.get("source") or row.get("magpie", {}).get("source") or "unknown"),
            str(row.get("bucket") or row.get("magpie", {}).get("bucket") or "unknown"))


def _eligibility(row, max_length):
    ids = row.get("input_ids")
    if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("invalid calibration input_ids")
    mask = row.get("attention_mask", [1] * len(ids))
    if len(mask) != len(ids) or any(type(i) is not int or i not in (0, 1) for i in mask):
        raise ValueError("invalid calibration attention_mask")
    if max_length and len(ids) > max_length:
        return "too_long"
    if row.get("tokenization", {}).get("parity_verified") is False:
        return "unverified_tokenization"
    return None


def select_calibration_rows(path: Path, *, max_length: int = 8192, num_samples: int = 4096,
                            seed: str = "stratum-reap-v1") -> tuple[list[dict], dict]:
    if min(max_length, num_samples) < 0:
        raise ValueError("Selection limits cannot be negative")
    counts, skipped = Counter(), Counter()
    first_hash = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for raw in stream:
            first_hash.update(raw)
            if not raw.strip():
                continue
            row = json.loads(raw)
            reason = _eligibility(row, max_length)
            if reason:
                skipped[reason] += 1
            else:
                counts[_stratum(row)] += 1
    if not counts:
        raise ValueError("no eligible calibration rows")
    quotas = dict.fromkeys(counts, 0)
    remaining = min(num_samples, sum(counts.values())) if num_samples else sum(counts.values())
    order = sorted(counts, key=lambda key: hashlib.sha256((seed + canonical_json(key)).encode()).digest())
    while remaining:
        active = [key for key in order if quotas[key] < counts[key]]
        share = max(1, remaining // len(active))
        for key in active:
            take = min(counts[key] - quotas[key], share, remaining)
            quotas[key] += take
            remaining -= take
    heaps = defaultdict(list)
    second_hash = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for line_number, raw in enumerate(stream):
            second_hash.update(raw)
            if not raw.strip():
                continue
            row = json.loads(raw)
            if _eligibility(row, max_length):
                continue
            key = _stratum(row)
            quota = quotas.get(key, 0)
            if not quota:
                continue
            identity = canonical_json([seed, key, row["input_ids"]])
            priority = int.from_bytes(hashlib.sha256(identity.encode()).digest(), "big")
            entry = (-priority, -line_number, row)
            heap = heaps[key]
            if len(heap) < quota:
                heapq.heappush(heap, entry)
            elif entry[:2] > heap[0][:2]:
                heapq.heapreplace(heap, entry)
    if first_hash.digest() != second_hash.digest():
        raise RuntimeError("calibration file changed during selection")
    rows = [entry[2] for key in sorted(heaps) for entry in sorted(heaps[key], key=lambda e: e[:2], reverse=True)]
    selected_sources, selected_buckets = Counter(), Counter()
    for row in rows:
        source, bucket = _stratum(row)
        selected_sources[source] += 1
        selected_buckets[bucket] += 1
    report = {"method": "source-bucket-balanced-hash-v1", "seed": seed,
              "input_sha256": first_hash.hexdigest(), "rows_eligible": sum(counts.values()),
              "rows_selected": len(rows), "skipped": dict(skipped),
              "counts_by_source": dict(selected_sources), "counts_by_bucket": dict(selected_buckets),
              "strata": [{"source": key[0], "bucket": key[1], "eligible": counts[key], "quota": quotas[key]} for key in sorted(counts)],
              "selected_row_ids": [row.get("row_id") for row in rows],
              "limits": ["Source/bucket metadata is not semantic capability coverage.",
                         "Legacy rows without parity metadata are not certified by this selector.",
                         "Exact and semantic deduplication have not been performed."]}
    return rows, report
