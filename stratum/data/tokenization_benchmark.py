"""Measure exact token parity and warmed encoding on real normalized episodes.

No synthetic text repetition; trials reuse the same bounded corpus. Rendering,
initialization, cache I/O, and HF parity validation are outside timed encoding.
This is not an end-to-end pipeline throughput claim.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import time

from .tokenization import Encoder, ProjectionError, file_sha256


def benchmark(source: Path, tokenizer, *, rows: int = 64, trials: int = 5) -> dict:
    if min(rows, trials) < 1:
        raise ValueError("rows and trials must be positive")
    hf = Encoder(tokenizer)
    giga = Encoder(tokenizer, backend="gigatoken")
    texts, renderings = [], []
    reasons = Counter()
    seen = 0
    with source.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            if seen >= rows:
                break
            seen += 1
            try:
                text, rendering = hf.render(json.loads(line))
            except ProjectionError as exc:
                reasons[str(exc)] += 1
                continue
            texts.append(text)
            renderings.append(rendering)
    if not texts:
        raise ValueError("No renderable rows in the requested prefix")
    reference = hf.encode(texts)
    accelerated = giga.encode(texts)
    if reference != accelerated:
        raise RuntimeError("Gigatoken parity mismatch")
    if any(ids != hf.chat_ids(rendering) for ids, rendering in zip(reference, renderings)):
        raise RuntimeError("HF chat/rendered-text parity mismatch")
    timings = {"hf": [], "gigatoken": []}
    for trial in range(trials):
        # Alternate order to reduce consistent warm-cache ordering bias.
        for name, encoder in (("hf", hf), ("gigatoken", giga))[::1 if trial % 2 == 0 else -1]:
            start = time.perf_counter()
            actual = encoder.encode(texts)
            timings[name].append(time.perf_counter() - start)
            if actual != reference:
                raise RuntimeError("Non-deterministic token IDs")
    medians = {name: statistics.median(values) for name, values in timings.items()}
    return {"source": str(source.resolve()), "source_sha256": file_sha256(source),
            "prefix_rows_requested": rows, "rows_seen": seen, "rows_encoded": len(texts),
            "rejections": dict(reasons), "bytes_encoded": sum(len(text.encode()) for text in texts),
            "tokens_encoded": sum(map(len, reference)), "exact_chat_token_parity": True,
            "trials": trials, "seconds": timings, "median_seconds": medians,
            "encoding_speedup": medians["hf"] / medians["gigatoken"],
            "tokenizers": {"hf": hf.identity, "gigatoken": giga.identity},
            "scope": "warmed encoding only; excludes rendering, parity checks, cache and output I/O"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("output must differ from source")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision,
                                              local_files_only=args.local_files_only, trust_remote_code=False)
    report = benchmark(args.source, tokenizer, rows=args.rows, trials=args.trials)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("rows_seen", "rows_encoded", "tokens_encoded", "exact_chat_token_parity", "median_seconds", "encoding_speedup")}, indent=2))


if __name__ == "__main__":
    main()
