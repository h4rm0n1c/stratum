#!/usr/bin/env python3
"""Verify all Magpie sources produce Codex-native tool call shapes.

Streams one row per HF source through extract_magpie_example() and asserts
every tool name in the normalized output is Codex-native (not in the
TOOL_NAME_MAP mapping).  Catches unmapped tool names that would produce
slop training data.

Usage:
    python3 scripts/verify_source_shapes.py
    HF_TOKEN=... python3 scripts/verify_source_shapes.py  # for gated datasets
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stratum.data.magpie import (
    DEFAULT_SOURCES,
    TOOL_NAME_MAP,
    MagpieSource,
    extract_magpie_example,
    normalize_codex_response_items,
    codex_response_items_to_openai_messages,
)

# All mapped tool names — if any appear in normalized output, something is wrong.
# Includes Claude/Fable tool names AND opencode-specific tools like todowrite.
MAPPED_TOOL_NAMES = frozenset(k.lower() for k in TOOL_NAME_MAP)

# Also treat any non-call_ prefixed ID as an issue
NON_CODEX_ID_PREFIXES = ("toolu_", "mcp_jsonrpc_", "custom_call_", "call_00_", "chatcmpl-tool-")


def check_tool_names(messages: list[dict], source_name: str) -> list[str]:
    """Check all tool names in messages are Codex-native.

    Returns a list of issues found (empty = clean).
    """
    issues: list[str] = []
    for msg in messages:
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            name = fn.get("name", "")
            if name.lower() in MAPPED_TOOL_NAMES:
                issues.append(f"unmapped tool name: {name!r}")
            # Check call_id prefix
            cid = tc.get("id", "")
            if cid and not cid.startswith("call_"):
                issues.append(f"non-Codex call_id prefix: {cid!r}")
            # Check tool_call_id on tool result messages if present
            if cid.startswith(NON_CODEX_ID_PREFIXES):
                issues.append(f"non-Codex call_id: {cid!r}")
    # Check tool result messages for non-call_ IDs
    for msg in messages:
        if msg.get("role") == "tool":
            tcid = msg.get("tool_call_id", "")
            if tcid and not tcid.startswith("call_"):
                issues.append(f"non-Codex tool_call_id: {tcid!r}")
    return issues


def verify_hf_source(source: MagpieSource) -> list[str]:
    """Stream a few rows from an HF source and verify tool shapes."""
    from datasets import load_dataset, Features, Value

    try:
        from datasets import List
    except ImportError:
        from datasets.features.features import List

    src_name = source.name
    issues: list[str] = []
    rows_tried = 0

    load_kwargs: dict[str, Any] = {}
    # penfever sources need explicit Features to avoid Parquet schema cast errors
    if source.path.startswith("penfever/nemotron-gym-agent-"):
        load_kwargs["features"] = Features({
            "conversations": List({"role": Value("string"), "content": Value("string")}),
            "agent": Value("string"),
            "model": Value("string"),
            "model_provider": Value("string"),
            "date": Value("string"),
            "task": Value("string"),
            "episode": Value("string"),
            "run_id": Value("string"),
            "trial_name": Value("string"),
            "result": Value("string"),
            "verifier_output": Value("string"),
        })

    for attempt in range(3):  # retry on transient errors
        try:
            ds = load_dataset(
                source.path,
                source.config,
                split=source.split or "train",
                revision=source.revision,
                streaming=True,
                **load_kwargs,
            )
            for row in ds:
                rows_tried += 1
                example = extract_magpie_example(row, text_field=source.text_field)
                if not example or not example.messages:
                    continue
                issues = check_tool_names(example.messages, src_name)
                return issues  # first non-empty row, return results
            # No rows with messages found
            return [f"no rows with messages (checked {rows_tried} rows)"]

        except Exception as exc:
            err = str(exc)
            if "Connection" in err and attempt < 2:
                time.sleep(2)
                continue
            return [f"error after {rows_tried} rows: {err}"]

    return issues


def main() -> None:
    start = time.perf_counter()
    results: dict[str, list[str]] = {}

    # ——— HF Sources ———
    hf_sources = [s for s in DEFAULT_SOURCES if s.kind == "hf_dataset"]
    print(f"Source verification ({len(hf_sources)} HF sources)")
    print(f"Python: {sys.version.split()[0]}")
    print()

    for src in hf_sources:
        label = f"  {src.name:45s}"
        print(f"{label} ...", end=" ", flush=True)

        try:
            issues = verify_hf_source(src)
        except Exception as exc:
            issues = [f"unhandled exception: {exc}"]

        results[src.name] = issues
        if not issues:
            print("OK")
        else:
            print("ISSUES:")
            for iss in issues:
                print(f"    - {iss}")

    # ——— Summary ———
    elapsed = time.perf_counter() - start
    passed = sum(1 for v in results.values() if not v)
    failed = sum(1 for v in results.values() if v)
    total = len(results)

    print(f"\n{'='*60}")
    print(f"Results: {passed}/{total} passed, {failed} failed")
    print(f"Elapsed: {elapsed:.1f}s")

    if failed:
        print(f"\nFailed sources:")
        for name, issues in sorted(results.items()):
            if issues:
                print(f"  - {name}:")
                for iss in issues[:3]:
                    print(f"      {iss}")
        sys.exit(1)


if __name__ == "__main__":
    main()
