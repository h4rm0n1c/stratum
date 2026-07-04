"""Dataset tooling for Stratum."""

from .fable5 import (
    DEFAULT_48K_DATASETS,
    DEFAULT_CLAUDE_PROJECTS,
    DEFAULT_QZ_SOURCES,
    VOXTALK_FABLE5_ANCHOR,
    ClaudeTraceScanner,
    InventoryConfig,
    build_48k_lineage,
    build_inventory,
    build_candidate_traces,
    build_manifest,
    load_48k_seed_hashes,
    summarize_prepared_48k,
    write_json,
    write_jsonl,
)
from .magpie import MAGPIE_COUNTS, MAGPIE_NAME, MAGPIE_TARGET_EXAMPLES

__all__ = [
    "MAGPIE_COUNTS",
    "MAGPIE_NAME",
    "MAGPIE_TARGET_EXAMPLES",
    "DEFAULT_48K_DATASETS",
    "DEFAULT_CLAUDE_PROJECTS",
    "DEFAULT_QZ_SOURCES",
    "VOXTALK_FABLE5_ANCHOR",
    "ClaudeTraceScanner",
    "InventoryConfig",
    "build_48k_lineage",
    "build_inventory",
    "build_candidate_traces",
    "build_manifest",
    "load_48k_seed_hashes",
    "summarize_prepared_48k",
    "write_json",
    "write_jsonl",
]
