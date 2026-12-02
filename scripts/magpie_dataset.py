#!/usr/bin/env python3
"""Build and audit the Magpie frontier REAP calibration dataset."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stratum.data.magpie import (  # noqa: E402
    MAGPIE_COUNTS,
    build_hf_source_rows,
    build_local_source_rows,
    build_manifest,
    load_source_registry,
    summarize_labels_file,
    write_default_source_registry,
    write_json,
    write_jsonl,
)


def append_jsonl(dst: Path, src: Path) -> int:
    count = 0
    with src.open("r", encoding="utf-8") as fsrc, dst.open("a", encoding="utf-8") as fdst:
        for line in fsrc:
            if line.strip():
                fdst.write(line)
                count += 1
    return count


def summarize_selected_rows(selected: list[dict]) -> dict:
    tool_rows = 0
    tool_count = 0
    tool_count_dropped = 0
    template_error_rows = 0
    render_kinds: dict[str, int] = {}
    processors: dict[str, int] = {}
    for row in selected:
        magpie = row.get("magpie") or {}
        row_tool_count = int(magpie.get("tool_count") or 0)
        row_dropped = int(magpie.get("tool_count_dropped") or 0)
        tool_count += row_tool_count
        tool_count_dropped += row_dropped
        if row_tool_count:
            tool_rows += 1
        if magpie.get("tool_template_error") or magpie.get("message_tool_template_error"):
            template_error_rows += 1
        render_kind = str(magpie.get("render_kind") or "unknown")
        processor = str(magpie.get("processor") or "unknown")
        render_kinds[render_kind] = render_kinds.get(render_kind, 0) + 1
        processors[processor] = processors.get(processor, 0) + 1
    return {
        "tool_rows": tool_rows,
        "tool_count": tool_count,
        "tool_count_dropped": tool_count_dropped,
        "template_error_rows": template_error_rows,
        "render_kinds": dict(sorted(render_kinds.items())),
        "processors": dict(sorted(processors.items())),
    }


def validate_source_shard(source, selected: list[dict], report: dict) -> None:
    status = str(report.get("status") or "")
    if status in {"missing", "needs_tokenizer"}:
        raise RuntimeError(f"Magpie source {source.name!r} failed with status {status}: {report}")
    summary = summarize_selected_rows(selected)
    report.update(summary)
    if summary["tool_count_dropped"] or summary["template_error_rows"]:
        raise RuntimeError(
            f"Magpie source {source.name!r} dropped or downgraded tool data while rendering: "
            f"tool_count_dropped={summary['tool_count_dropped']} "
            f"template_error_rows={summary['template_error_rows']}"
        )


def build_source_shard(
    source,
    *,
    command: str,
    source_out_dir: Path,
    tokenizer_name: str,
    max_seq_len: int | None,
    sample_seed: int,
    no_tokenize_text: bool,
    max_scan_rows_per_source: int | None,
    shuffle_buffer_size: int,
    anonymize: bool = False,
) -> tuple[str, str, dict]:
    tokenizer = None if no_tokenize_text else load_tokenizer(tokenizer_name)
    if source.kind.startswith("local"):
        selected, report = build_local_source_rows(
            source,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            seed=sample_seed,
            require_tokenizer_for_text=not no_tokenize_text,
            anonymize=anonymize,
        )
    elif source.kind == "hf_dataset":
        if tokenizer is None:
            raise RuntimeError("HF source builds require tokenization")
        selected, report = build_hf_source_rows(
            source,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            seed=sample_seed,
            max_scan_rows=max_scan_rows_per_source,
            shuffle_buffer_size=shuffle_buffer_size,
            anonymize=anonymize,
        )
    elif source.kind == "pending_external":
        raise RuntimeError(
            f"Magpie source {source.name!r} is pending external materialization: {source.path}. "
            "Replace it in magpie_sources.json with a pinned local_jsonl_or_labels/local_labels "
            "or hf_dataset entry before running a full build, or use --limit-bucket for smoke tests."
        )
    else:
        raise RuntimeError(f"unsupported Magpie source kind for {source.name}: {source.kind}")
    validate_source_shard(source, selected, report)
    shard_path = source_out_dir / f"{source.name}.labels.jsonl"
    write_jsonl(shard_path, selected)
    return source.name, str(shard_path), report


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name, trust_remote_code=True)


MAX_SOURCE_WORKERS = 4


def resolve_source_workers(requested: int | None, source_count: int) -> int:
    if requested and requested > 0:
        return max(1, min(int(requested), max(1, source_count), MAX_SOURCE_WORKERS))
    env_value = os.environ.get("MAGPIE_SOURCE_WORKERS")
    if env_value:
        env_workers = int(env_value)
        if env_workers > 0:
            return max(1, min(env_workers, max(1, source_count), MAX_SOURCE_WORKERS))
    cpu_count = os.cpu_count() or 1
    return max(1, min(max(1, source_count), cpu_count, MAX_SOURCE_WORKERS))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("out/magpie-frontier-calib-v1"))
    ap.add_argument("--sources", type=Path, default=None, help="Optional Magpie source registry JSON.")
    ap.add_argument("--tokenizer", default="deepreinforce-ai/Ornith-1.0-35B")
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--sample-seed", type=int, default=42)
    ap.add_argument(
        "--source-workers",
        type=int,
        default=0,
        help="Build independent source shards in parallel. Default 0 means auto: min(selected sources, CPU count).",
    )
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("write-default-sources", help="Write the default source registry and exit.")
    summarize_parser = sub.add_parser("summarize", help="Summarize an existing Magpie labels file.")
    summarize_parser.add_argument("--labels", type=Path, required=True)
    build_parser = sub.add_parser("build-local", help="Build from local sources in the registry.")
    build_parser.add_argument("--no-tokenize-text", action="store_true", help="Only include pre-tokenized rows.")
    build_parser.add_argument("--anonymize-pii", action="store_true", help="Anonymize PII per NIST SP 800-188.")
    build_parser.add_argument(
        "--limit-bucket",
        action="append",
        default=[],
        help="Restrict build to one bucket; may be passed multiple times for dry runs.",
    )
    full_parser = sub.add_parser("build", help="Build all selected registry sources, including streaming HF datasets.")
    full_parser.add_argument("--anonymize-pii", action="store_true", help="Anonymize PII per NIST SP 800-188.")
    full_parser.add_argument(
        "--limit-bucket",
        action="append",
        default=[],
        help="Restrict build to one bucket; may be passed multiple times for dry runs.",
    )
    full_parser.add_argument("--max-scan-rows-per-source", type=int, default=None)
    full_parser.add_argument("--shuffle-buffer-size", type=int, default=10_000)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sources_path = args.sources or (args.out_dir / "magpie_sources.json")

    if args.command == "write-default-sources":
        write_default_source_registry(sources_path)
        print(json.dumps({"wrote": str(sources_path), "counts_by_bucket": MAGPIE_COUNTS}))
        return

    if args.command == "summarize":
        summary = summarize_labels_file(args.labels)
        write_json(args.out_dir / "magpie_counts.json", summary)
        print(json.dumps(summary))
        return

    sources = load_source_registry(args.sources)
    limit_bucket = getattr(args, "limit_bucket", [])
    if limit_bucket:
        allowed = set(limit_bucket)
        sources = [source for source in sources if source.bucket in allowed]
    if args.command == "build-local":
        sources_to_build = [source for source in sources if source.kind.startswith("local")]
        if not sources_to_build:
            raise RuntimeError("build-local has no local sources in the selected registry/buckets")
    else:
        sources_to_build = sources
        pending = [source for source in sources_to_build if source.kind == "pending_external"]
        if pending:
            details = ", ".join(f"{source.name}={source.path}" for source in pending)
            raise RuntimeError(
                "Magpie has unresolved external source(s): "
                f"{details}. Replace them in magpie_sources.json with pinned local or HF sources before "
                "running a full build, or use --limit-bucket for smoke tests."
            )

    source_out_dir = args.out_dir / "sources"
    source_out_dir.mkdir(parents=True, exist_ok=True)
    labels_path = args.out_dir / "magpie-frontier-calib-v1.labels.jsonl"
    if labels_path.exists():
        labels_path.unlink()
    shard_by_source: dict[str, Path] = {}
    report_by_source: dict[str, dict] = {}
    worker_count = resolve_source_workers(args.source_workers, len(sources_to_build))
    build_kwargs = {
        "command": args.command,
        "source_out_dir": source_out_dir,
        "tokenizer_name": args.tokenizer,
        "max_seq_len": args.max_seq_len,
        "sample_seed": args.sample_seed,
        "no_tokenize_text": getattr(args, "no_tokenize_text", False),
        "max_scan_rows_per_source": getattr(args, "max_scan_rows_per_source", None),
        "shuffle_buffer_size": getattr(args, "shuffle_buffer_size", 10_000),
        "anonymize": getattr(args, "anonymize_pii", False),
    }
    print(
        json.dumps(
            {
                "event": "magpie_start",
                "sources": len(sources_to_build),
                "source_workers": worker_count,
                "max_seq_len": args.max_seq_len,
                "out_dir": str(args.out_dir),
            }
        ),
        flush=True,
    )
    if worker_count == 1:
        for source in sources_to_build:
            name, shard, report = build_source_shard(source, **build_kwargs)
            shard_by_source[name] = Path(shard)
            report_by_source[name] = report
            print(json.dumps({"event": "magpie_source", "shard": shard, **report}), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(build_source_shard, source, **build_kwargs): source.name
                for source in sources_to_build
            }
            for future in as_completed(futures):
                name, shard, report = future.result()
                shard_by_source[name] = Path(shard)
                report_by_source[name] = report
                print(json.dumps({"event": "magpie_source", "shard": shard, **report}), flush=True)

    row_count = 0
    reports = []
    for source in sources_to_build:
        shard_path = shard_by_source[source.name]
        reports.append(report_by_source[source.name])
        row_count += append_jsonl(labels_path, shard_path)
    manifest = build_manifest(
        output_file=labels_path,
        sources=sources,
        source_reports=reports,
        sample_seed=args.sample_seed,
        max_seq_len=args.max_seq_len,
        tokenizer_name=args.tokenizer,
        builder_git_commit=git_commit(),
    )
    write_json(args.out_dir / "magpie_manifest.json", manifest)
    write_json(args.out_dir / "magpie_counts.json", manifest["summary"])
    write_json(args.out_dir / "magpie_filter_report.json", {"source_reports": reports})
    if args.sources is None:
        write_default_source_registry(args.out_dir / "magpie_sources.json")
    print(json.dumps({"event": "magpie_done", "labels": str(labels_path), "rows": row_count}))
    sys.stdout.flush()
    if any(source.kind == "hf_dataset" for source in sources_to_build):
        os._exit(0)


if __name__ == "__main__":
    main()
