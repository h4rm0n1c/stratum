"""Streaming storage adapters for the Magpie semantic-normalization boundary.

Run with ``python3 -m stratum.data.normalization_sources --help``. No inference,
quality filtering, sampling, or source database writes happen in this module.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
from typing import Any, Iterator

from .normalization import canonical_json, content_sha256, normalize_record, normalizer_fingerprint


SOURCE_KINDS = ("codex", "claude", "claude_segments", "opencode", "pool", "jsonl", "hf_dataset")


def source_files(path: Path) -> list[Path]:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*.jsonl") if p.is_file())


def _jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("expected an object")
            except (ValueError, json.JSONDecodeError) as exc:
                # A corrupt line is evidence, not an invented user utterance.
                value = {"type": "normalization_decode_error", "line": line_number,
                         "raw": line.rstrip("\n"), "error": str(exc)}
            yield line_number, value


def iter_source_records(
    source_kind: str, path: str, *, config: str = "", revision: str = "", split: str = "",
    source_ids: set[str] | None = None,
) -> Iterator[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Yield stable source identity, complete raw record, and storage provenance."""
    if source_ids is not None and source_kind not in {"codex", "claude", "claude_segments", "opencode"}:
        raise ValueError("source ID selection is supported only for complete local episodes")
    if source_kind in {"codex", "claude", "claude_segments"}:
        for file in source_files(Path(path)):
            if source_ids is not None and str(file.resolve()) not in source_ids:
                continue
            events = list(_jsonl(file))
            if source_kind == "codex":
                raw = {"codex_events": [event for _, event in events]}
            else:
                raw = {"events": [{"line": line, "row": event} for line, event in events]}
            yield str(file.resolve()), raw, {"path": str(file.resolve()), "line_start": 1,
                                           "line_end": events[-1][0] if events else 0}
        return

    if source_kind in {"pool", "jsonl"}:
        for file in source_files(Path(path)):
            for line, row in _jsonl(file):
                yield f"{file.resolve()}:{line}", row, {"path": str(file.resolve()), "line_start": line, "line_end": line}
        return

    if source_kind == "opencode":
        # One read transaction gives consistent messages and parts while the
        # application continues writing to WAL. Never opens the DB for writes.
        uri = Path(path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            connection.execute("PRAGMA query_only=ON")
            connection.execute("BEGIN")
            session_cursor = connection.execute("SELECT * FROM session ORDER BY id")
            session_columns = [column[0] for column in session_cursor.description]
            for session_row in session_cursor:
                session = dict(zip(session_columns, session_row))
                session_id = session["id"]
                if source_ids is not None and session_id not in source_ids:
                    continue
                entries = []
                for message_id, message_data in connection.execute(
                    "SELECT id, data FROM message WHERE session_id = ? ORDER BY time_created, id", (session_id,)
                ):
                    parts = []
                    for part_id, part_data in connection.execute(
                        "SELECT id, data FROM part WHERE message_id = ? ORDER BY rowid", (message_id,)
                    ):
                        part = json.loads(part_data)
                        # Storage ID is retained separately, never overwrites
                        # an ID carried inside the source payload.
                        parts.append({"storage_id": part_id, "data": part})
                    entries.append({"storage_id": message_id, "message": json.loads(message_data),
                                    "parts": [part["data"] for part in parts], "part_ids": [part["storage_id"] for part in parts]})
                yield session_id, {"session": session, "opencode_messages": entries}, {
                    "path": str(Path(path).resolve()), "session_id": session_id,
                    "parent_id": session.get("parent_id"),
                }
        return

    if source_kind == "hf_dataset":
        from datasets import load_dataset
        from .magpie import DEFAULT_SOURCES
        # Resolve known registry defaults without guessing a dataset's first split.
        known = next((s for s in DEFAULT_SOURCES if s.path == path and s.config == config), None)
        selected_config = config or None
        selected_split = split or (known.split if known else None) or "train"
        if config == "train" and not known:
            selected_config = None
        dataset = load_dataset(path, name=selected_config, split=selected_split,
                               revision=revision or None, streaming=True)
        for index, row in enumerate(dataset):
            yield f"{path}:{selected_config}:{selected_split}:{index}", row, {
                "repository": path, "config": selected_config, "split": selected_split,
                "revision": revision or None, "row_index": index,
            }
        return
    raise ValueError(f"unsupported source kind: {source_kind}")


def source_signature(source_kind: str, path: str) -> str:
    if source_kind == "hf_dataset":
        return content_sha256({"repository": path})
    files = source_files(Path(path))
    if source_kind == "opencode":
        wal = Path(path + "-wal")
        if wal.exists():
            files.append(wal)
    entries = []
    for file in files:
        stat = file.stat()
        entries.append((str(file.resolve()), stat.st_size, stat.st_mtime_ns))
    return content_sha256(entries)


def normalization_request(source_kind: str, path: str, *, config: str = "", revision: str = "",
                          split: str = "", limit: int | None = None, source: str = "",
                          source_ids: set[str] | None = None) -> dict[str, Any]:
    return {
        "kind": source_kind, "path": path, "source": source or source_kind,
        "config": config, "revision": revision, "split": split, "limit": limit,
        "source_ids": sorted(source_ids) if source_ids is not None else None,
        "source_signature": source_signature(source_kind, path),
        "normalizer": normalizer_fingerprint(),
        "adapter": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_is_current(output: Path, request: dict[str, Any]) -> bool:
    try:
        manifest = json.loads(output.with_suffix(output.suffix + ".manifest.json").read_text())
        if manifest["request"] != request or not manifest["source_unchanged"]:
            return False
        if request["kind"] == "hf_dataset" and not request["revision"]:
            return False
        return output.is_file() and manifest["output_sha256"] == _file_sha256(output)
    except (OSError, ValueError, KeyError):
        return False


def normalize_source(
    source_kind: str, path: str, output: Path, *, config: str = "", revision: str = "",
    split: str = "", limit: int | None = None, source: str = "", source_ids: set[str] | None = None,
) -> dict[str, Any]:
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if source_kind != "hf_dataset":
        origin, destination = Path(path).resolve(), output.resolve()
        if origin == destination or (origin.is_dir() and destination.is_relative_to(origin)):
            raise ValueError("normalization output must be outside the source file or source tree")
    request = normalization_request(source_kind, path, config=config, revision=revision,
                                    split=split, limit=limit, source=source, source_ids=source_ids)
    output.parent.mkdir(parents=True, exist_ok=True)
    statuses: Counter[str] = Counter()
    issues: Counter[str] = Counter()
    episode_issues: Counter[str] = Counter()
    decisions = proposed = 0
    deferred = 0
    count = 0
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
            temp_path = Path(stream.name)
            selected_ids = set()
            for source_id, raw, provenance in iter_source_records(source_kind, path, config=config, revision=revision, split=split, source_ids=source_ids):
                record = normalize_record(raw, source=source or source_kind, source_kind=source_kind,
                                          source_id=source_id, provenance=provenance)
                stream.write(canonical_json(record) + "\n")
                count += 1
                if source_ids is not None:
                    selected_ids.add(source_id)
                audit = record["normalization"]
                statuses[audit["status"]] += 1
                issues.update(issue["kind"] for issue in audit["issues"])
                deferred += audit["deferred_tool_calls"]
                proposed += audit["proposed_tool_calls"]
                decisions += len(record["decision_windows"])
                episode_issues.update(issue["kind"] for issue in record["episode"]["issues"])
                if limit is not None and count >= limit:
                    break
            if source_ids is not None and limit is None and selected_ids != source_ids:
                raise ValueError(f"{len(source_ids - selected_ids)} requested source identities were not found")
        manifest = {
            "request": request, "rows": count, "statuses": dict(statuses), "issues": dict(issues),
            "deferred_tool_calls": deferred, "output_sha256": _file_sha256(temp_path),
            "proposed_tool_calls": proposed, "decisions": decisions, "episode_issues": dict(episode_issues),
            "source_unchanged": source_signature(source_kind, path) == request["source_signature"],
        }
        temp_path.replace(output)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
            temp_path = Path(stream.name)
            stream.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        temp_path.replace(output.with_suffix(output.suffix + ".manifest.json"))
        return manifest
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_kind", choices=SOURCE_KINDS)
    parser.add_argument("path")
    parser.add_argument("output", type=Path)
    parser.add_argument("config", nargs="?", default="")
    parser.add_argument("revision", nargs="?", default="")
    parser.add_argument("--split", default="")
    parser.add_argument("--source", default="")
    parser.add_argument("--limit", type=int, help="explicit smoke-test cap; default processes every record")
    parser.add_argument("--source-ids", type=Path, help="JSON list of complete local episode identities to select before loading")
    args = parser.parse_args()
    selected = json.loads(args.source_ids.read_text()) if args.source_ids else None
    if selected is not None and (not isinstance(selected, list) or any(not isinstance(item, str) for item in selected)):
        parser.error("--source-ids must contain a JSON list of strings")
    manifest = normalize_source(args.source_kind, args.path, args.output, config=args.config,
                                revision=args.revision, split=args.split, limit=args.limit, source=args.source,
                                source_ids=set(selected) if selected is not None else None)
    print(json.dumps({k: manifest[k] for k in ("rows", "statuses", "issues", "deferred_tool_calls", "source_unchanged")}))


if __name__ == "__main__":
    main()
