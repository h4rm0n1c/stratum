"""Byte-preserving, bounded-memory JSONL snapshots and evidence lookup.

This index is a locator, not an episode normalizer or semantic judge. Oversized,
malformed and unknown records remain in the snapshot. Only bounded JSON objects
are decoded for metadata; those omissions are counted, never silently dropped.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

VERSION = "magpie-source-store-v1"
CHUNK_BYTES = 1024 * 1024
MAX_VIEW_RECORDS = 4096
SCHEMA = """
CREATE TABLE sources (
 id INTEGER PRIMARY KEY, kind TEXT, original_path TEXT UNIQUE, snapshot TEXT,
 bytes INTEGER, sha256 TEXT, records INTEGER, lines INTEGER);
CREATE TABLE records (
 id INTEGER PRIMARY KEY, source_id INTEGER, ordinal INTEGER, line INTEGER,
 offset INTEGER, bytes INTEGER, sha256 TEXT, parse_status TEXT,
 event_type TEXT, role TEXT, UNIQUE(source_id, ordinal));
CREATE TABLE interactions (
 record_id INTEGER, pointer TEXT, kind TEXT, call_id TEXT, name TEXT);
CREATE INDEX interaction_call ON interactions(call_id, kind);
CREATE INDEX record_source ON records(source_id, ordinal);
"""


class BudgetExceeded(ValueError):
    """The requested evidence must be narrowed, not truncated."""


def _text(value):
    return value if isinstance(value, str) else None


def _metadata(raw: bytes, kind: str):
    """Index explicit native IDs; do not translate tools or infer decisions."""
    try:
        row = json.loads(raw)
    except (ValueError, UnicodeError, RecursionError):
        return "invalid_json", None, None, []
    if not isinstance(row, dict):
        return "non_object", None, None, []
    found = []
    if kind == "codex":
        node = row.get("payload") if row.get("type") == "response_item" else None
        role = node.get("role") if isinstance(node, dict) else None
        if isinstance(node, dict):
            typ = node.get("type")
            if typ in {"function_call", "custom_tool_call"}:
                found.append(("/payload", "tool_call", _text(node.get("call_id")), _text(node.get("name"))))
            elif typ in {"function_call_output", "custom_tool_call_output"}:
                found.append(("/payload", "tool_result", _text(node.get("call_id")), None))
    else:
        node = row.get("message")
        role = node.get("role") if isinstance(node, dict) else None
        content = node.get("content") if isinstance(node, dict) else None
        if isinstance(content, list):
            for i, block in enumerate(content):
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use":
                    found.append((f"/message/content/{i}", "tool_call", _text(block.get("id")), _text(block.get("name"))))
                elif block.get("type") == "tool_result":
                    found.append((f"/message/content/{i}", "tool_result", _text(block.get("tool_use_id")), None))
    return "indexed", _text(row.get("type")), _text(role), found


def _capture(connection, path: Path, target: Path, source_id: int, kind: str, parse_bytes: int):
    """One read pass, retaining at most one parse budget plus one I/O chunk."""
    counts = Counter()
    digest = hashlib.sha256()
    line_hash = hashlib.sha256()
    prefix = bytearray()
    line_size = offset = ordinal = 0
    physical_line = 1
    nonblank = False

    def finish():
        nonlocal prefix, line_hash, line_size, offset, ordinal, physical_line, nonblank
        if nonblank:
            if line_size > parse_bytes:
                status, typ, role, interactions = "oversized", None, None, []
            else:
                status, typ, role, interactions = _metadata(bytes(prefix), kind)
            cursor = connection.execute(
                "INSERT INTO records(source_id,ordinal,line,offset,bytes,sha256,parse_status,event_type,role) VALUES(?,?,?,?,?,?,?,?,?)",
                (source_id, ordinal, physical_line, offset, line_size, line_hash.hexdigest(), status, typ, role))
            connection.executemany("INSERT INTO interactions VALUES(?,?,?,?,?)",
                                   ((cursor.lastrowid, *item) for item in interactions))
            counts[status] += 1
            counts["tool_calls"] += sum(item[1] == "tool_call" for item in interactions)
            counts["tool_results"] += sum(item[1] == "tool_result" for item in interactions)
            ordinal += 1
        offset += line_size
        physical_line += 1
        line_size, nonblank = 0, False
        prefix = bytearray()
        line_hash = hashlib.sha256()

    with path.open("rb") as origin, target.open("xb") as snapshot:
        before = os.fstat(origin.fileno())
        while chunk := origin.read(CHUNK_BYTES):
            snapshot.write(chunk)
            digest.update(chunk)
            position = 0
            while position < len(chunk):
                newline = chunk.find(b"\n", position)
                end = newline + 1 if newline >= 0 else len(chunk)
                segment = chunk[position:end]
                line_hash.update(segment)
                line_size += len(segment)
                if len(prefix) < parse_bytes:
                    prefix.extend(segment[:parse_bytes - len(prefix)])
                nonblank = nonblank or bool(segment.strip(b" \t\r\n"))
                position = end
                if newline >= 0:
                    finish()
        if line_size:
            finish()
        snapshot.flush()
        os.fsync(snapshot.fileno())
        after = os.fstat(origin.fileno())
    # A moving source should be captured on a subsequent run. The bytes are
    # hashed regardless, but do not label a visibly mixed read a stable capture.
    state = lambda stat: (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if state(before) != state(after) or state(after) != state(path.stat()):
        raise RuntimeError("source changed during capture")
    connection.execute("UPDATE sources SET bytes=?,sha256=?,records=?,lines=? WHERE id=?",
                       (offset, digest.hexdigest(), ordinal, physical_line - 1, source_id))
    return {"source_id": source_id, "kind": kind, "original_path": str(path),
            "bytes": offset, "sha256": digest.hexdigest(), "records": ordinal,
            "lines": physical_line - 1, "index_counts": dict(counts)}


def build_store(kind: str, paths: list[Path], output: Path, *, parse_bytes: int = 1024 * 1024):
    if kind not in {"codex", "claude"}:
        raise ValueError("source store currently supports Codex and Claude JSONL")
    if parse_bytes < 1 or not paths:
        raise ValueError("positive parse budget and at least one input required")
    paths = sorted({path.resolve() for path in paths})
    output = output.resolve()
    if output.exists():
        raise FileExistsError("choose a new immutable snapshot directory")
    if any(not path.is_file() for path in paths):
        raise ValueError("inputs must be files")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".source-store-", dir=output.parent))
    try:
        reports = []
        with closing(sqlite3.connect(temporary / "index.sqlite")) as connection:
            connection.executescript(SCHEMA)
            connection.execute("PRAGMA cache_size=-8192")
            for source_id, path in enumerate(paths, 1):
                snapshot = f"source-{source_id:06d}.jsonl"
                connection.execute("INSERT INTO sources(id,kind,original_path,snapshot) VALUES(?,?,?,?)",
                                   (source_id, kind, str(path), snapshot))
                reports.append(_capture(connection, path, temporary / snapshot, source_id, kind, parse_bytes))
            connection.commit()
        index_hash = _sha256(temporary / "index.sqlite")
        report = {"version": VERSION, "index_sha256": index_hash, "parse_bytes": parse_bytes,
                  "sources": reports, "training_ready": False,
                  "limits": ["Locator index; not complete semantic or causal reconstruction.",
                             "Oversized, malformed and unknown payloads remain byte-exact in snapshots.",
                             "Metadata indexes only explicit supported Codex/Claude tool structures."]}
        (temporary / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        # Fresh destination only. Refuse replacement even if it appeared while
        # building; os.rename itself also refuses a nonempty destination dir.
        if output.exists():
            raise FileExistsError(output)
        temporary.rename(output)
        return report
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


class SourceStore:
    def __init__(self, path: Path):
        self.path = path.resolve()
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        if self.manifest.get("version") != VERSION:
            raise ValueError("unsupported source store version")
        if _sha256(self.path / "index.sqlite") != self.manifest["index_sha256"]:
            raise ValueError("source index checksum mismatch")
        self.connection = sqlite3.connect((self.path / "index.sqlite").as_uri() + "?mode=ro", uri=True)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA query_only=ON")
        self._unindexed_counts = {}

    def close(self):
        self.connection.close()

    def source(self, source_id: int):
        row = self.connection.execute("SELECT * FROM sources WHERE id=?", (source_id,)).fetchone()
        if row is None:
            raise KeyError(source_id)
        return dict(row)

    def verify(self, source_id: int):
        source = self.source(source_id)
        if _sha256(self.path / source["snapshot"]) != source["sha256"]:
            raise ValueError("source snapshot checksum mismatch")
        return source

    def read_records(self, source_id: int, start: int, stop: int, *, max_bytes: int = 2 * 1024 * 1024):
        """Read a half-open ordinal range, checking budget before payload I/O."""
        source = self.source(source_id)
        if not (0 <= start <= stop <= source["records"]) or max_bytes < 1:
            raise ValueError("invalid record range or byte budget")
        total = self.connection.execute(
            "SELECT coalesce(sum(bytes),0) FROM records WHERE source_id=? AND ordinal>=? AND ordinal<?",
            (source_id, start, stop)).fetchone()[0]
        if total > max_bytes:
            raise BudgetExceeded(f"requested {total} bytes exceeds budget {max_bytes}; narrow the range")
        if stop - start > MAX_VIEW_RECORDS:
            raise BudgetExceeded("too many records for one view; narrow the range")
        rows = []
        with (self.path / source["snapshot"]).open("rb") as stream:
            for record in self.connection.execute(
                "SELECT * FROM records WHERE source_id=? AND ordinal>=? AND ordinal<? ORDER BY ordinal",
                (source_id, start, stop)):
                stream.seek(record["offset"])
                raw = stream.read(record["bytes"])
                if hashlib.sha256(raw).hexdigest() != record["sha256"]:
                    raise ValueError("source record checksum mismatch")
                rows.append((dict(record), raw))
        return rows

    def inspect_call(self, source_id: int, call_id: str, *, context_records: int = 8,
                     max_bytes: int = 2 * 1024 * 1024):
        if context_records < 0 or max_bytes < 1:
            raise ValueError("invalid context or byte budget")
        source = self.source(source_id)
        match_count = self.connection.execute(
            "SELECT count(*) FROM interactions i JOIN records r ON r.id=i.record_id "
            "WHERE r.source_id=? AND i.call_id=?", (source_id, call_id)).fetchone()[0]
        if match_count > MAX_VIEW_RECORDS or context_records >= MAX_VIEW_RECORDS:
            raise BudgetExceeded("too many call/context references for one view")
        matches = [dict(row) for row in self.connection.execute(
            "SELECT i.*,r.ordinal,r.bytes FROM interactions i JOIN records r ON r.id=i.record_id "
            "WHERE r.source_id=? AND i.call_id=? ORDER BY r.ordinal,i.pointer", (source_id, call_id))]
        calls = [row for row in matches if row["kind"] == "tool_call"]
        results = [row for row in matches if row["kind"] == "tool_result"]
        if not calls:
            raise KeyError("no indexed call with this ID; consult unindexed record counts")
        # Record-count budget also bounds Python metadata when logs have huge
        # numbers of tiny records or adversarial repeated call IDs.
        ordinals = set()
        for call in calls:
            if len(ordinals) + context_records + 1 > MAX_VIEW_RECORDS:
                raise BudgetExceeded("too many context record references for budget")
            ordinals.update(range(max(0, call["ordinal"] - context_records), call["ordinal"] + 1))
        ordinals.update(row["ordinal"] for row in results)
        if len(ordinals) > MAX_VIEW_RECORDS:
            raise BudgetExceeded("too many evidence records for one view")
        sizes = {}
        ordered = sorted(ordinals)
        for start in range(0, len(ordered), 512):
            batch = ordered[start:start + 512]
            placeholders = ",".join("?" for _ in batch)
            sizes.update(self.connection.execute(
                f"SELECT ordinal,bytes FROM records WHERE source_id=? AND ordinal IN ({placeholders})",
                (source_id, *batch)))
        if sum(sizes.values()) > max_bytes:
            raise BudgetExceeded("call evidence and nearby records exceed byte budget")
        payloads = []
        for ordinal in sorted(ordinals):
            record, raw = self.read_records(source_id, ordinal, ordinal + 1, max_bytes=max_bytes)[0]
            try:
                payload = json.loads(raw)
            except (ValueError, UnicodeError, RecursionError):
                # Raw bytes remain retrievable; do not invent a decoded record.
                payload = None
            payloads.append({"locator": record, "payload": payload})
        # The checked index is immutable. Do not rescan an entire session for
        # every inspected decision; retain a small bounded metadata cache.
        if source_id not in self._unindexed_counts:
            if len(self._unindexed_counts) >= 16:
                del self._unindexed_counts[next(iter(self._unindexed_counts))]
            self._unindexed_counts[source_id] = dict(self.connection.execute(
                "SELECT parse_status,count(*) FROM records WHERE source_id=? AND parse_status!='indexed' GROUP BY parse_status",
                (source_id,)))
        unindexed = self._unindexed_counts[source_id]
        return {"version": VERSION, "source": source, "call_id": call_id,
                "matches": matches, "records": payloads,
                "link_status": "unique_indexed_storage_order" if len(calls) == len(results) == 1 and
                calls[0]["ordinal"] < results[0]["ordinal"] and not unindexed else "unresolved",
                "unindexed_record_counts": dict(unindexed), "context_completeness": "partial",
                "purpose": "evidence_inspection", "training_ready": False,
                "limits": ["Nearby storage records are not a reconstructed actor prompt.",
                           "Storage order does not establish causality or runtime equivalence.",
                           "Unindexed records may contain additional calls/results with this ID."]}

    def complete_record(self, source_id: int, *, max_bytes: int = 8 * 1024 * 1024):
        """Bridge complete bounded captures to the existing normalizer."""
        source = self.source(source_id)
        if source["bytes"] > max_bytes:
            raise BudgetExceeded("whole source exceeds budget; inspect indexed evidence instead")
        if source["records"] > MAX_VIEW_RECORDS:
            raise BudgetExceeded("whole source exceeds record budget; inspect indexed evidence instead")
        self.verify(source_id)
        events = []
        for record, raw in self.read_records(source_id, 0, source["records"], max_bytes=max_bytes):
            try:
                row = json.loads(raw)
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
            except (ValueError, UnicodeError, RecursionError) as exc:
                row = {"type": "normalization_decode_error", "line": record["line"],
                       "raw": raw.decode("utf-8", errors="backslashreplace").rstrip("\n"), "error": str(exc)}
            events.append((record["line"], row))
        raw = ({"codex_events": [row for _, row in events]} if source["kind"] == "codex" else
               {"events": [{"line": line, "row": row} for line, row in events]})
        return raw, {"path": source["original_path"], "line_start": 1, "line_end": source["lines"],
                     "source_store": str(self.path), "snapshot_sha256": source["sha256"],
                     "capture_completeness": "complete"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("kind", choices=("codex", "claude"))
    build.add_argument("output", type=Path)
    build.add_argument("inputs", type=Path, nargs="+")
    build.add_argument("--parse-bytes", type=int, default=1024 * 1024)
    for command in ("verify", "inspect", "normalize"):
        child = sub.add_parser(command)
        child.add_argument("store", type=Path)
        child.add_argument("--source-id", type=int, default=1)
        if command == "inspect":
            child.add_argument("--call-id", required=True)
            child.add_argument("--context-records", type=int, default=8)
        if command != "verify":
            child.add_argument("--max-bytes", type=int, default=2 * 1024 * 1024)
            child.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        report = build_store(args.kind, args.inputs, args.output, parse_bytes=args.parse_bytes)
        print(json.dumps({"sources": len(report["sources"]), "bytes": sum(s["bytes"] for s in report["sources"])}))
        return
    with closing(SourceStore(args.store)) as store:
        if args.command == "verify":
            source = store.verify(args.source_id)
            print(json.dumps({"source_id": args.source_id, "sha256": source["sha256"], "verified": True}))
            return
        output = args.output.resolve()
        if output.exists() or output.is_relative_to(store.path):
            raise ValueError("choose a fresh output outside the source store")
        if output == Path(store.source(args.source_id)["original_path"]).resolve():
            raise ValueError("output must not replace the original source")
        if args.command == "inspect":
            result = store.inspect_call(args.source_id, args.call_id, context_records=args.context_records,
                                        max_bytes=args.max_bytes)
        else:
            from .normalization import normalize_record
            source = store.source(args.source_id)
            raw, provenance = store.complete_record(args.source_id, max_bytes=args.max_bytes)
            result = normalize_record(raw, source=source["kind"], source_kind=source["kind"],
                                      source_id=source["original_path"], provenance=provenance)
        output.parent.mkdir(parents=True, exist_ok=True)
        # Fresh output only; serialize before opening to avoid partial data on
        # serialization failures. No raw payloads are printed to the terminal.
        encoded = json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            # Hard linking publishes the completed file atomically and refuses
            # replacement if another process created the destination meanwhile.
            os.link(temporary, output)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        print(json.dumps({"output": str(output), "training_ready": False}))


if __name__ == "__main__":
    main()
