"""Exact source capture and bounded retrieval, without training claims."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest

from stratum.data import source_store as module
from stratum.data.source_store import BudgetExceeded, SourceStore, build_store


def event(typ, **fields):
    return {"type": "response_item", "payload": {"type": typ, **fields}}


def write(path, rows):
    path.write_bytes(b"".join(json.dumps(row, ensure_ascii=False).encode() + b"\n" for row in rows))


def capture(tmp_path, rows, *, kind="codex", parse_bytes=1024 * 1024):
    source = tmp_path / "original.jsonl"
    write(source, rows)
    destination = tmp_path / "store"
    report = build_store(kind, [source], destination, parse_bytes=parse_bytes)
    return source, destination, report


def test_streamed_snapshot_keeps_raw_bytes_blank_lines_and_missing_final_newline(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "CHUNK_BYTES", 7)
    source = tmp_path / "source.jsonl"
    data = b' \r\n{"type":"x", "value":"caf\xc3\xa9"}\r\n\n{malformed}\n\xff\n[1,2]\n{"final":true}'
    source.write_bytes(data)
    dest = tmp_path / "store"
    report = build_store("codex", [source], dest, parse_bytes=128)
    summary = report["sources"][0]
    assert (dest / "source-000001.jsonl").read_bytes() == data
    assert summary["sha256"] == hashlib.sha256(data).hexdigest()
    assert summary["bytes"] == len(data)
    assert summary["lines"] == 7
    assert summary["records"] == 5
    assert summary["index_counts"]["invalid_json"] == 2
    assert summary["index_counts"]["non_object"] == 1
    with closing(SourceStore(dest)) as store:
        records = store.read_records(1, 0, 5, max_bytes=512)
        assert [record["line"] for record, _ in records] == [2, 4, 5, 6, 7]
        for record, raw in records:
            assert data[record["offset"]:record["offset"] + record["bytes"]] == raw
        assert store.verify(1)["sha256"] == summary["sha256"]


def test_oversized_line_retained_but_never_parsed_and_budget_precedes_io(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "CHUNK_BYTES", 11)
    rows = [event("function_call", call_id="huge", name="large", arguments="x" * 8192),
            event("function_call", call_id="small", name="Read", arguments="{}")]
    source, dest, report = capture(tmp_path, rows, parse_bytes=256)
    assert report["sources"][0]["index_counts"]["oversized"] == 1
    with closing(SourceStore(dest)) as store:
        # If preflight tries opening the payload, the missing snapshot would
        # raise FileNotFoundError instead of the required budget refusal.
        snapshot = dest / "source-000001.jsonl"
        moved = dest / "saved"
        snapshot.rename(moved)
        with pytest.raises(BudgetExceeded):
            store.read_records(1, 0, 1, max_bytes=100)
        with pytest.raises(BudgetExceeded):
            store.complete_record(1, max_bytes=100)
        moved.rename(snapshot)
        packet = store.inspect_call(1, "small", context_records=0)
        assert len(packet["records"]) == 1
        assert packet["unindexed_record_counts"] == {"oversized": 1}
        assert packet["link_status"] == "unresolved"
        assert snapshot.read_bytes() == source.read_bytes()


def test_call_lookup_uses_source_native_payloads_and_marks_partial_context(tmp_path):
    rows = [{"type": "session_meta", "payload": {"id": "s"}},
            event("function_call", call_id="a", name="Read", arguments='{"path":"你好"}'),
            event("function_call_output", call_id="a", output="  exact\n"),
            event("message", role="assistant", content=[{"type": "output_text", "text": "done"}])]
    _, dest, _ = capture(tmp_path, rows)
    with closing(SourceStore(dest)) as store:
        packet = store.inspect_call(1, "a", context_records=1)
        assert [record["payload"] for record in packet["records"]] == rows[:3]
        assert packet["link_status"] == "unique_indexed_storage_order"
        assert packet["context_completeness"] == "partial"
        assert packet["training_ready"] is False
        assert packet["matches"][0]["pointer"] == "/payload"
        with pytest.raises(BudgetExceeded):
            store.inspect_call(1, "a", max_bytes=1)


@pytest.mark.parametrize("rows", [
    [event("function_call", call_id="a"), event("function_call", call_id="a"), event("function_call_output", call_id="a")],
    [event("function_call_output", call_id="a"), event("function_call", call_id="a")],
    [event("function_call", call_id="a"), event("function_call_output", call_id="a"), event("function_call_output", call_id="a")],
])
def test_duplicate_and_out_of_order_ids_do_not_resolve(tmp_path, rows):
    _, dest, _ = capture(tmp_path, rows)
    with closing(SourceStore(dest)) as store:
        assert store.inspect_call(1, "a")["link_status"] == "unresolved"


def test_claude_parallel_calls_keep_distinct_pointers_and_exact_parent_context(tmp_path):
    rows = [{"type": "assistant", "uuid": "turn", "parentUuid": "parent", "message": {
        "role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "Read", "input": {"path": "x"}},
                                          {"type": "tool_use", "id": "b", "name": "Bash", "input": {"command": "pwd"}}]}},
            {"type": "user", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": "x"},
                {"type": "tool_result", "tool_use_id": "b", "content": "/x"}]}}]
    _, dest, _ = capture(tmp_path, rows, kind="claude")
    with closing(SourceStore(dest)) as store:
        packet = store.inspect_call(1, "b")
        assert packet["matches"][0]["pointer"] == "/message/content/1"
        assert packet["records"][0]["payload"] == rows[0]
        assert packet["records"][1]["payload"] == rows[1]
        raw, provenance = store.complete_record(1)
        assert raw == {"events": [{"line": i + 1, "row": row} for i, row in enumerate(rows)]}
        assert provenance["capture_completeness"] == "complete"


def test_complete_snapshot_can_normalize_after_original_disappears(tmp_path):
    from stratum.data.normalization import normalize_record
    from stratum.data.tokenization import source_messages
    rows = [event("message", role="user", content=[{"type": "input_text", "text": "hello"}]),
            event("message", role="assistant", content=[{"type": "output_text", "text": "hi"}])]
    source, dest, _ = capture(tmp_path, rows)
    source.unlink()
    with closing(SourceStore(dest)) as store:
        raw, provenance = store.complete_record(1)
        row = normalize_record(raw, source="codex", source_kind="codex", source_id=str(source), provenance=provenance)
        messages, _ = source_messages(row)
        assert [message["content"] for message in messages] == ["hello", "hi"]
        assert row["provenance"]["snapshot_sha256"] == store.source(1)["sha256"]


def test_changed_snapshot_and_changed_index_detected(tmp_path):
    _, dest, _ = capture(tmp_path, [event("function_call", call_id="a")])
    with closing(SourceStore(dest)) as store:
        snapshot = dest / "source-000001.jsonl"
        snapshot.write_bytes(snapshot.read_bytes().replace(b'"a"', b'"b"'))
        with pytest.raises(ValueError, match="record checksum"):
            store.read_records(1, 0, 1)
        with pytest.raises(ValueError, match="snapshot checksum"):
            store.verify(1)
    with sqlite3.connect(dest / "index.sqlite") as connection:
        connection.execute("UPDATE records SET sha256='corrupt'")
    with pytest.raises(ValueError, match="index checksum"):
        SourceStore(dest)


def test_source_change_fails_without_publishing(tmp_path, monkeypatch):
    source = tmp_path / "original.jsonl"
    write(source, [{"x": 1}])
    original = module._metadata

    def change(*args):
        source.write_bytes(b'{"changed":true}\n')
        return original(*args)

    monkeypatch.setattr(module, "_metadata", change)
    with pytest.raises(RuntimeError, match="source changed"):
        build_store("codex", [source], tmp_path / "store")
    assert not (tmp_path / "store").exists()
    assert not list(tmp_path.glob(".source-store-*"))


def test_fresh_destination_required_and_ids_do_not_cross_sources(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write(a, [event("function_call", call_id="a")])
    write(b, [event("function_call_output", call_id="a")])
    dest = tmp_path / "store"
    build_store("codex", [b, a], dest)
    with pytest.raises(FileExistsError):
        build_store("codex", [a], dest)
    with closing(SourceStore(dest)) as store:
        assert store.inspect_call(1, "a")["link_status"] == "unresolved"
        with pytest.raises(KeyError):
            store.inspect_call(2, "a")
        with pytest.raises(KeyError):
            store.source(99)


def test_record_count_budget_bounds_tiny_record_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "MAX_VIEW_RECORDS", 4)
    _, dest, _ = capture(tmp_path, [{"x": i} for i in range(5)])
    with closing(SourceStore(dest)) as store:
        with pytest.raises(BudgetExceeded, match="too many records"):
            store.read_records(1, 0, 5)


def test_repeated_call_lookup_does_not_rescan_whole_session(tmp_path):
    _, dest, _ = capture(tmp_path, [event("function_call", call_id="a"),
                                   event("function_call_output", call_id="a")])
    with closing(SourceStore(dest)) as store:
        statements = []
        store.connection.set_trace_callback(statements.append)
        first = store.inspect_call(1, "a")
        second = store.inspect_call(1, "a")
        assert first == second
        assert len([sql for sql in statements if "GROUP BY parse_status" in sql]) == 1


def test_empty_source_and_non_json_whitespace_preserved(tmp_path):
    path, dest = tmp_path / "empty", tmp_path / "store"
    path.write_bytes(b"")
    build_store("codex", [path], dest)
    with closing(SourceStore(dest)) as store:
        assert store.source(1)["records"] == 0
        assert store.complete_record(1)[0] == {"codex_events": []}
    path.write_bytes(b"\v\f\n")
    build_store("codex", [path], tmp_path / "other")
    with closing(SourceStore(tmp_path / "other")) as store:
        assert store.source(1)["records"] == 1
        assert store.read_records(1, 0, 1)[0][1] == b"\v\f\n"


def test_indexed_payload_memory_does_not_grow_with_source_size(tmp_path, monkeypatch):
    # This assertion measures live traced Python allocations. A regression to
    # readline()/list(events) would retain the 8 MiB line despite the 1 KiB cap.
    import tracemalloc
    monkeypatch.setattr(module, "CHUNK_BYTES", 16384)
    path = tmp_path / "large.jsonl"
    with path.open("wb") as stream:
        stream.write(b'{"large":"')
        for _ in range(512):
            stream.write(b"x" * 16384)
        stream.write(b'"}\n')
    tracemalloc.start()
    try:
        build_store("codex", [path], tmp_path / "store", parse_bytes=1024)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 2 * 1024 * 1024
