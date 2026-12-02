"""Behavioral fidelity at the source -> Magpie -> Layer 2 boundary."""
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

import pytest

from stratum.data.magpie import (
    MagpieExample, MagpieSource, normalize_messages, tokenize_magpie_example,
    render_qwen_xml_tool_messages,
)
from stratum.data.normalization import NORMALIZATION_VERSION, normalize_record, canonical_json
from stratum.data.normalization_sources import (
    cache_is_current, iter_source_records, normalization_request, normalize_source,
)
from stratum.data.tool_translation import TOOL_NAME_MAP, translate_tool_call


def _normalize(row, **kwargs):
    return normalize_record(row, source="fixture", source_kind="jsonl", source_id="session-1", **kwargs)


def _write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize("name", ["Read", "read", "read_file"])
def test_read_aliases_quote_paths_and_preserve_ranges_for_layer_two(name):
    assert translate_tool_call(name, {"path": "-odd 'file"}).arguments == {"cmd": 'cat -- \'-odd \'"\'"\'file\''}
    args = {"file_path": "a.py", "offset": 100, "limit": 20}
    translated = translate_tool_call(name, args)
    assert translated.status == "deferred"
    assert translated.name == name
    assert translated.arguments == args


@pytest.mark.parametrize("name", ["Write", "write", "write_file", "Edit", "edit", "EditInitial"])
def test_file_mutation_never_becomes_an_empty_patch_or_loses_replace_all(name):
    args = {"file_path": "a.py", "content": "hello", "old_string": "a", "new_string": "b", "replace_all": True}
    result = translate_tool_call(name, args)
    assert result.status == "deferred"
    assert result.name == name
    assert result.arguments == args
    assert result.action_category == "write"


def test_shell_workdir_is_preserved_and_timeout_is_not_silently_dropped():
    result = translate_tool_call("Bash", {"command": "pwd", "cwd": "/project"})
    assert result.status == "translated"
    assert result.arguments == {"cmd": "pwd", "workdir": "/project"}
    args = {"command": "pwd", "workdir": "/project", "timeout": 120000}
    result = translate_tool_call("Bash", args)
    assert result.status == "deferred"
    assert result.arguments == args
    assert "timeout" in result.reason


@pytest.mark.parametrize("args", [{}, {"command": ""}, {"command": "ls", "cmd": "rm x"}, {"command": "pwd", "cwd": "/a", "workdir": "/b"}])
def test_malformed_command_does_not_become_true(args):
    result = translate_tool_call("Bash", args)
    assert result.status == "deferred"
    assert result.arguments == args


@pytest.mark.parametrize("name", sorted(TOOL_NAME_MAP))
def test_candidate_names_do_not_authorize_discarding_unrecognized_arguments(name):
    args = {"unrecognized_option": "must survive"}
    result = translate_tool_call(name, args)
    assert result.arguments == args
    assert result.status == ("native" if name == "web_search" else "deferred")


@pytest.mark.parametrize("name, category", [
    ("write_file", "write"), ("session_search", "search"), ("clarify", "communicate"),
    ("AskUserQuestion", "communicate"), ("delegate_task", "control"), ("Agent", "control"),
    ("skills_list", "control"), ("skill_view", "control"), ("skill_manage", "control"),
    ("memory", "execute"), ("ToolSearch", "search"), ("TaskCreate", "control"),
    ("TaskUpdate", "control"), ("TaskStop", "control"), ("ExitPlanMode", "control"),
    ("EnterPlanMode", "control"), ("SendUserFile", "execute"), ("Monitor", "execute"),
])
def test_contextual_actions_have_explicit_layer_two_routes(name, category):
    result = translate_tool_call(name, {"source_specific": "evidence"})
    assert result.status == "deferred"
    assert result.name == name
    assert result.action_category == category


@pytest.mark.parametrize("args", [{"todos": [{"content": "x", "status": "pending", "priority": "high"}]},
                                    {"title": "x", "transitions": [{"status": "completed"}]},
                                    {"todos": [{"content": "x", "status": "cancelled"}]}])
def test_todo_metadata_and_lifecycle_states_are_not_lost(args):
    result = translate_tool_call("todowrite", args)
    assert result.status == "deferred"
    assert result.arguments == args


def test_repeated_normalization_keeps_original_translation_evidence_and_error_result():
    messages = [
        {"role": "developer", "content": "Inspect carefully"},
        {"role": "assistant", "tool_calls": [{"id": "toolu_1", "name": "Read", "arguments": {"file_path": "a.py"}}]},
        {"role": "tool", "tool_call_id": "toolu_1", "content": "", "is_error": True, "status": "error"},
    ]
    normalized = normalize_messages(messages)
    assert normalize_messages(normalized) == normalized
    assert normalized[0]["role"] == "developer"
    assert normalized[-1] == {"role": "tool", "tool_call_id": "call_1", "content": "", "is_error": True, "status": "error"}
    audit = normalized[1]["tool_calls"][0]["translation"]
    assert audit["source_name"] == "Read"
    assert audit["source_arguments"] == {"file_path": "a.py"}
    assert audit["status"] == "translated"


def test_mcp_and_response_item_tool_calls_use_the_same_translation_policy():
    for call in (
        {"method": "tools/call", "id": "call_1", "params": {"name": "write", "arguments": {"path": "x", "content": "hello"}}},
        {"type": "function_call", "call_id": "call_1", "name": "write", "arguments": '{"path":"x","content":"hello"}'},
    ):
        normalized = normalize_messages([{"role": "assistant", "tool_calls": [call]}])
        audit = normalized[0]["tool_calls"][0]["translation"]
        assert audit["status"] == "deferred"
        assert audit["source_name"] == "write"
        assert normalized[0]["tool_calls"][0]["function"]["name"] == "write"


def test_canonical_boundary_retains_source_and_groups_across_source_labels():
    raw = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}], "extra": {"evidence": [1, 2]}}
    original = deepcopy(raw)
    record = _normalize(raw, provenance={"path": "fixture.jsonl"})
    assert record["source_record"] == original == raw
    assert record["normalization"]["version"] == NORMALIZATION_VERSION
    assert record["normalization"]["status"] == "normalized"
    assert record["normalization"]["training_ready"] is False
    assert record["provenance"]["path"] == "fixture.jsonl"
    relabeled = normalize_record(raw, source="another-label", source_kind="jsonl", source_id="session-1")
    assert relabeled["provenance"]["group_id"] == record["provenance"]["group_id"]
    record["source_record"]["extra"]["evidence"].append(3)
    assert raw == original


def test_ambiguous_call_is_available_to_layer_two_with_argument_and_position():
    raw = {"messages": [
        {"role": "assistant", "tool_calls": [{"id": "call_1", "name": "delegate_task", "arguments": {"task": "continue"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "done"},
    ]}
    record = _normalize(raw)
    audit = record["normalization"]
    assert audit["status"] == "needs_translation"
    assert audit["deferred_tool_calls"] == 1
    assert audit["translations"][0]["message_index"] == 0
    assert audit["translations"][0]["source_arguments"] == {"task": "continue"}
    assert audit["translations"][0]["action_category"] == "control"


def test_broken_pairings_are_reported_without_dropping_any_message():
    raw = {"messages": [
        {"role": "tool", "tool_call_id": "orphan", "content": ""},
        {"role": "assistant", "tool_calls": [{"id": "x", "name": "exec_command", "arguments": {"cmd": "pwd"}}]},
        {"role": "assistant", "tool_calls": [{"id": "x", "name": "exec_command", "arguments": {"cmd": "pwd"}}]},
    ]}
    record = _normalize(raw)
    assert len(record["messages"]) == 3
    assert record["normalization"]["status"] == "needs_review"
    assert {issue["kind"] for issue in record["normalization"]["issues"]} == {
        "orphan_tool_result", "duplicate_call_id", "missing_tool_result", "episode_index_requires_review"}


def test_source_schema_is_not_renamed_into_a_false_target_schema():
    record = _normalize({"response_items": [
        {"type": "message", "role": "user", "content": "Read"},
        {"type": "tool_search_output", "execution": "server", "tools": [
            {"type": "function", "name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
        ]},
        {"type": "function_call", "call_id": "x", "name": "read", "arguments": '{"path":"a.py"}'},
        {"type": "function_call_output", "call_id": "x", "output": "contents"},
    ]})
    assert record["tools"][0]["function"]["name"] == "read"
    assert "path" in record["tools"][0]["function"]["parameters"]["properties"]
    assert any(i["kind"] == "source_schema_requires_target_translation" for i in record["normalization"]["issues"])


def test_unprojected_modalities_and_unknown_roles_are_explicit():
    record = _normalize({"messages": [{"role": "mystery", "content": "evidence"},
                                      {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}}]}]})
    assert record["messages"][0]["role"] == "mystery"
    assert {i["kind"] for i in record["normalization"]["issues"]} >= {"unknown_message_role", "unprojected_source_item"}
    assert record["source_record"]["messages"][1]["content"][0]["image_url"]


def test_tool_template_rejection_cannot_silently_drop_actions():
    class RejectingTokenizer:
        def apply_chat_template(self, *args, **kwargs):
            raise ValueError("unsupported tool schema")
    example = MagpieExample(messages=[{"role": "assistant", "tool_calls": [
        {"id": "x", "type": "function", "function": {"name": "exec_command", "arguments": '{"cmd":"pwd"}'}}
    ]}, {"role": "tool", "tool_call_id": "x", "content": "/project"}])
    with pytest.raises(RuntimeError, match="refusing to strip actions"):
        tokenize_magpie_example(example, tokenizer=RejectingTokenizer(),
                               source=MagpieSource("unit", "tool", "local_jsonl", "fixture"), original_id="1", max_seq_len=None)


def test_codex_adapter_preserves_tiny_files_all_event_types_and_corrupt_lines(tmp_path):
    source = tmp_path / "sessions"
    source.mkdir()
    raw_events = [
        {"type": "session_meta", "payload": {"id": "session", "cwd": "/project"}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": "inspect"}},
        {"type": "response_item", "payload": {"type": "function_call", "call_id": "x", "name": "exec_command", "arguments": '{"cmd":"pwd"}'}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "x", "output": "/project"}},
    ]
    for index in range(3):
        _write_rows(source / f"{index}.jsonl", raw_events)
    with (source / "0.jsonl").open("a") as stream:
        stream.write("corrupt event\n")
    output = tmp_path / "normalized.jsonl"
    manifest = normalize_source("codex", str(source), output)
    assert manifest["rows"] == 3
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert records[0]["source_record"]["codex_events"][:4] == raw_events
    assert records[0]["messages"][-1]["content"] == "/project"
    assert any(i["kind"] == "source_decode_error" for i in records[0]["normalization"]["issues"])
    assert records[1]["normalization"]["issues"] == []


def test_claude_adapter_retains_thinking_error_and_full_result(tmp_path):
    source = tmp_path / "claude.jsonl"
    result = "full tool result " * 300
    _write_rows(source, [
        {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "consider the actual evidence"},
            {"type": "tool_use", "id": "toolu_1", "name": "write", "input": {"path": "x", "content": "hello"}},
        ]}},
        {"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": result, "is_error": True},
        ]}},
    ])
    output = tmp_path / "out.jsonl"
    normalize_source("claude", str(source), output)
    record = json.loads(output.read_text())
    assert "consider the actual evidence" in record["messages"][0]["content"]
    assert record["messages"][-1]["content"] == result
    assert record["messages"][-1]["is_error"] is True
    assert record["normalization"]["deferred_tool_calls"] == 1


def test_opencode_adapter_works_without_old_session_filters_and_preserves_structured_tools(tmp_path, monkeypatch):
    database = tmp_path / "opencode.db"
    with sqlite3.connect(database) as connection:
        connection.executescript('''
            CREATE TABLE session (id TEXT, title TEXT);
            CREATE TABLE message (id TEXT, session_id TEXT, time_created INTEGER, data TEXT);
            CREATE TABLE part (id TEXT, message_id TEXT, data TEXT);
        ''')
        connection.execute("INSERT INTO session VALUES ('s1', 'any agent, any token count')")
        connection.execute("INSERT INTO message VALUES ('m1', 's1', 1, ?)", (json.dumps({"role": "assistant"}),))
        for index, part in enumerate([
            {"type": "reasoning", "text": "reasoning " * 400},
            {"type": "tool", "callID": "call_1", "tool": "read", "state": {"input": {"filePath": "x", "limit": 30}, "status": "error", "error": "failure " * 400}},
        ]):
            connection.execute("INSERT INTO part VALUES (?, 'm1', ?)", (f"p{index}", json.dumps(part)))
    real_connect = sqlite3.connect
    calls = []
    def record_connection(database_uri, **kwargs):
        calls.append((database_uri, kwargs))
        return real_connect(database_uri, **kwargs)
    monkeypatch.setattr(sqlite3, "connect", record_connection)
    output = tmp_path / "out.jsonl"
    normalize_source("opencode", str(database), output)
    record = json.loads(output.read_text())
    assert calls[0][0].endswith("?mode=ro")
    assert calls[0][1]["uri"] is True
    assert "reasoning " * 300 in record["messages"][0]["content"]
    assert record["messages"][-1]["content"] == "failure " * 400
    assert record["messages"][-1]["is_error"] is True
    call = record["messages"][0]["tool_calls"][0]
    assert call["function"]["name"] == "read"
    assert json.loads(call["function"]["arguments"])["limit"] == 30
    assert record["source_record"]["opencode_messages"][0]["parts"][1]["state"]["input"]["filePath"] == "x"


def test_hf_adapter_streams_pinned_revision_and_keeps_all_columns(monkeypatch):
    calls = []
    raw = {"messages": [{"role": "user", "content": "hi"}], "provenance_extra": "retained"}
    def load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return iter([raw])
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    records = list(iter_source_records("hf_dataset", "test/repo", config="cfg", revision="pinned-sha", split="evaluation"))
    assert records[0][1] == raw
    assert calls == [(("test/repo",), {"name": "cfg", "split": "evaluation", "revision": "pinned-sha", "streaming": True})]


def test_cache_requires_code_source_request_and_output_identity(tmp_path):
    source = tmp_path / "pool.jsonl"
    _write_rows(source, [{"context": "task", "thinking": "reason", "response": "answer"}] * 2)
    output = tmp_path / "out.jsonl"
    # A large legacy output is never accepted as a current cache.
    output.write_text("old output" * 100)
    request = normalization_request("pool", str(source))
    assert not cache_is_current(output, request)
    manifest = normalize_source("pool", str(source), output)
    assert manifest["rows"] == 2
    assert cache_is_current(output, request)
    assert not cache_is_current(output, {**request, "normalizer": "old-code"})
    assert not cache_is_current(output, {**request, "limit": 1})
    output.write_text(output.read_text() + "\n")
    assert not cache_is_current(output, request)
    normalize_source("pool", str(source), output)
    _write_rows(source, [{"context": "new", "response": "answer"}])
    assert not cache_is_current(output, normalization_request("pool", str(source)))


def test_explicit_limit_and_failed_rebuild_preserve_previous_output(tmp_path, monkeypatch):
    source = tmp_path / "rows.jsonl"
    _write_rows(source, [{"query": "q", "answer": "a"}] * 3)
    output = tmp_path / "out.jsonl"
    manifest = normalize_source("jsonl", str(source), output, limit=1)
    assert manifest["rows"] == 1
    before = output.read_bytes()
    from stratum.data import normalization_sources
    def broken_source(*args, **kwargs):
        yield "first", {"query": "q", "answer": "a"}, {}
        raise ValueError("storage failure")
    monkeypatch.setattr(normalization_sources, "iter_source_records", broken_source)
    with pytest.raises(ValueError, match="storage failure"):
        normalize_source("jsonl", str(source), output)
    assert output.read_bytes() == before


def test_selected_file_identities_skip_unselected_invalid_files_and_invalidate_cache(tmp_path):
    origin = tmp_path / "origin"
    origin.mkdir()
    selected, other = origin / "selected.jsonl", origin / "unselected.jsonl"
    _write_rows(selected, [{"type": "response_item", "payload": {"type": "message", "role": "user", "content": []}}])
    other.write_bytes(b"\xff invalid utf8 would fail if loaded")
    identities = {str(selected.resolve())}
    records = list(iter_source_records("codex", str(origin), source_ids=identities))
    assert len(records) == 1 and records[0][0] == str(selected.resolve())
    output = tmp_path / "normalized.jsonl"
    manifest = normalize_source("codex", str(origin), output, source_ids=identities)
    assert manifest["rows"] == 1 and manifest["request"]["source_ids"] == sorted(identities)
    assert normalization_request("codex", str(origin), source_ids=identities) != normalization_request("codex", str(origin))
    before = output.read_bytes()
    with pytest.raises(ValueError, match="not found"):
        normalize_source("codex", str(origin), output, source_ids={"missing"})
    assert output.read_bytes() == before


def test_source_tree_cannot_be_used_as_normalization_destination(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _write_rows(source / "log.jsonl", [{"query": "q", "answer": "a"}])
    with pytest.raises(ValueError, match="outside"):
        normalize_source("codex", str(source), source / "output.jsonl")
    with pytest.raises(ValueError, match="outside"):
        normalize_source("jsonl", str(source / "log.jsonl"), source / "log.jsonl")


def test_canonical_envelope_roundtrip_reconstructs_identical_projection():
    source = {"messages": [{"role": "user", "content": "inspect"},
              {"role": "assistant", "tool_calls": [{"id": "a", "type": "function", "function": {
               "name": "Read", "arguments": {"z_last": 1, "a_first": {"z": 2, "a": 3}}}}]},
              {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "  1: exact\n"},
               {"type": "text", "text": "another\n", "metadata": {"z": 1, "a": 2}}]}]}
    first = normalize_record(source, source="fixture", source_kind="jsonl", source_id="roundtrip")
    persisted = json.loads(canonical_json(first))
    rebuilt = normalize_record(persisted["source_record"], source=persisted["source"],
                               source_kind="jsonl", source_id="roundtrip", provenance=persisted["provenance"])
    assert rebuilt == persisted
    assert first["source_record"] == source


def test_tool_argument_types_are_not_mistaken_for_source_content():
    record = _normalize({"messages": [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "one", "type": "function", "function": {
                "name": "exec_command", "arguments": json.dumps({"cmd": "ls", "metadata": {"type": "image"}}),
            }},
        ]},
        {"role": "tool", "tool_call_id": "one", "content": ""},
    ]})
    assert not record["normalization"]["issues"]
    assert record["messages"][-1]["content"] == ""


def test_wrapped_unsupported_response_items_are_explicitly_audited():
    record = _normalize({"response_items": [
        {"type": "response.output_item.done", "item": {"type": "computer_call", "id": "computer-1"}},
    ]})
    assert {"kind": "unprojected_source_item", "type": "computer_call"} in record["normalization"]["issues"]
    assert record["normalization"]["training_ready"] is False


def test_opencode_observation_precedes_subsequent_reasoning_and_action():
    record = _normalize({"opencode_messages": [{"message": {"role": "assistant"}, "parts": [
        {"type": "tool", "callID": "a", "tool": "exec_command", "state": {"input": {"cmd": "first"}, "output": "first result"}},
        {"type": "reasoning", "text": "Respond to first result"},
        {"type": "tool", "callID": "b", "tool": "exec_command", "state": {"input": {"cmd": "second"}, "output": "second result"}},
        {"type": "text", "text": "Finished"},
    ]}]})
    messages = record["messages"]
    assert [m["role"] for m in messages] == ["assistant", "tool", "assistant", "tool", "assistant"]
    assert messages[1]["content"] == "first result"
    assert "Respond to first result" in messages[2]["content"]
    assert messages[2]["tool_calls"][0]["id"] == "b"
    assert messages[3]["content"] == "second result"
    assert messages[4]["content"] == "Finished"
    # Projection order remains inspectable, but absent timing cannot establish
    # that the first result was available to the second action.
    assert record["normalization"]["issues"] == [{"kind": "episode_index_requires_review", "count": 2}]
    assert all(i["kind"] == "unresolved_tool_timing" for i in record["episode"]["issues"])


@pytest.mark.parametrize('reasoning', [
    {'text': 'Inspect the evidence before acting.'},
    {'summary': [{'type': 'summary_text', 'text': 'Inspect the evidence before acting.'}]},
    {'content': [{'type': 'reasoning_text', 'text': 'Inspect the evidence before acting.'}]},
])
def test_visible_reasoning_survives_source_canonical_and_qwen_render(reasoning):
    raw = {'response_items': [
        {'type': 'message', 'role': 'user', 'content': 'Solve it'},
        {'type': 'reasoning', **reasoning},
        {'type': 'message', 'role': 'assistant', 'content': 'Answer'},
    ]}
    record = _normalize(raw)
    assert record['source_record'] == raw
    assert record['messages'][-1]['reasoning_content'] == 'Inspect the evidence before acting.'
    rendered = render_qwen_xml_tool_messages(record['messages'])
    assert '<think>\nInspect the evidence before acting.\n</think>' in rendered
    assert rendered.index('Inspect the evidence') < rendered.index('Answer')
    assert not record['normalization']['issues']


def test_custom_namespace_survives_into_tool_identity_and_rendered_arguments():
    payload = '*** Begin Patch\n*** Add File: café.txt\n+unchanged source payload\n*** End Patch'
    raw = {'response_items': [
        {'type': 'custom_tool_call', 'namespace': 'source_runtime', 'name': 'apply_patch', 'call_id': 'a', 'input': payload},
        {'type': 'custom_tool_call_output', 'call_id': 'a', 'output': 'done'},
    ]}
    record = _normalize(raw)
    call = record['messages'][0]['tool_calls'][0]
    assert call['function']['name'] == 'source_runtime__apply_patch'
    assert json.loads(call['function']['arguments']) == {'input': payload}
    assert call['translation']['status'] == 'deferred'
    assert record['normalization']['status'] == 'needs_translation'
    rendered = render_qwen_xml_tool_messages(record['messages'])
    assert '<function=source_runtime__apply_patch>' in rendered
    assert payload in rendered
    assert '<tool_response>\ndone\n</tool_response>' in rendered
    assert record['source_record'] == raw


@pytest.mark.parametrize('output', [
    [{'type': 'text', 'text': 'caption'}, {'type': 'image', 'data': 'opaque-image-data', 'mimeType': 'image/png'}],
    [{'type': 'text', 'text': 'header'}, {'type': 'resource', 'resource': {'uri': 'file:///evidence', 'text': '  body\n', 'mimeType': 'text/plain'}}],
    [{'type': 'text', 'text': 'body', 'annotations': {'audience': ['assistant']}}],
])
def test_mixed_tool_outputs_retain_every_block_and_metadata_in_projection(output):
    raw = {'response_items': [
        {'type': 'function_call', 'name': 'exec_command', 'call_id': 'a', 'arguments': '{"cmd":"inspect"}'},
        {'type': 'function_call_output', 'call_id': 'a', 'output': output},
    ]}
    record = _normalize(raw)
    content = record['messages'][-1]['content']
    assert json.loads(content) == output
    assert content in render_qwen_xml_tool_messages(record['messages'])
    assert record['source_record'] == raw
    if any(block['type'] == 'image' for block in output):
        assert {'kind': 'unprojected_source_item', 'type': 'image'} in record['normalization']['issues']


@pytest.mark.parametrize('output', ['  indented\n\n', '', ' \t\n'])
def test_tool_observation_whitespace_survives_normalization_and_render(output):
    record = _normalize({'messages': [
        {'role': 'assistant', 'tool_calls': [{'id': 'a', 'function': {'name': 'exec_command', 'arguments': '{"cmd":"inspect"}'}}]},
        {'role': 'tool', 'tool_call_id': 'a', 'content': output},
    ]})
    assert record['messages'][-1]['content'] == output
    assert '<tool_response>\n' + output + '\n</tool_response>' in render_qwen_xml_tool_messages(record['messages'])


def test_reasoning_audit_detects_a_projection_regression(monkeypatch):
    from stratum.data import normalization
    monkeypatch.setattr(normalization, 'extract_magpie_example', lambda raw: MagpieExample(
        messages=[{'role': 'assistant', 'content': 'Answer'}], processor='broken-projection'))
    record = _normalize({'response_items': [{'type': 'reasoning', 'text': 'Evidence that disappeared'}]})
    assert record['normalization']['status'] == 'needs_review'
    assert {'kind': 'reasoning_not_projected'} in record['normalization']['issues']


@pytest.mark.parametrize('preserve', [True, False])
def test_tokenization_checks_that_template_renders_visible_reasoning(preserve):
    class TemplateTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            if kwargs['tokenize']:
                return [1, 2]
            return '\n'.join(m.get('content', '') + (m.get('reasoning_content', '') if preserve else '') for m in messages)
    example = MagpieExample(messages=[{'role': 'assistant', 'content': 'Answer', 'reasoning_content': 'Reason before answering'}])
    kwargs = dict(tokenizer=TemplateTokenizer(), source=MagpieSource('test', 'test', 'jsonl', 'fixture'), original_id='a', max_seq_len=None)
    if preserve:
        assert tokenize_magpie_example(example, **kwargs)['input_ids'] == [1, 2]
    else:
        with pytest.raises(RuntimeError, match='omitted visible reasoning'):
            tokenize_magpie_example(example, **kwargs)


def test_manual_fallback_does_not_claim_to_render_missing_tool_schemas():
    class RejectingTokenizer:
        def apply_chat_template(self, *args, **kwargs):
            raise ValueError('No user query found in messages.')
    example = MagpieExample(
        messages=[{'role': 'assistant', 'content': 'Inspect', 'tool_calls': [{'id': 'a', 'type': 'function', 'function': {'name': 'exec_command', 'arguments': '{"cmd":"pwd"}'}}]}],
        tools=[{'type': 'function', 'function': {'name': 'exec_command', 'parameters': {'type': 'object', 'properties': {'cmd': {'type': 'string'}}}}}],
    )
    with pytest.raises(RuntimeError, match='refusing to strip actions or schemas'):
        tokenize_magpie_example(example, tokenizer=RejectingTokenizer(), source=MagpieSource('test', 'test', 'jsonl', 'fixture'), original_id='a', max_seq_len=None)


def test_source_call_count_audit_catches_dropped_action_even_with_valid_prose():
    record = _normalize({'response_items': [
        {'type': 'function_call', 'call_id': 'lost', 'name': '', 'arguments': '{}'},
        {'type': 'message', 'role': 'assistant', 'content': 'Looks complete'},
    ]})
    assert record['normalization']['status'] == 'needs_review'
    assert {'kind': 'tool_projection_count_mismatch', 'component': 'calls', 'source_count': 1, 'projected_count': 0} in record['normalization']['issues']


@pytest.mark.parametrize('format_name', ['messages', 'messages_string', 'messages_json', 'codex', 'claude', 'opencode', 'otel', 'sharegpt', 'sharegpt_tool_role'])
def test_action_observation_counts_across_source_formats_and_render(format_name):
    messages = [
        {'role': 'assistant', 'tool_calls': [{'id': 'a', 'function': {'name': 'exec_command', 'arguments': '{"cmd":"inspect"}'}}]},
        {'role': 'tool', 'tool_call_id': 'a', 'content': 'observed evidence'},
    ]
    sources = {
        'messages': {'messages': messages},
        'messages_string': {'messages': json.dumps(messages)},
        'messages_json': {'messages_json': json.dumps(messages)},
        'codex': {'response_items': [
            {'type': 'function_call', 'name': 'exec_command', 'call_id': 'a', 'arguments': '{"cmd":"inspect"}'},
            {'type': 'function_call_output', 'call_id': 'a', 'output': 'observed evidence'},
        ]},
        'claude': {'events': [
            {'row': {'message': {'role': 'assistant', 'content': [{'type': 'tool_use', 'name': 'exec_command', 'id': 'a', 'input': {'cmd': 'inspect'}}]}}},
            {'row': {'message': {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'a', 'content': 'observed evidence'}]}}},
        ]},
        'opencode': {'opencode_messages': [{'message': {'role': 'assistant'}, 'parts': [
            {'type': 'tool', 'tool': 'exec_command', 'callID': 'a', 'state': {'input': {'cmd': 'inspect'}, 'output': 'observed evidence'}},
        ]}]},
        'otel': {'spans': [{'attributes': {'gen_ai.input.messages': json.dumps(messages)}}]},
        'sharegpt': {'conversations': [
            {'from': 'gpt', 'value': '<tool_call>{"name":"exec_command","arguments":{"cmd":"inspect"}}</tool_call>'},
            {'from': 'gpt', 'value': '<tool_response>observed evidence</tool_response>'},
        ]},
        'sharegpt_tool_role': {'conversations': [
            {'from': 'gpt', 'value': '<tool_call>{"name":"exec_command","arguments":{"cmd":"inspect"}}</tool_call>'},
            {'from': 'tool', 'value': '<tool_response>observed evidence</tool_response>'},
        ]},
    }
    record = _normalize(sources[format_name])
    assert record['normalization']['projection_counts'] == {'source_calls': 1, 'source_results': 1, 'projected_calls': 1, 'projected_results': 1}
    if format_name in {'messages_string', 'messages_json', 'otel', 'sharegpt', 'sharegpt_tool_role'}:
        # Legacy projection coverage does not imply source-pointer indexing.
        assert record['normalization']['issues'] == [{'kind': 'episode_index_requires_review', 'count': 1}]
        assert record['episode']['issues'][0]['kind'] == 'unsupported_episode_shape'
        assert record['normalization']['status'] == 'needs_review'
    elif format_name == 'opencode':
        assert record['episode']['issues'] == [{'kind': 'unresolved_tool_timing',
                                               'source_pointer': '/opencode_messages/0/parts/0'}]
    else:
        assert not record['normalization']['issues']
    rendered = render_qwen_xml_tool_messages(record['messages'])
    assert '<function=exec_command>' in rendered
    assert '<parameter=cmd>\ninspect\n</parameter>' in rendered
    assert '<tool_response>\nobserved evidence\n</tool_response>' in rendered


def test_actual_manual_tokenization_retains_reasoning_action_and_observation():
    class CharacterTokenizer:
        def apply_chat_template(self, *args, **kwargs):
            raise ValueError('No user query found in messages.')
        def __call__(self, text, **kwargs):
            return {'input_ids': list(text.encode('utf-8'))}
    raw = {'response_items': [
        {'type': 'reasoning', 'text': 'Think before acting'},
        {'type': 'function_call', 'name': 'exec_command', 'call_id': 'a', 'arguments': '{"cmd":"inspect"}'},
        {'type': 'function_call_output', 'call_id': 'a', 'output': '  observation\n'},
        {'type': 'reasoning', 'text': 'Think after observing'},
        {'type': 'message', 'role': 'assistant', 'content': 'Answer'},
    ]}
    record = _normalize(raw)
    row = tokenize_magpie_example(MagpieExample(messages=record['messages']), tokenizer=CharacterTokenizer(), source=MagpieSource('test', 'test', 'jsonl', 'fixture'), original_id='a', max_seq_len=None)
    decoded = bytes(row['input_ids']).decode('utf-8')
    assert decoded.index('Think before acting') < decoded.index('<function=exec_command>')
    assert decoded.index('  observation\n') < decoded.index('Think after observing') < decoded.index('Answer')
    assert row['magpie']['tool_count_dropped'] == 0


def test_manual_renderer_refuses_to_misattribute_out_of_order_results():
    messages = normalize_messages([
        {'role': 'assistant', 'tool_calls': [
            {'id': 'first', 'function': {'name': 'exec_command', 'arguments': '{"cmd":"first"}'}},
            {'id': 'second', 'function': {'name': 'exec_command', 'arguments': '{"cmd":"second"}'}},
        ]},
        {'role': 'tool', 'tool_call_id': 'second', 'content': 'second result'},
        {'role': 'tool', 'tool_call_id': 'first', 'content': 'first result'},
    ])
    with pytest.raises(ValueError, match='out-of-order'):
        render_qwen_xml_tool_messages(messages)


def test_rejected_result_only_history_is_not_silently_recast_as_user_text():
    class RejectingTokenizer:
        def apply_chat_template(self, *args, **kwargs):
            raise ValueError('tool messages unsupported')
    example = MagpieExample(messages=[{'role': 'tool', 'tool_call_id': 'missing', 'content': 'Result without its action'}])
    with pytest.raises(RuntimeError, match='refusing to strip actions or schemas'):
        tokenize_magpie_example(example, tokenizer=RejectingTokenizer(), source=MagpieSource('test', 'test', 'jsonl', 'fixture'), original_id='a', max_seq_len=None)


@pytest.mark.parametrize('raw', [
    {'codex_events': [None]},
    {'opencode_messages': [{'message': None, 'parts': [None]}]},
    {'spans': [{'attributes': None}]},
])
def test_malformed_source_structures_are_retained_and_quarantined(raw):
    record = _normalize(raw)
    assert record['source_record'] == raw
    assert record['normalization']['status'] == 'needs_review'
    assert 'source_structure_invalid' in {issue['kind'] for issue in record['normalization']['issues']}


def test_thinking_only_content_block_keeps_visible_text_without_a_tool_call():
    record = _normalize({'messages': [{'role': 'assistant', 'content': [
        {'type': 'thinking', 'thinking': 'Visible thought without an accompanying tool call'},
    ]}]})
    assert 'Visible thought without an accompanying tool call' in record['messages'][0]['content']
    assert 'Visible thought without an accompanying tool call' in render_qwen_xml_tool_messages(record['messages'])
    assert not record['normalization']['issues']


def test_source_json_key_order_does_not_change_reasoning_projection():
    raw = {'response_items': [
        {'type': 'reasoning', 'text': 'detail', 'summary': [{'text': 'summary'}], 'content': [{'text': 'full reasoning'}]},
        {'type': 'message', 'role': 'assistant', 'content': 'Answer'},
    ]}
    first = _normalize(raw)
    reordered = _normalize(json.loads(json.dumps(raw, sort_keys=True)))
    assert first == reordered
    assert first['messages'][-1]['reasoning_content'] == 'summary\nfull reasoning\ndetail'
