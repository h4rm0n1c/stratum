from __future__ import annotations

import json
from pathlib import Path

import pytest

from stratum.data.magpie import (
    DEFAULT_SOURCES,
    MAGPIE_COUNTS,
    TOOL_NAME_MAP,
    MagpieExample,
    MagpieSource,
    build_local_source_rows,
    claude_events_to_openai_messages,
    codex_response_items_to_openai_messages,
    extract_text,
    extract_magpie_example,
    iter_claude_trace_texts,
    normalize_codex_response_items,
    normalize_tools,
    normalize_messages,
    render_qwen_xml_tool_messages,
    render_raw_fable_pool_row,
    should_skip_hf_row,
    split_tokenized_row,
    summarize_labels_file,
    tokenize_magpie_example,
    validate_codex_response_items,
    validate_ornith_tool_messages,
    write_jsonl,
)


def _chat_projection(messages):
    """Compare the chat projection independently of its translation audit."""
    return [{**message, **({"tool_calls": [
        {key: value for key, value in call.items() if key != "translation"}
        for call in message["tool_calls"]
    ]} if "tool_calls" in message else {})} for message in messages]


class FakeTokenizer:
    def __init__(self):
        self.chat_template_calls = []

    def __call__(self, text: str, *, add_special_tokens: bool, truncation: bool, max_length: int | None):
        del add_special_tokens
        ids = list(range(1, max(2, min(len(text.split()) + 1, (max_length or 999999) + 1))))
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids}

    def apply_chat_template(self, messages, **kwargs):
        self.chat_template_calls.append({"messages": messages, "kwargs": kwargs})
        text = " ".join(str(message.get("content", "")) for message in messages)
        return self(text, add_special_tokens=True, truncation=kwargs.get("truncation", False), max_length=kwargs.get("max_length"))


class ToolRejectingTokenizer(FakeTokenizer):
    def apply_chat_template(self, messages, **kwargs):
        if kwargs.get("tools"):
            raise TypeError("Can only get item pairs from a mapping.")
        return super().apply_chat_template(messages, **kwargs)


def test_build_local_source_rows_from_pretokenized(tmp_path: Path):
    labels = tmp_path / "rows.labels.jsonl"
    rows = [
        {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [-100, 2, 3], "row_id": "a"},
        {"input_ids": [4, 5], "row_id": "b"},
    ]
    write_jsonl(labels, rows)
    source = MagpieSource(
        name="unit",
        bucket="curated_fable5",
        kind="local_labels",
        path=str(labels),
        count=1,
    )

    selected, report = build_local_source_rows(
        source,
        tokenizer=None,
        max_seq_len=2,
        seed=7,
        require_tokenizer_for_text=False,
    )

    assert report["raw_rows"] == 2
    assert report["selected_rows"] == 1
    assert selected[0]["source"] == "unit"
    assert selected[0]["bucket"] == "curated_fable5"
    assert selected[0]["seq_len"] == 2
    assert len(selected[0]["input_ids"]) == 2
    assert selected[0]["magpie"]["source_path"] == str(labels)


def test_build_local_source_rows_from_raw_claude_trace(tmp_path: Path):
    trace = tmp_path / "session.jsonl"
    rows = [
        {"message": {"role": "user", "content": "inspect the parser"}},
        {
            "message": {
                "role": "assistant",
                "model": "claude-fable-5",
                "content": [
                    {"type": "tool_use", "name": "Read", "input": {"file_path": "parser.cpp"}},
                    {"type": "text", "text": "The parser is table driven."},
                ],
            }
        },
    ]
    trace.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    source = MagpieSource(
        name="raw_trace",
        bucket="curated_fable5",
        kind="local_claude_trace_jsonl",
        path=str(trace),
        count=5,
    )

    selected, report = build_local_source_rows(
        source,
        tokenizer=FakeTokenizer(),
        max_seq_len=64,
        seed=7,
    )

    assert report["raw_rows"] == 1
    assert report["selected_rows"] == 1
    assert selected[0]["source"] == "raw_trace"
    assert selected[0]["bucket"] == "curated_fable5"
    assert selected[0]["labels"] == [-100] * len(selected[0]["input_ids"])
    assert selected[0]["magpie"]["claude_trace"]["assistant_turns"] == 1
    assert selected[0]["magpie"]["claude_trace"]["tool_uses"] == 1


def test_build_local_source_rows_from_raw_fable_pool_prefers_thinking_rows(tmp_path: Path):
    pool = tmp_path / "pool.jsonl"
    rows = [
        {"source": "raw_uuid", "context": "very " * 200, "response": "final answer"},
        {"source": "kelexine", "context": "ctx", "thinking": "useful thinking", "response": "answer"},
        {"source": "glint_cot", "context": "ctx duplicate", "thinking": "useful thinking", "response": "answer"},
        {"source": "kelexine", "context": "model table <synthetic>", "thinking": "meta row"},
        {"source": "within_us", "context": "later merged source", "thinking": "not part of raw authority"},
        {"source": "unknown", "context": "should not be used", "thinking": "no"},
    ]
    pool.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    source = MagpieSource(
        name="raw_pool",
        bucket="local_high_quality",
        kind="local_raw_fable_pool",
        path=str(pool),
        count=10,
    )

    selected, report = build_local_source_rows(
        source,
        tokenizer=FakeTokenizer(),
        max_seq_len=64,
        seed=7,
    )

    assert report["raw_rows"] == 2
    assert report["skipped_rows"] == 2
    assert report["filtered_rows"] == 1
    assert selected[0]["magpie"]["raw_pool"]["source"] == "kelexine"
    assert selected[0]["magpie"]["raw_pool"]["has_thinking"]


def test_render_raw_fable_pool_row_uses_optional_fields():
    text = render_raw_fable_pool_row(
        {"source": "kelexine", "context": "ctx", "thinking": "think", "response": "answer"}
    )

    assert "Source: kelexine" in text
    assert "Context:\nctx" in text
    assert "Thinking:\nthink" in text
    assert "Response:\nanswer" in text


def test_build_local_source_rows_from_voxtalk_segment_scan(tmp_path: Path):
    project = tmp_path / "voxtalk"
    project.mkdir()
    log = project / "session.jsonl"
    session = "s1"
    rows = [
        {
            "type": "user",
            "sessionId": session,
            "timestamp": "2026-07-01T00:00:00Z",
            "cwd": "/home/harri/voxtalk",
            "gitBranch": "main",
            "message": {"role": "user", "content": "context before fable run"},
        },
    ]
    for idx in range(8):
        rows.append(
            {
                "type": "assistant",
                "sessionId": session,
                "message": {
                    "role": "assistant",
                    "model": "claude-fable-5",
                    "content": [
                        {"type": "tool_use", "name": "Read", "input": {"file_path": f"file{idx}.cpp"}},
                        {"type": "text", "text": f"analysis {idx}"},
                    ],
                },
            }
        )
    rows.append(
        {
            "type": "assistant",
            "sessionId": session,
            "message": {
                "role": "assistant",
                "model": "<synthetic>",
                "content": [{"type": "text", "text": "synthetic summary"}],
            },
        }
    )
    log.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    source = MagpieSource(
        name="voxtalk",
        bucket="curated_fable5",
        kind="local_claude_segment_scan",
        path=str(project),
        count=10,
    )

    selected, report = build_local_source_rows(
        source,
        tokenizer=FakeTokenizer(),
        max_seq_len=256,
        seed=7,
    )

    assert report["raw_rows"] >= 1
    assert report["selected_rows"] >= 1
    meta = selected[0]["magpie"]["claude_segment"]
    assert meta["model_evidence_count"] == 8
    assert meta["tool_uses"] == 8
    assert "Read" in meta["tool_names"]
    assert meta["chunk"]["events"] > 0


def test_default_sources_use_raw_pool_voxtalk_and_scsi_for_local_fable_defaults():
    names = {source.name for source in DEFAULT_SOURCES}
    counts = {}
    for source in DEFAULT_SOURCES:
        counts[source.bucket] = counts.get(source.bucket, 0) + int(source.count or 0)

    assert counts == MAGPIE_COUNTS
    assert "local_raw_fable5_pool" in names
    assert "local_voxtalk_fable5_segments" in names
    assert "local_scsi_fable5_segments" in names
    assert "local_victor_worldcup_fable5" not in names
    assert "local_ayoubchlin_fable5_extra" not in names
    assert "curated_fable5_48k_quality_seed" not in names
    assert "curated_fable5_64k_prepared_fallback" not in names
    assert not any(
        source.bucket == "curated_fable5" and source.kind == "local_labels" for source in DEFAULT_SOURCES
    )


def test_local_jsonl_message_rows_use_chat_template(tmp_path: Path):
    rows_path = tmp_path / "messages.jsonl"
    rows = [
        {
            "id": "m1",
            "messages": [
                {"role": "user", "content": "inspect the allocator"},
                {
                    "role": "assistant",
                    "content": "The allocator has a fast path.",
                    "tool_calls": [{"type": "function", "function": {"name": "Read", "arguments": "{}"}}],
                },
            ],
            "tools": [{"type": "function", "function": {"name": "Read", "parameters": {}}}],
        }
    ]
    write_jsonl(rows_path, rows)
    source = MagpieSource(
        name="messages",
        bucket="agentic_software",
        kind="local_jsonl",
        path=str(rows_path),
        count=1,
    )
    tokenizer = FakeTokenizer()

    selected, report = build_local_source_rows(
        source,
        tokenizer=tokenizer,
        max_seq_len=64,
        seed=7,
    )

    assert report["selected_rows"] == 1
    assert tokenizer.chat_template_calls
    assert selected[0]["magpie"]["processor"] == "messages"
    assert selected[0]["magpie"]["render_kind"] == "chat_template"
    assert selected[0]["magpie"]["message_count"] == 2
    assert selected[0]["magpie"]["tool_count"] == 1


def test_extract_magpie_example_normalizes_query_answer_to_messages():
    example = extract_magpie_example({"query": "Q?", "answer": "A."})

    assert example.processor == "qa_pair"
    assert example.messages == [{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "A."}]


def test_extract_magpie_example_normalizes_open_swe_trajectory():
    example = extract_magpie_example(
        {
            "trajectory": [
                {"role": "user", "content": "fix the parser"},
                {
                    "role": "assistant",
                    "content": "reading",
                    "tool_calls": [{"name": "Read", "arguments": {"file_path": "parser.py"}}],
                },
            ]
        }
    )

    assert example.processor == "open_swe_trajectory"
    assert _chat_projection(example.messages) == [
        {"role": "user", "content": "fix the parser"},
        {
            "role": "assistant",
            "content": "reading",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "exec_command", "arguments": '{"cmd": "cat -- parser.py"}'},
                }
            ],
        },
    ]


def test_extract_magpie_example_keeps_generic_conversations_processor():
    example = extract_magpie_example({"conversations": [{"role": "user", "content": "plain conversation"}]})

    assert example.processor == "messages"
    assert example.messages == [{"role": "user", "content": "plain conversation"}]


def test_extract_magpie_example_normalizes_hermes_sharegpt_tool_blocks():
    example = extract_magpie_example(
        {
            "conversations": [
                {"from": "human", "value": "inspect parser.py"},
                {
                    "from": "gpt",
                    "value": 'I will read it.\n<tool_call>{"name":"Read","arguments":{"file_path":"parser.py"}}</tool_call>',
                },
                {"from": "human", "value": "<tool_response>contents</tool_response>"},
            ]
        }
    )

    assert example.processor == "hermes_sharegpt"
    assert _chat_projection(example.messages) == [
        {"role": "user", "content": "inspect parser.py"},
        {
            "role": "assistant",
            "content": "I will read it.",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "exec_command", "arguments": '{"cmd": "cat -- parser.py"}'},
                }
            ],
        },
        {"role": "tool", "content": "contents", "tool_call_id": "call_0"},
    ]


def test_extract_magpie_example_normalizes_exgentic_otel_spans():
    example = extract_magpie_example(
        {
            "spans": [
                {
                    "attributes": {
                        "gen_ai.input.messages": json.dumps([{"role": "user", "content": "run tests"}]),
                        "gen_ai.output.messages": json.dumps([{"role": "assistant", "content": "tests passed"}]),
                    }
                }
            ]
        }
    )

    assert example.processor == "exgentic_otel"
    assert example.messages == [
        {"role": "user", "content": "run tests"},
        {"role": "assistant", "content": "tests passed"},
    ]


def test_extract_magpie_example_normalizes_exgentic_otel_parts():
    example = extract_magpie_example(
        {
            "spans": [
                {
                    "attributes": {
                        "gen_ai.input.messages": json.dumps(
                            [{"role": "user", "parts": [{"type": "text", "content": "inspect benchmark"}]}]
                        )
                    }
                }
            ]
        }
    )

    assert example.processor == "exgentic_otel"
    assert example.messages == [{"role": "user", "content": "inspect benchmark"}]


def test_extract_magpie_example_normalizes_nested_exgentic_otel_attrs():
    example = extract_magpie_example(
        {
            "spans": [
                {
                    "attributes": {
                        "gen_ai": {
                            "input": {"messages": json.dumps([{"role": "user", "content": "inspect"}])},
                            "output": {"messages": [{"role": "assistant", "content": "done"}]},
                        }
                    }
                }
            ]
        }
    )

    assert example.processor == "exgentic_otel"
    assert example.messages == [
        {"role": "user", "content": "inspect"},
        {"role": "assistant", "content": "done"},
    ]


def test_extract_magpie_example_normalizes_messages_json_rows():
    example = extract_magpie_example(
        {
            "messages_json": json.dumps(
                [
                    {"role": "user", "content": "fix issue"},
                    {
                        "role": "assistant",
                        "content": "reading",
                        "tool_calls_json": json.dumps(
                            [{"name": "Read", "arguments": {"file_path": "src/app.py"}}]
                        ),
                    },
                ]
            )
        }
    )

    assert example.processor == "messages_json"
    assert _chat_projection(example.messages) == [
        {"role": "user", "content": "fix issue"},
        {
            "role": "assistant",
            "content": "reading",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "exec_command", "arguments": '{"cmd": "cat -- src/app.py"}'},
                }
            ],
        },
    ]


def test_normalize_tools_repairs_common_schema_variants():
    tools = normalize_tools(
        {
            "Read": {"description": "read a file", "input_schema": {"file_path": {"type": "string"}}},
            "Bad": "not useful",
            "bash": {
                "id": "bash",
                "description": "run a command",
                "inputSchema": {
                    "jsonSchema": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    }
                },
            },
        }
    )

    assert tools == [
        {
            "type": "function",
            "function": {
                "name": "Read",
                "description": "read a file",
                "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Bad",
                "description": "not useful",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "run a command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        },
    ]


def test_normalize_tools_parses_json_string_items():
    tools = normalize_tools(
        [
            json.dumps(
                {
                    "type": "function",
                    "function": {
                        "name": "Bash",
                        "description": "run shell",
                        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                    },
                }
            )
        ]
    )

    assert tools == [
        {
            "type": "function",
            "function": {
                "name": "Bash",
                "description": "run shell",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
            },
        }
    ]


def test_normalize_messages_repairs_tool_calls():
    messages = normalize_messages(
        [
            {
                "role": "assistant",
                "content": "reading",
                "tool_calls": [{"name": "Read", "arguments": {"file_path": "a.py"}}],
            }
        ]
    )

    assert _chat_projection(messages) == [
        {
            "role": "assistant",
            "content": "reading",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "exec_command", "arguments": '{"cmd": "cat -- a.py"}'},
                }
            ],
        }
    ]


def test_homogenize_tool_call_translates_supported_argument_shapes():
    from stratum.data.magpie import _homogenize_tool_call

    cases = [
        ("Bash", {"command": "ls -la"}, "exec_command", {"cmd": "ls -la"}),
        ("bash", {"command": "ls"}, "exec_command", {"cmd": "ls"}),
        ("ExecuteCommand", {"command": "deploy", "cwd": "/app"}, "exec_command", {"cmd": "deploy", "workdir": "/app"}),
        ("Read", {"file_path": "src/main.py"}, "exec_command", {"cmd": "cat -- src/main.py"}),
        ("read", {"path": "my file.py"}, "exec_command", {"cmd": "cat -- 'my file.py'"}),
        ("Tool", {"command": "make"}, "exec_command", {"cmd": "make"}),
        ("View", {"path": "/tmp/img.png"}, "view_image", {"path": "/tmp/img.png", "detail": "high"}),
    ]
    for name, args, target, expected in cases:
        assert _homogenize_tool_call(name, args) == (target, expected, "function")


def test_homogenize_write_preserves_overwrite_semantics_for_layer_two():
    from stratum.data.magpie import _homogenize_tool_call

    args = {"file_path": "hello.py", "content": "print('hello')"}
    for name in ("Write", "write"):
        assert _homogenize_tool_call(name, args) == (name, args, "function")


def test_homogenize_edit_preserves_context_and_replace_all_for_layer_two():
    from stratum.data.magpie import _homogenize_tool_call

    args = {"file_path": "main.py", "old_string": "foo", "new_string": "bar", "replace_all": True}
    for name in ("Edit", "edit", "EditInitial"):
        assert _homogenize_tool_call(name, args) == (name, args, "function")


def test_homogenize_unknown_tool_passes_through():
    """Unknown tool names are not mapped — pass through unchanged."""
    from stratum.data.magpie import _homogenize_tool_call

    codex_name, codex_args, type_hint = _homogenize_tool_call(
        "unknown_tool", {"some_arg": "value"}
    )
    assert codex_name == "unknown_tool"
    assert type_hint == "function"


def test_homogenize_mcp_tool_not_affected():
    """Tools with namespaces (MCP) are not in TOOL_NAME_MAP — pass through."""
    from stratum.data.magpie import _homogenize_tool_call

    codex_name, codex_args, type_hint = _homogenize_tool_call(
        "list_programs", {}
    )
    assert codex_name == "list_programs"
    assert type_hint == "function"


def test_homogenize_todowrite_retains_priority_and_position_for_layer_two():
    from stratum.data.magpie import _homogenize_tool_call

    args = {"todos": [{"content": "Write deliverable", "status": "in_progress", "priority": "high", "position": 1}]}
    assert _homogenize_tool_call("todowrite", args) == ("todowrite", args, "function")


def test_homogenize_todowrite_as_tool_call():
    """todowrite arriving as OpenAI tool_call produces update_plan."""
    from stratum.data.magpie import normalize_messages

    msgs = normalize_messages([
        {"role": "assistant", "content": "", "tool_calls": [
            {"name": "todowrite", "arguments": {"todos": [
                {"content": "Step one", "status": "completed"},
            ]}}
        ]},
    ])
    assert msgs[0]["tool_calls"][0]["function"]["name"] == "update_plan"
    args = msgs[0]["tool_calls"][0]["function"]["arguments"]
    assert '"step": "Step one"' in args
    assert '"status": "completed"' in args


def test_homogenize_todowrite_retains_lifecycle_history_for_layer_two():
    from stratum.data.magpie import _homogenize_tool_call

    args = {"task_id": 1, "title": "Clear stale comments", "transitions": [{"status": "completed", "finding": "Done"}]}
    assert _homogenize_tool_call("todowrite", args) == ("todowrite", args, "function")


def test_homogenize_todowrite_from_claude_trace():
    """todowrite arriving as Claude tool_use produces update_plan."""
    from stratum.data.magpie import claude_row_to_openai_messages

    msgs = claude_row_to_openai_messages({
        "message": {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "toolu_01", "name": "todowrite", "input": {
                    "todos": [{"content": "Do thing", "status": "in_progress"}]
                }},
            ],
        }
    })
    assert msgs[0]["tool_calls"][0]["function"]["name"] == "update_plan"
    args = json.loads(msgs[0]["tool_calls"][0]["function"]["arguments"])
    assert args["plan"][0]["step"] == "Do thing"
    assert args["plan"][0]["status"] == "in_progress"


def test_homogenize_todowrite_hermes_sharegpt():
    """todowrite arriving as Hermes tool_call produces update_plan."""
    from stratum.data.magpie import extract_magpie_example

    example = extract_magpie_example({
        "conversations": [
            {"from": "human", "value": "plan the work"},
            {"from": "gpt", "value": '<tool_call>{"name":"todowrite","arguments":{"todos":[{"content":"Investigate","status":"completed"}]}}</tool_call>'},
            {"from": "tool_result", "value": "done"},
        ]
    })
    assert example.messages[1]["tool_calls"][0]["function"]["name"] == "update_plan"
    args = json.loads(example.messages[1]["tool_calls"][0]["function"]["arguments"])
    assert args["plan"][0]["step"] == "Investigate"


def test_homogenize_todowrite_does_not_invent_an_empty_plan():
    from stratum.data.magpie import _homogenize_tool_call

    assert _homogenize_tool_call("todowrite", {}) == ("todowrite", {}, "function")


def test_homogenize_todowrite_not_in_other_tools():
    """todowrite mapping does not affect other tools."""
    from stratum.data.magpie import _homogenize_tool_call

    codex_name, _, _ = _homogenize_tool_call("exec_command", {"cmd": "ls"})
    assert codex_name == "exec_command"  # unchanged


def test_normalize_codex_response_items_preserves_strict_tool_shapes():
    items = normalize_codex_response_items(
        [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "list files"}]},
            {
                "type": "function_call",
                "call_id": "call_shell",
                "name": "shell_command",
                "arguments": '{"command":"ls","workdir":"/tmp"}',
            },
            {"type": "function_call_output", "call_id": "call_shell", "output": "ok"},
            {
                "type": "custom_tool_call",
                "call_id": "call_patch",
                "name": "apply_patch",
                "input": "*** Begin Patch\n*** End Patch\n",
                "status": "completed",
            },
            {
                "type": "custom_tool_call_output",
                "call_id": "call_patch",
                "output": '{"output":"Success. Updated files\\n","metadata":{"exit_code":0}}',
            },
        ]
    )

    assert items[1] == {
        "type": "function_call",
        "call_id": "call_shell",
        "name": "shell_command",
        "arguments": '{"command":"ls","workdir":"/tmp"}',
    }
    assert items[3]["type"] == "custom_tool_call"
    assert items[3]["input"].startswith("*** Begin Patch")
    assert validate_codex_response_items(items, require_outputs=True) == []


def test_codex_response_items_to_openai_messages_for_tokenizer_path():
    messages = codex_response_items_to_openai_messages(
        normalize_codex_response_items(
            [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "patch it"}]},
                {"type": "custom_tool_call", "call_id": "call_patch", "name": "apply_patch", "input": "patch text"},
                {"type": "custom_tool_call_output", "call_id": "call_patch", "output": "done"},
            ]
        )
    )

    assert messages == [
        {"role": "user", "content": "patch it"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_patch",
                    "type": "function",
                    "function": {"name": "apply_patch", "arguments": '{"input": "patch text"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_patch", "content": "done"},
    ]


def test_codex_custom_tool_call_renders_as_ornith_xml_parameters():
    messages = codex_response_items_to_openai_messages(
        normalize_codex_response_items(
            [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "patch it"}]},
                {"type": "custom_tool_call", "call_id": "call_patch", "name": "apply_patch", "input": "patch text"},
                {"type": "custom_tool_call_output", "call_id": "call_patch", "output": "done"},
            ]
        )
    )

    rendered = render_qwen_xml_tool_messages(messages)

    assert "<tool_call>" in rendered
    assert "<function=apply_patch>" in rendered
    assert "<parameter=input>\npatch text\n</parameter>" in rendered
    assert "<tool_response>\ndone\n</tool_response>" in rendered


def test_tool_call_normalization_translates_unsafe_names_for_ornith_xml():
    messages = normalize_messages(
        [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "bad tool/>",
                            "arguments": json.dumps({"file path": "x", "3flag": True}),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
        ]
    )
    tools = normalize_tools(
        [
            {
                "name": "bad tool/>",
                "parameters": {
                    "type": "object",
                    "properties": {"file path": {"type": "string"}, "3flag": {"type": "boolean"}},
                    "required": ["file path"],
                },
            }
        ]
    )

    assert validate_ornith_tool_messages(messages, tools) == []
    rendered = render_qwen_xml_tool_messages(messages)
    assert "<function=bad_tool>" in rendered
    assert "<parameter=file_path>\nx\n</parameter>" in rendered
    assert "<parameter=arg_1_3flag>\ntrue\n</parameter>" in rendered
    assert "bad tool/>" not in rendered

    assert tools[0]["function"]["name"] == "bad_tool"
    assert set(tools[0]["function"]["parameters"]["properties"]) == {"file_path", "arg_1_3flag"}
    assert tools[0]["function"]["parameters"]["required"] == ["file_path"]


def test_validate_codex_response_items_matches_codex_call_output_invariants():
    assert validate_codex_response_items(
        normalize_codex_response_items(
            [
                {"type": "custom_tool_call_output", "call_id": "missing", "output": "orphan"},
                {"type": "tool_search_call", "call_id": "search_1", "execution": "client", "arguments": {}},
            ]
        ),
        require_outputs=True,
    ) == [
        "items[0].custom_tool_call_output has no prior matching call_id='missing'",
        "tool_search_call call_id='search_1' is missing tool_search_output",
    ]


def test_extract_magpie_example_normalizes_codex_response_input_rows():
    example = extract_magpie_example(
        {
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "search tools"}]},
                {"type": "tool_search_call", "call_id": "search_1", "execution": "client", "arguments": {"query": "github"}},
                {
                    "type": "tool_search_output",
                    "call_id": "search_1",
                    "execution": "client",
                    "status": "completed",
                    "tools": [{"name": "mcp__codex_apps__github", "type": "namespace", "tools": []}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_gh",
                    "namespace": "mcp__codex_apps__github",
                    "name": "_fetch_issue",
                    "arguments": '{"repo":"owner/repo","issue_number":7}',
                },
                {"type": "function_call_output", "call_id": "call_gh", "output": "issue body"},
            ]
        }
    )

    assert example.processor == "codex_response_items"
    assert example.metadata is not None
    assert example.metadata["codex_response_item_errors"] == []
    assert _chat_projection(example.messages) == [
        {"role": "user", "content": "search tools"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_gh",
                    "type": "function",
                    "function": {"name": "mcp__codex_apps__github_fetch_issue", "arguments": '{"repo": "owner/repo", "issue_number": 7}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_gh", "content": "issue body"},
    ]


def test_codex_function_call_with_namespace_produces_qualified_tool_name():
    """Namespace field on function_call is propagated into the tool name."""
    messages = codex_response_items_to_openai_messages(
        normalize_codex_response_items(
            [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "decompile it"}]},
                {
                    "type": "function_call",
                    "call_id": "call_decomp",
                    "namespace": "mcp__ghidra_mcp",
                    "name": "decompile_function",
                    "arguments": '{"name":"FUN_1023c600"}',
                },
                {"type": "function_call_output", "call_id": "call_decomp", "output": "void func() {}"},
            ]
        )
    )

    assert messages[1]["tool_calls"][0]["function"]["name"] == "mcp__ghidra_mcp__decompile_function"


def test_codex_function_call_without_namespace_stays_unchanged():
    """No namespace -> tool name is used as-is."""
    messages = codex_response_items_to_openai_messages(
        normalize_codex_response_items(
            [
                {
                    "type": "function_call",
                    "call_id": "call_exec",
                    "name": "exec_command",
                    "arguments": '{"cmd":"ls"}',
                },
                {"type": "function_call_output", "call_id": "call_exec", "output": "ok"},
            ]
        )
    )
    assert messages[0]["tool_calls"][0]["function"]["name"] == "exec_command"


def test_normalize_codex_response_item_flattens_namespace_tools():
    """tool_search_output with type:namespace wrappers is flattened."""
    items = normalize_codex_response_items(
        [
            {"type": "tool_search_call", "call_id": "search_1", "execution": "client", "arguments": {}},
            {
                "type": "tool_search_output",
                "call_id": "search_1",
                "execution": "client",
                "status": "completed",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "mcp__ghidra_mcp",
                        "description": "Ghidra MCP tools",
                        "tools": [
                            {
                                "type": "function",
                                "name": "list_programs",
                                "description": "List programs",
                                "strict": False,
                                "parameters": {"type": "object", "properties": {}},
                            },
                            {
                                "type": "function",
                                "name": "decompile_function",
                                "description": "Decompile a function",
                                "strict": False,
                                "parameters": {
                                    "type": "object",
                                    "properties": {"name": {"type": "string"}},
                                    "required": ["name"],
                                },
                            },
                        ],
                    },
                    {"type": "function", "name": "native_tool", "parameters": {"type": "object", "properties": {}}},
                ],
            },
        ]
    )

    # item at index 1 is the (now flattened) tool_search_output
    assert items[1]["type"] == "tool_search_output"
    assert len(items[1]["tools"]) == 3
    assert items[1]["tools"][0]["name"] == "mcp__ghidra_mcp__list_programs"
    assert items[1]["tools"][1]["name"] == "mcp__ghidra_mcp__decompile_function"
    assert items[1]["tools"][2]["name"] == "native_tool"


def test_extract_tool_definitions_from_codex_items_collects_tool_schemas():
    """_extract_tool_definitions_from_codex_items returns normalized schemas.

    Must go through extract_magpie_example since the helper is private.
    """
    example = extract_magpie_example(
        {
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
                {"type": "tool_search_call", "call_id": "s1", "execution": "client", "arguments": {}},
                {
                    "type": "tool_search_output",
                    "call_id": "s1",
                    "execution": "client",
                    "status": "completed",
                    "tools": [
                        {
                            "type": "namespace",
                            "name": "mcp__files",
                            "tools": [
                                {
                                    "type": "function",
                                    "name": "read_file",
                                    "description": "Read a file",
                                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                                }
                            ],
                        }
                    ],
                },
            ]
        }
    )
    assert example.processor == "codex_response_items"
    assert example.tools is not None
    assert len(example.tools) == 1
    assert example.tools[0]["type"] == "function"
    assert example.tools[0]["function"]["name"] == "mcp__files__read_file"
    assert example.tools[0]["function"]["parameters"]["properties"]["path"]["type"] == "string"


def test_extract_magpie_example_codex_includes_tool_definitions():
    """extract_magpie_example populates tools from tool_search_output."""
    example = extract_magpie_example(
        {
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "search"}]},
                {"type": "tool_search_call", "call_id": "s1", "execution": "client", "arguments": {}},
                {
                    "type": "tool_search_output",
                    "call_id": "s1",
                    "execution": "client",
                    "status": "completed",
                    "tools": [
                        {
                            "type": "namespace",
                            "name": "mcp__ghidra_mcp",
                            "tools": [
                                {
                                    "type": "function",
                                    "name": "list_programs",
                                    "parameters": {"type": "object", "properties": {}},
                                }
                            ],
                        }
                    ],
                },
                {
                    "type": "function_call",
                    "call_id": "call_p1",
                    "namespace": "mcp__ghidra_mcp",
                    "name": "list_programs",
                    "arguments": "{}",
                },
                {"type": "function_call_output", "call_id": "call_p1", "output": "program list"},
            ]
        }
    )

    assert example.processor == "codex_response_items"
    assert example.tools is not None
    assert len(example.tools) == 1
    assert example.tools[0]["function"]["name"] == "mcp__ghidra_mcp__list_programs"
    # tool call name also qualified
    assert example.messages[1]["tool_calls"][0]["function"]["name"] == "mcp__ghidra_mcp__list_programs"


def test_codex_developer_role_preserved():
    """developer-role messages survive normalization and OpenAI conversion."""
    items = normalize_codex_response_items([
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "<permissions instructions>\nsandbox_mode is read-only\n</permissions instructions>"}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "list files"}]},
    ])
    assert len(items) == 2
    assert items[0]["role"] == "developer"
    assert items[1]["role"] == "user"

    msgs = codex_response_items_to_openai_messages(items)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "developer"
    assert "sandbox_mode" in msgs[0]["content"]
    assert msgs[1]["role"] == "user"


def test_codex_reasoning_merged_into_following_assistant_message():
    """Standalone reasoning items are merged as <reasoning> text into the next
    assistant / function_call message."""
    items = normalize_codex_response_items([
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "find the function"}]},
        {
            "type": "reasoning",
            "id": "reason_1",
            "summary": [{"type": "summary_text", "text": "I need to decompile the function at 0x1023c600"}],
        },
        {
            "type": "function_call",
            "call_id": "call_decomp",
            "name": "decompile_function_by_address",
            "arguments": '{"address":"0x1023c600"}',
        },
        {"type": "function_call_output", "call_id": "call_decomp", "output": "void func() {}"},
    ])
    msgs = codex_response_items_to_openai_messages(items)
    # user, assistant (with reasoning), tool
    assert len(msgs) == 3
    assert msgs[0]["role"] == "user"
    # The reasoning summary should appear in the assistant message content
    assert msgs[1]["role"] == "assistant"
    assert "<reasoning>" in msgs[1]["content"]
    assert "decompile the function" in msgs[1]["content"]
    assert "</reasoning>" in msgs[1]["content"]
    assert msgs[2]["role"] == "tool"


def test_codex_reasoning_without_following_call_is_preserved_at_turn_boundary():
    items = normalize_codex_response_items([
        {"type": "message", "role": "user", "content": "hi"},
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking..."}]},
        {"type": "message", "role": "user", "content": "bye"},
    ])
    assert codex_response_items_to_openai_messages(items) == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "reasoning_content": "thinking..."},
        {"role": "user", "content": "bye"},
    ]


def test_codex_output_status_preserved():
    """status field on function_call_output survives conversion."""
    items = normalize_codex_response_items([
        {"type": "function_call", "call_id": "call_exec", "name": "exec_command", "arguments": '{"cmd":"ls"}'},
        {"type": "function_call_output", "call_id": "call_exec", "output": "command not found", "status": "error"},
    ])
    msgs = codex_response_items_to_openai_messages(items)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "assistant"
    assert msgs[1]["role"] == "tool"
    assert msgs[1]["status"] == "error"
    assert msgs[1]["content"] == "command not found"


def test_codex_output_without_status_has_no_status_field():
    """function_call_output items without a status field should not have one added."""
    items = normalize_codex_response_items([
        {"type": "function_call", "call_id": "call_ok", "name": "exec_command", "arguments": '{"cmd":"ls"}'},
        {"type": "function_call_output", "call_id": "call_ok", "output": "file1.txt"},
    ])
    msgs = codex_response_items_to_openai_messages(items)
    assert len(msgs) == 2
    assert "status" not in msgs[1]
    assert msgs[1]["content"] == "file1.txt"


def test_normalize_messages_converts_claude_content_tool_items():
    messages = normalize_messages(
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Reading."},
                    {"type": "tool_use", "id": "toolu_3", "name": "Read", "input": {"file_path": "b.cpp"}},
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_3", "content": "ok"}],
            },
        ]
    )

    assert _chat_projection(messages) == [
        {
            "role": "assistant",
            "content": "Reading.",
            "tool_calls": [
                {
                    "id": "call_3",
                    "type": "function",
                    "function": {"name": "exec_command", "arguments": '{"cmd": "cat -- b.cpp"}'},
                }
            ],
        },
        {"role": "tool", "content": "ok", "tool_call_id": "call_3"},
    ]


def test_should_skip_failed_single_assistant_penfever_rows():
    source = MagpieSource(
        name="workplace",
        bucket="long_context_reasoning",
        kind="hf_dataset",
        path="penfever/nemotron-gym-agent-workplace-v2-qwen3.5-122b-131k-opencode-traces",
    )

    assert should_skip_hf_row(
        source,
        {"result": "0.0", "conversations": [{"role": "assistant", "content": "<think>failed</think>"}]},
    )
    assert not should_skip_hf_row(
        source,
        {"result": "1.0", "conversations": [{"role": "assistant", "content": "passed"}]},
    )
    assert not should_skip_hf_row(
        source,
        {
            "result": "0.0",
            "conversations": [
                {"role": "assistant", "content": "first"},
                {"role": "user", "content": "observation"},
            ],
        },
    )


def test_tokenize_magpie_example_drops_rejected_tool_schema_but_keeps_messages():
    source = MagpieSource(name="unit", bucket="tool_function_calling", kind="local_jsonl", path="rows.jsonl")
    example = MagpieExample(
        messages=[{"role": "user", "content": "Use the tool."}, {"role": "assistant", "content": "Done."}],
        tools=[{"type": "function", "function": {"name": "Read", "parameters": {"type": "object", "properties": {}}}}],
        processor="messages",
    )

    row = tokenize_magpie_example(
        example,
        tokenizer=ToolRejectingTokenizer(),
        source=source,
        original_id="0",
        max_seq_len=64,
        allow_lossy_tool_fallback=True,
    )

    assert row is not None
    assert row["magpie"]["render_kind"] == "chat_template"
    assert row["magpie"]["tool_count"] == 1
    assert row["magpie"]["tool_count_rendered"] == 0
    assert row["magpie"]["tool_count_dropped"] == 1
    assert "tool_template_error" in row["magpie"]


def test_split_tokenized_row_windows_long_rows_without_duplicate_tail():
    row = {
        "input_ids": list(range(7967)),
        "attention_mask": [1] * 7967,
        "labels": [-100] * 7967,
        "row_id": "long:row",
        "seq_len": 7967,
        "magpie": {"source": "unit"},
    }

    windows = split_tokenized_row(row, max_seq_len=4096, overlap_tokens=256)

    assert len(windows) == 2
    assert [window["magpie"]["window"]["start_token"] for window in windows] == [0, 3871]
    assert [window["magpie"]["window"]["end_token"] for window in windows] == [4096, 7967]
    assert all(window["seq_len"] == 4096 for window in windows)
    assert windows[0]["row_id"].endswith(":window-0000-of-0002")
    assert windows[1]["row_id"].endswith(":window-0001-of-0002")
    assert windows[1]["input_ids"][0] == 3871
    assert windows[1]["magpie"]["sequence_was_windowed"] is True


def test_summarize_labels_file_counts_magpie_metadata(tmp_path: Path):
    labels = tmp_path / "magpie.labels.jsonl"
    labels.write_text(
        "\n".join(
            [
                json.dumps({"input_ids": [1], "source": "a", "bucket": "x", "seq_len": 1}),
                json.dumps({"input_ids": [1, 2, 3], "source": "b", "magpie": {"bucket": "y"}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    summary = summarize_labels_file(labels)

    assert summary["rows"] == 2
    assert summary["seq_len_min"] == 1
    assert summary["seq_len_max"] == 3
    assert summary["counts_by_source"] == {"a": 1, "b": 1}
    assert summary["counts_by_bucket"] == {"x": 1, "y": 1}


def test_extract_text_renders_claude_candidate_events():
    row = {
        "events": [
            {"row": {"message": {"role": "assistant", "content": [{"type": "thinking"}]}}},
            {
                "row": {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "name": "Read", "input": {"file_path": "a.cpp"}},
                            {"type": "text", "text": "Found the dispatch table."},
                        ],
                    }
                }
            },
            {"row": {"message": {"role": "user", "content": [{"type": "tool_result", "content": "ok"}]}}},
        ]
    }

    text = extract_text(row)

    assert "<thinking>" in text
    assert "<tool_use name=Read>" in text
    assert "a.cpp" in text
    assert "Found the dispatch table." in text
    assert "<tool_result> ok" in text


def test_claude_events_to_openai_messages_preserves_tool_calls_and_results():
    events = [
        {"row": {"message": {"role": "user", "content": "inspect the file"}}},
        {
            "row": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Reading now."},
                        {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"file_path": "a.cpp"}},
                    ],
                }
            }
        },
        {
            "row": {
                "message": {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "contents"}],
                }
            }
        },
    ]

    messages = claude_events_to_openai_messages(events)

    assert _chat_projection(messages) == [
        {"role": "user", "content": "inspect the file"},
        {
            "role": "assistant",
            "content": "Reading now.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "exec_command", "arguments": '{"cmd": "cat -- a.cpp"}'},
                }
            ],
        },
        {"role": "tool", "content": "contents", "tool_call_id": "call_1"},
    ]


def test_extract_magpie_example_prefers_openai_messages_for_claude_events():
    example = extract_magpie_example(
        {
            "events": [
                {"row": {"message": {"role": "user", "content": "run ls"}}},
                {
                    "row": {
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "tool_use", "id": "toolu_2", "name": "Bash", "input": {"cmd": "ls"}}],
                        }
                    }
                },
            ]
        }
    )

    assert example.processor == "claude_events_openai"
    assert example.messages is not None
    assert example.messages[1]["tool_calls"][0]["type"] == "function"
    assert example.messages[1]["tool_calls"][0]["function"]["arguments"] == '{"cmd": "ls"}'


def test_iter_claude_trace_texts_preserves_context_and_skips_synthetic(tmp_path: Path):
    trace = tmp_path / "session.jsonl"
    rows = [
        {"message": {"role": "user", "content": "please inspect the repo"}},
        {
            "message": {
                "role": "assistant",
                "model": "<synthetic>",
                "content": [{"type": "text", "text": "synthetic compression"}],
            }
        },
        {
            "message": {
                "role": "assistant",
                "model": "claude-fable-5",
                "content": [
                    {"type": "thinking", "thinking": "private"},
                    {"type": "tool_use", "name": "Read", "input": {"file_path": "cwave.cpp"}},
                    {"type": "text", "text": "The parser state is in cwave.cpp."},
                ],
            }
        },
        {"message": {"role": "user", "content": [{"type": "tool_result", "content": "file contents"}]}},
    ]
    trace.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    chunks = list(iter_claude_trace_texts(trace, max_chars=10_000))

    assert len(chunks) == 1
    _, text, provenance = chunks[0]
    assert "please inspect the repo" in text
    assert "synthetic compression" not in text
    assert "<thinking>" in text
    assert "<tool_use name=Read>" in text
    assert "<tool_result> file contents" in text
    assert provenance["synthetic_rows_skipped"] == 1
    assert provenance["assistant_turns"] == 1
    assert provenance["tool_uses"] == 1
    assert provenance["tool_results"] == 1


def test_extract_text_renders_pi_squared_rows():
    row = {
        "context": "Doc A says the release happened in 2024.",
        "question": "When did the release happen?",
        "llm_generated_reasoning_traces": "The relevant evidence is in Doc A.",
        "final_answer_sql": "2024",
    }

    text = extract_text(row)

    assert "Context:\nDoc A" in text
    assert "Question:\nWhen did" in text
    assert "Reasoning:\nThe relevant evidence" in text
    assert "Answer:\n2024" in text


def test_real_fable5_session_produces_codex_shaped_output():
    """A real Fable 5 Claude session file processed through the normalizer
    produces Codex-native tool names and call_ IDs."""
    session_path = Path("/home/harri/qz-fable/real_fable/004c0d63-c96f-431d-8cf8-f78ca9367eb5.jsonl")
    if not session_path.exists():
        pytest.skip("Fable 5 session file not available on this machine")

    # Read the session file and group rows into Claude events
    events: list[dict] = []
    with open(session_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            events.append({"row": row, "line": len(events)})

    # Process through the normalizer
    messages = claude_events_to_openai_messages(events)

    # Must produce at least some messages
    assert len(messages) > 0, "normalizer produced empty output for Fable 5 session"

    # Candidate source names may remain only with an explicit Layer 2 route.
    mapped_names = set(TOOL_NAME_MAP) - {"web_search"}
    for msg in messages:
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            name = fn.get("name", "")
            if name in mapped_names:
                assert tc["translation"]["status"] == "deferred"
                assert tc["translation"]["source_name"] == name
            cid = tc.get("id", "")
            assert cid.startswith("call_") or not cid, \
                f"non-Codex call_id: {cid!r}"

    # Check tool result messages have call_ IDs
    for msg in messages:
        if msg.get("role") == "tool":
            tcid = msg.get("tool_call_id", "")
            assert tcid.startswith("call_") or not tcid, \
                f"non-Codex tool_call_id: {tcid!r}"

    # Check that at least some tool calls were mapped
    all_roles = [m["role"] for m in messages]
    assert "assistant" in all_roles, "no assistant messages"
    assert any("tool_calls" in m for m in messages if m.get("role") == "assistant"), \
        "no tool calls in output"
