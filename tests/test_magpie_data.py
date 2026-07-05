from __future__ import annotations

import json
from pathlib import Path

from stratum.data.magpie import (
    DEFAULT_SOURCES,
    MAGPIE_COUNTS,
    MagpieExample,
    MagpieSource,
    build_local_source_rows,
    claude_events_to_openai_messages,
    extract_text,
    extract_magpie_example,
    iter_claude_trace_texts,
    normalize_tools,
    normalize_messages,
    render_raw_fable_pool_row,
    should_skip_hf_row,
    split_tokenized_row,
    summarize_labels_file,
    tokenize_magpie_example,
    write_jsonl,
)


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
    assert example.messages == [
        {"role": "user", "content": "fix the parser"},
        {
            "role": "assistant",
            "content": "reading",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "Read", "arguments": '{"file_path": "parser.py"}'},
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
    assert example.messages == [
        {"role": "user", "content": "inspect parser.py"},
        {
            "role": "assistant",
            "content": "I will read it.",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "Read", "arguments": '{"file_path": "parser.py"}'},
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
    assert example.messages == [
        {"role": "user", "content": "fix issue"},
        {
            "role": "assistant",
            "content": "reading",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "Read", "arguments": '{"file_path": "src/app.py"}'},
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

    assert messages == [
        {
            "role": "assistant",
            "content": "reading",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "Read", "arguments": '{"file_path": "a.py"}'},
                }
            ],
        }
    ]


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

    assert messages == [
        {
            "role": "assistant",
            "content": "Reading.",
            "tool_calls": [
                {
                    "id": "toolu_3",
                    "type": "function",
                    "function": {"name": "Read", "arguments": '{"file_path": "b.cpp"}'},
                }
            ],
        },
        {"role": "tool", "content": "ok", "tool_call_id": "toolu_3"},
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

    assert messages == [
        {"role": "user", "content": "inspect the file"},
        {
            "role": "assistant",
            "content": "Reading now.",
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {"name": "Read", "arguments": '{"file_path": "a.cpp"}'},
                }
            ],
        },
        {"role": "tool", "content": "contents", "tool_call_id": "toolu_1"},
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
