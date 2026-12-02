"""Publication, provenance and model-format checks without model downloads."""
import hashlib
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest

from stratum.data.normalization import normalize_record
from stratum.data.tokenization import Encoder, ProjectionError, source_messages, tokenize_file, _qwen_xml_call_present


class Tokenizer:
    is_fast = True
    chat_template = "fixture-template-v1"
    special_tokens_map = {"eos_token": "<eos>"}
    all_special_tokens = ["<eos>"]
    backend_tokenizer = SimpleNamespace(to_str=lambda: "fixture-vocabulary-v1")

    def __init__(self):
        self.calls = 0
        self.chat_calls = 0
        self.mismatch = False
        self.fail_after = None

    def __call__(self, texts, **kwargs):
        assert kwargs == dict(add_special_tokens=False, truncation=False, padding=False)
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("interrupted")
        return {"input_ids": [[ord(c) for c in text] for text in texts]}

    def apply_chat_template(self, conversation, *, tokenize, tools, add_generation_prompt, **kwargs):
        assert not add_generation_prompt
        text = "".join(json.dumps(message, ensure_ascii=False) for message in conversation)
        if tools:
            text += json.dumps(tools, ensure_ascii=False)
        if tokenize:
            self.chat_calls += 1
            return [ord(c) for c in text] + ([999] if self.mismatch else [])
        return text


def row(identifier="a", text="你好 🦜 café"):
    return normalize_record({"messages": [{"role": "user", "content": text},
                                          {"role": "assistant", "content": "response"}]},
                            source="fixture", source_kind="jsonl", source_id=identifier)


def write_rows(path, rows):
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows))


def test_stream_and_resume_preserves_lineage_without_creating_training_targets(tmp_path):
    source, output, cache = [tmp_path / name for name in ("source.jsonl", "out.jsonl", "cache.db")]
    rows = [row("a"), row("b", "other")]
    write_rows(source, rows)
    tokenizer = Tokenizer()
    encoder = Encoder(tokenizer)
    first = tokenize_file(source, output, encoder, cache=cache, batch_size=1)
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert first["counts"]["rows_written"] == first["counts"]["parity_checked_now"] == 2
    assert first["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert first["output_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    for actual, original in zip(records, rows):
        assert actual["provenance"] == original["provenance"]
        assert actual["labels"] == [-100] * len(actual["input_ids"])
        assert not actual["tokenization"]["training_ready"]
        assert actual["tokenization"]["parity_verified"]
        assert not actual["tokenization"]["tool_schema_captured"]
    before = output.read_bytes()
    tokenizer.calls = tokenizer.chat_calls = 0
    second = tokenize_file(source, output, encoder, cache=cache)
    assert second["counts"]["cache_hits"] == 2
    assert tokenizer.calls == tokenizer.chat_calls == 0
    assert output.read_bytes() == before


def test_interrupted_batches_resume_and_parity_failure_preserves_existing_output(tmp_path):
    source, output, cache = [tmp_path / name for name in ("source", "output", "cache")]
    write_rows(source, [row("a"), row("b", "different")])
    output.write_text("previous valid output\n")
    tokenizer = Tokenizer()
    tokenizer.fail_after = 1
    encoder = Encoder(tokenizer)
    with pytest.raises(RuntimeError, match="interrupted"):
        tokenize_file(source, output, encoder, cache=cache, batch_size=1)
    assert output.read_text() == "previous valid output\n"
    tokenizer.fail_after = None
    tokenizer.mismatch = True
    with pytest.raises(RuntimeError, match="parity mismatch"):
        tokenize_file(source, output, encoder, cache=cache, batch_size=1)
    assert output.read_text() == "previous valid output\n"
    tokenizer.mismatch = False
    report = tokenize_file(source, output, encoder, cache=cache, batch_size=1)
    assert report["counts"]["cache_hits"] == 1
    assert report["counts"]["rows_written"] == 2


def test_rejects_stale_tampered_and_overlong_rows_without_truncation(tmp_path):
    source, output, cache = [tmp_path / name for name in ("source", "output", "cache")]
    stale, tampered, changed, long = row("a"), row("b"), row("c"), row("d", "x" * 1000)
    stale["normalization"]["version"] = "old"
    tampered["messages"][0]["content"] = "invented"
    changed["source_record"]["messages"][0]["content"] = "changed"
    write_rows(source, [stale, tampered, changed, long, row("valid")])
    report = tokenize_file(source, output, Encoder(Tokenizer()), cache=cache, max_length=200)
    assert report["rejections"] == {"stale_normalization": 1, "projection_mismatch": 1,
                                    "source_hash_mismatch": 1, "over_length": 1}
    assert report["counts"]["rows_written"] == 1
    assert len(output.with_suffix(".rejected.jsonl").read_text().splitlines()) == 4


def test_corrupt_cache_fails_and_vocabulary_changes_invalidate_cache(tmp_path):
    source, output, cache = [tmp_path / name for name in ("source", "output", "cache")]
    write_rows(source, [row()])
    tokenizer = Tokenizer()
    tokenize_file(source, output, Encoder(tokenizer), cache=cache)
    with sqlite3.connect(cache) as connection:
        connection.execute("UPDATE token_cache SET ids='[7]'")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        tokenize_file(source, output, Encoder(tokenizer), cache=cache)
    tokenizer.backend_tokenizer = SimpleNamespace(to_str=lambda: "different-vocabulary")
    report = tokenize_file(source, output, Encoder(tokenizer), cache=cache)
    assert report["counts"].get("cache_hits", 0) == 0


def test_full_verification_upgrades_sampled_cache_entries(tmp_path):
    source, output, cache = [tmp_path / name for name in ("source", "output", "cache")]
    write_rows(source, [row(str(i), str(i)) for i in range(5)])
    tokenizer = Tokenizer()
    encoder = Encoder(tokenizer)
    first = tokenize_file(source, output, encoder, cache=cache, verify_every=10**20)
    assert first["counts"]["rows_parity_verified"] == 1
    second = tokenize_file(source, output, encoder, cache=cache)
    assert second["counts"]["rows_parity_verified"] == 5
    assert second["counts"]["parity_checked_now"] == 4


def test_tool_arguments_remain_source_native_and_missing_schemas_are_not_invented():
    original = {"messages": [{"role": "user", "content": "read x"},
                 {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function",
                  "function": {"name": "Read", "arguments": '{"path":"x"}'}}]},
                 {"role": "tool", "tool_call_id": "a", "content": "  1: original"}]}
    normalized = normalize_record(original, source="fixture", source_kind="jsonl", source_id="a")
    messages, tools = source_messages(normalized)
    assert tools is None
    assert messages[1]["tool_calls"][0]["function"] == {"name": "Read", "arguments": {"path": "x"}}
    assert messages[2]["content"] == "  1: original"
    assert "translation" not in messages[1]["tool_calls"][0]
    text, _ = Encoder(Tokenizer()).render(normalized)
    assert '"Read"' in text


def test_template_omissions_are_quarantined_and_reserved_args_rejected():
    class Omits(Tokenizer):
        def apply_chat_template(self, *args, **kwargs):
            return "unrelated template text"
    with pytest.raises(ProjectionError, match="template_omits_content"):
        Encoder(Omits()).render(row())
    with pytest.raises(ValueError, match="Reserved"):
        Encoder(Tokenizer(), template_kwargs={"add_generation_prompt": True})


@pytest.mark.parametrize("kwargs", [{"max_length": 0}, {"batch_size": 0}, {"verify_every": 0}])
def test_invalid_options_fail_before_creating_artifacts(tmp_path, kwargs):
    with pytest.raises(ValueError):
        tokenize_file(tmp_path / "missing", tmp_path / "out", Encoder(Tokenizer()),
                      cache=tmp_path / "cache", **kwargs)


def test_input_output_alias_is_refused(tmp_path):
    path = tmp_path / "source"
    write_rows(path, [row()])
    with pytest.raises(ValueError, match="distinct"):
        tokenize_file(path, path, Encoder(Tokenizer()), cache=tmp_path / "cache")


def test_qwen_xml_checks_arguments_without_reformatting_observations():
    function = {"name": "read", "arguments": {"path": "你好\nx", "options": {"n": 1}, "flag": True}}
    text = '<tool_call>\n<function=read>\n<parameter=path>\n你好\nx\n</parameter>\n<parameter=options>\n{"n": 1}\n</parameter>\n<parameter=flag>\nTrue\n</parameter>\n</function>\n</tool_call>'
    assert _qwen_xml_call_present(text, function)
    assert not _qwen_xml_call_present(text.replace('"n": 1', '"n": 2'), function)
    assert not _qwen_xml_call_present(text.replace('<function=read>', '<function=write>'), function)
