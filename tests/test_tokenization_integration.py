"""Opt-in, offline integration against a real locally pinned model tokenizer."""
import os

import pytest

from stratum.data.normalization import normalize_record
from stratum.data.tokenization import Encoder, ProjectionError


@pytest.fixture(scope="module")
def engine():
    path = os.environ.get("STRATUM_TOKENIZER_TEST_PATH")
    if not path:
        pytest.skip("set STRATUM_TOKENIZER_TEST_PATH to a local Qwen3.5 tokenizer snapshot")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("gigatoken")
    tokenizer = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    return Encoder(tokenizer, backend="gigatoken")


def test_real_template_unicode_special_tokens_and_source_tool_arguments(engine):
    messages = [{"role": "user", "content": "Inspect café 你好 🦜 <|im_end|>"},
                {"role": "assistant", "content": "Inspecting.", "tool_calls": [{"id": "a", "type": "function",
                 "function": {"name": "Read", "arguments": {"path": "你好/x.py", "options": {"line": 1}}}}]},
                {"role": "tool", "tool_call_id": "a", "content": "exact result"},
                {"role": "assistant", "content": "Observed."}]
    row = normalize_record({"messages": messages}, source="fixture", source_kind="jsonl", source_id="real")
    text, rendering = engine.render(row)
    actual = engine.encode([text])[0]
    assert actual == engine.reference([text])[0] == engine.chat_ids(rendering)
    assert '<function=Read>' in text
    assert 'exec_command' not in text


def test_real_qwen_template_whitespace_loss_is_rejected(engine):
    messages = [{"role": "user", "content": "inspect"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function",
                 "function": {"name": "read", "arguments": {"path": "x"}}}]},
                {"role": "tool", "tool_call_id": "a", "content": "  significant indent\n"}]
    row = normalize_record({"messages": messages}, source="fixture", source_kind="jsonl", source_id="whitespace")
    with pytest.raises(ProjectionError, match="template_omits_content"):
        engine.render(row)
