"""Versioned, loss-preserving boundary for semantic dataset preparation.

The source record is authoritative. Messages are a projection for inspection and
Layer 2, not a claim that the trajectory is ready for training.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterator

from .magpie import MagpieExample, extract_magpie_example, visible_reasoning_text, _otel_attribute_value
from .episodes import build_episode, decision_windows, structural_evidence

NORMALIZATION_VERSION = "magpie-normalization-v4"


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def content_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def normalizer_fingerprint() -> str:
    """Code identity invalidates caches even before the public version changes."""
    digest = hashlib.sha256(NORMALIZATION_VERSION.encode())
    for name in ("normalization.py", "magpie.py", "tool_translation.py", "episodes.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def _source_items(row: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Walk event/content positions, never arbitrary tool arguments or schemas."""
    def items(value: Any) -> Iterator[dict[str, Any]]:
        if isinstance(value, list):
            for child in value:
                yield from items(child)
        elif isinstance(value, dict):
            yield value
            # Content blocks may nest other content blocks (tool results).
            yield from items(value.get("content"))
            yield from items(value.get("parts"))
            tool_calls = value.get("tool_calls", value.get("tool_calls_json", []))
            if isinstance(tool_calls, str):
                try:
                    tool_calls = json.loads(tool_calls)
                except ValueError:
                    yield {"type": "normalization_decode_error"}
                    tool_calls = []
            if isinstance(tool_calls, list):
                for call in tool_calls:
                    yield {"type": "normalization_source_tool_call", "call": call}
            if isinstance(value.get("function_call"), dict):
                yield {"type": "normalization_source_tool_call", "call": value["function_call"]}
            if "from" in value and isinstance(value.get("value"), str):
                for _ in re.finditer(r"<tool_call>", value["value"]):
                    yield {"type": "normalization_source_tool_call"}
                for _ in re.finditer(r"<tool_response>", value["value"]):
                    yield {"type": "tool_result"}
            if value.get("type") in {"function_call_output", "custom_tool_call_output"}:
                yield from items(value.get("output"))
            if value.get("type") == "response.output_item.done":
                yield from items(value.get("item"))

    for key in ("messages", "conversation", "conversations", "trajectory", "response_items", "items", "input"):
        value = row.get(key)
        if key in {"messages", "conversation"} and isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                yield {"type": "normalization_decode_error"}
        yield from items(value)
    if isinstance(row.get("messages_json"), str):
        try:
            yield from items(json.loads(row["messages_json"]))
        except ValueError:
            yield {"type": "normalization_decode_error"}
    for event in row.get("events", []):
        source_row = event.get("row", {})
        if source_row.get("type") == "normalization_decode_error":
            yield source_row
        yield from items(source_row.get("message"))
    for event in row.get("codex_events", []):
        if event.get("type") == "normalization_decode_error":
            yield event
        if event.get("type") == "response_item":
            payload = event.get("payload")
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except ValueError:
                    yield {"type": "normalization_decode_error"}
            yield from items(payload)
    for entry in row.get("opencode_messages", []):
        yield from items(entry.get("parts"))
    for span in row.get("spans", []):
        attributes = span.get("attributes", {})
        for key in ("gen_ai.input.messages", "gen_ai.output.messages"):
            value = _otel_attribute_value(attributes, key)
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except ValueError:
                    yield {"type": "normalization_decode_error"}
            yield from items(value)
    if row.get("type") == "normalization_decode_error":
        yield row


def _audited_source_items(row: dict[str, Any], issues: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    try:
        yield from _source_items(row)
    except (TypeError, AttributeError, KeyError) as exc:
        # Preserve malformed records for inspection instead of aborting a
        # corpus build or silently treating an interrupted audit as success.
        issues.append({"kind": "source_structure_invalid", "error_type": type(exc).__name__, "error": str(exc)})


def normalize_record(
    row: dict[str, Any], *, source: str, source_kind: str, source_id: str,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize a complete source record once, retaining evidence and issues.

    Adapters decode transport/storage only. They must not summarize tool calls,
    truncate arguments/results, manufacture messages, or select by quality.
    """
    if not isinstance(row, dict):
        raise TypeError("source record must be an object")
    # Object key order is not source semantics (string payloads remain exact).
    # Canonicalize BEFORE projection: several legacy adapters serialize nested
    # objects into message strings. Otherwise writing a canonical envelope and
    # reading it back changes those strings on reconstruction and invalidates
    # perfectly intact evidence/caches.
    raw = json.loads(canonical_json(row))
    try:
        example = extract_magpie_example(deepcopy(raw))
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        example = MagpieExample(processor="normalization_error",
                                metadata={"error_type": type(exc).__name__, "error": str(exc)})
    messages = example.messages or []
    # Legacy Magpie rendering translates calls in-place. That is an inspection
    # projection, not evidence that the translated action produced its result.
    # Restore source-native calls at this durable boundary; retain proposals
    # separately with explicit obligations that have not yet been discharged.
    proposals = []
    for message_index, message in enumerate(messages):
        for call_index, call in enumerate(message.get("tool_calls") or []):
            audit = call.get("translation")
            if not isinstance(audit, dict):
                continue
            if audit.get("status") == "translated":
                proposals.append({"message_index": message_index, "call_index": call_index,
                                  "call_id": call.get("id"), "source_name": audit["source_name"],
                                  "source_arguments": deepcopy(audit["source_arguments"]),
                                  "target": deepcopy(call["function"]), "state": "proposed",
                                  "unmet_obligations": ["target_runtime_schema", "environment_equivalence",
                                                        "action_effects", "observation_equivalence"],
                                  "training_ready": False})
            call["function"] = {
                "name": audit["source_name"],
                "arguments": (audit["source_arguments"] if isinstance(audit["source_arguments"], str)
                              else json.dumps(audit["source_arguments"], ensure_ascii=False)),
            }
    issues: list[dict[str, Any]] = []
    translations = []
    calls: dict[str, int] = {}
    outputs: set[str] = set()
    schema_names = {tool["function"]["name"] for tool in example.tools or []}
    for message_index, message in enumerate(messages):
        if message.get("role") not in {"system", "developer", "user", "assistant", "tool"}:
            issues.append({"kind": "unknown_message_role", "message_index": message_index, "role": message.get("role")})
        for call_index, call in enumerate(message.get("tool_calls") or []):
            call_id = call.get("id")
            if not call_id:
                issues.append({"kind": "missing_call_id", "message_index": message_index})
            elif call_id in calls:
                issues.append({"kind": "duplicate_call_id", "call_id": call_id})
            else:
                calls[call_id] = message_index
            audit = call.get("translation")
            if isinstance(audit, dict):
                translations.append({"message_index": message_index, "call_index": call_index,
                                     "call_id": call_id, **audit})
                if audit["status"] == "translated" and audit["source_name"] in schema_names:
                    issues.append({"kind": "source_schema_requires_target_translation", "call_id": call_id,
                                   "source_name": audit["source_name"]})
        if message.get("role") == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in calls:
                issues.append({"kind": "orphan_tool_result", "call_id": call_id, "message_index": message_index})
            if call_id in outputs:
                issues.append({"kind": "duplicate_tool_result", "call_id": call_id})
            outputs.add(call_id)
    for call_id in sorted(calls.keys() - outputs):
        issues.append({"kind": "missing_tool_result", "call_id": call_id})

    # Known non-text/response event types have evidence in source_record but no
    # complete chat projection yet. Surface that fact instead of certifying it.
    unprojected = {
        "local_shell_call", "web_search_call", "image_generation_call", "compaction",
        "context_compaction", "compaction_trigger", "image", "input_image", "image_url",
        "audio", "input_audio", "file", "redacted_thinking",
        "tool_search_call", "tool_search_output", "computer_call", "computer_call_output",
        "code_interpreter_call", "mcp_call", "mcp_list_tools", "mcp_approval_request",
    }
    projected = "\n".join(str(m.get("content", "")) + "\n" + str(m.get("reasoning_content", "")) for m in messages if m.get("role") == "assistant")
    source_calls = source_results = 0
    for obj in _audited_source_items(raw, issues):
        typ = obj.get("type")
        if not isinstance(typ, str):
            typ = ""
        if typ in {"normalization_source_tool_call", "function_call", "custom_tool_call", "tool_use", "tool_call"}:
            source_calls += 1
        tool_role = obj.get("role") == "tool" or (
            obj.get("from") == "tool" and "<tool_response>" not in str(obj.get("value", "")))
        if typ in {"function_call_output", "custom_tool_call_output", "tool_result", "tool_response"} or tool_role:
            source_results += 1
        if typ == "tool" and isinstance(obj.get("state"), dict):
            source_calls += 1
            source_results += int("output" in obj["state"] or "error" in obj["state"])
        if isinstance(typ, str) and typ in unprojected:
            issues.append({"kind": "unprojected_source_item", "type": typ})
        if typ == "normalization_decode_error":
            issues.append({"kind": "source_decode_error", "line": obj.get("line")})
        if typ == "reasoning" and obj.get("encrypted_content"):
            issues.append({"kind": "opaque_reasoning_preserved_in_source"})
        if typ in {"reasoning", "thinking"}:
            visible = visible_reasoning_text(obj)
            if not visible or visible not in projected:
                issues.append({"kind": "reasoning_not_projected"})
    projection_counts = {
        "source_calls": source_calls, "source_results": source_results,
        "projected_calls": sum(len(m.get("tool_calls") or []) for m in messages),
        "projected_results": sum(m.get("role") == "tool" for m in messages),
    }
    for component in ("calls", "results"):
        expected, actual = projection_counts["source_" + component], projection_counts["projected_" + component]
        if expected != actual:
            issues.append({"kind": "tool_projection_count_mismatch", "component": component,
                           "source_count": expected, "projected_count": actual})
    for event in raw.get("codex_events", []) if isinstance(raw.get("codex_events"), list) else []:
        if not isinstance(event, dict):
            continue
        if event.get("type") == "response_item" and isinstance(event.get("payload"), str):
            try:
                json.loads(event["payload"])
            except ValueError:
                issues.append({"kind": "response_item_decode_error"})
    for entry in raw.get("opencode_messages", []) if isinstance(raw.get("opencode_messages"), list) else []:
        if not isinstance(entry, dict) or not isinstance(entry.get("message", {}), dict):
            issues.append({"kind": "source_structure_invalid", "source": "opencode_message"})
            continue
        source_role = entry.get("message", {}).get("role")
        if source_role not in {"user", "assistant"}:
            issues.append({"kind": "unprojected_opencode_role", "role": source_role})
        for part in entry.get("parts", []) if isinstance(entry.get("parts"), list) else []:
            if not isinstance(part, dict):
                issues.append({"kind": "source_structure_invalid", "source": "opencode_part"})
                continue
            if part.get("type") not in {"text", "reasoning", "tool", "step-start", "step-finish", "snapshot", "patch"}:
                issues.append({"kind": "unprojected_opencode_part", "type": part.get("type")})
    if example.metadata and example.metadata.get("codex_response_item_errors"):
        issues.append({"kind": "invalid_response_item_history", "errors": example.metadata["codex_response_item_errors"]})
    if example.processor == "claude_trace_segment":
        issues.append({"kind": "external_source_not_materialized",
                       "reason": "source_record contains a file pointer, not the referenced evidence"})
    if not messages:
        issues.append({"kind": "no_chat_projection", "processor": example.processor})
    deferred = sum(t["status"] == "deferred" for t in translations)
    episode = build_episode(raw, source_kind=source_kind, source_id=source_id)
    if episode["issues"]:
        issues.append({"kind": "episode_index_requires_review", "count": len(episode["issues"])})
    group_id = content_sha256({"source_kind": "claude" if source_kind == "claude_segments" else source_kind,
                               "source_id": source_id})
    return {
        "row_id": group_id[:24],
        "source": source,
        "messages": messages,
        "tools": example.tools or [],
        "text": example.text,
        "processor": example.processor,
        "provenance": {**(provenance or {}), "source_kind": source_kind, "source_id": source_id,
                       "group_id": group_id, "source_sha256": content_sha256(raw)},
        "source_record": raw,
        "episode": episode,
        "decision_windows": decision_windows(episode),
        "structural_evidence": structural_evidence(episode),
        "translation_proposals": proposals,
        "normalization": {
            "version": NORMALIZATION_VERSION, "fingerprint": normalizer_fingerprint(),
            "status": "needs_review" if issues else "needs_translation" if deferred or proposals else "normalized",
            "training_ready": False,
            "issues": issues, "translations": translations, "deferred_tool_calls": deferred,
            "proposed_tool_calls": len(proposals), "message_view": "source_native",
            "projection_counts": projection_counts,
            "metadata": example.metadata or {},
        },
    }
