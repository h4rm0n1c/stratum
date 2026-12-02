"""Magpie frontier calibration dataset helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import heapq
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable, Iterator
from collections.abc import Mapping

from .tool_translation import TOOL_NAME_MAP, translate_tool_call


MAGPIE_NAME = "magpie-frontier-calib-v1"
MAGPIE_TARGET_EXAMPLES = 24_576
MAGPIE_COUNTS = {
    "agentic_software": 5652,
    "benchmark_agent_reasoning": 4178,
    "long_context_reasoning": 2703,
    "tool_function_calling": 2703,
    "structured_reasoning_anchor": 3686,
    "local_high_quality": 3686,
    "curated_fable5": 1968,
}
CURATED_FABLE5_COUNTS = {
    "local_voxtalk_fable5_segments": 984,
    "local_scsi_fable5_segments": 984,
}

RAW_FABLE_POOL_SOURCES = frozenset({"kelexine", "glint_cot", "glint_raw", "raw_uuid", "747"})
RAW_FABLE_POOL_SOURCE_RANK = {
    "kelexine": 0,
    "glint_cot": 1,
    "747": 2,
    "glint_raw": 3,
    "raw_uuid": 4,
}


@dataclass(frozen=True)
class MagpieSource:
    name: str
    bucket: str
    kind: str
    path: str
    config: str | None = None
    revision: str | None = None
    split: str | None = None
    text_field: str | None = None
    count: int | None = None
    license: str | None = None
    notes: str | None = None


@dataclass(frozen=True)
class MagpieExample:
    text: str | None = None
    messages: list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] | None = None
    processor: str = "generic"
    metadata: dict[str, Any] | None = None


DEFAULT_SOURCES = [
    MagpieSource(
        name="open_swe_traces_openhands",
        bucket="agentic_software",
        kind="hf_dataset",
        path="nvidia/Open-SWE-Traces",
        config="openhands",
        revision="474d016b4a35a0411a7f57183579eab8924e9ea5",
        split="qwen35_122b",
        count=700,
        license="cc-by-4.0",
        notes=(
            "Large OpenHands trajectory-shaped SWE source; explicit config required by HF."
        ),
    ),
    MagpieSource(
        name="open_swe_traces_sweagent",
        bucket="agentic_software",
        kind="hf_dataset",
        path="nvidia/Open-SWE-Traces",
        config="sweagent",
        revision="474d016b4a35a0411a7f57183579eab8924e9ea5",
        split="qwen35_122b",
        count=700,
        license="cc-by-4.0",
        notes="Large SWE-agent trajectory-shaped SWE source; explicit config required by HF.",
    ),
    MagpieSource(
        name="nemotron_sft_opencode_agent_skills",
        bucket="agentic_software",
        kind="hf_dataset",
        path="nvidia/Nemotron-SFT-OpenCode-v1",
        revision="556d5237acff203f3e1a0be49428634c3606cda2",
        split="agent_skills_question_tool",
        count=900,
        license="cc-by-4.0",
        notes=(
            "2026 OpenCode-style agent/tool rows; prompts and agent skills generated with "
            "GPT-OSS-120B, solution traces generated with Qwen3-Coder-480B-A35B-Instruct. "
            "Synthetic generation; capped for balance."
        ),
    ),
    MagpieSource(
        name="menvdata_swe_trajectory",
        bucket="agentic_software",
        kind="hf_dataset",
        path="ernie-research/MEnvData-SWE-Trajectory",
        revision="7da0792504710d476297936765e40de3fd387097",
        split="train",
        count=900,
        license="apache-2.0",
        notes="2026 OpenHands SWE trajectory source generated with Claude Sonnet 4.5.",
    ),
    MagpieSource(
        name="swe_next_sft_trajectories",
        bucket="agentic_software",
        kind="hf_dataset",
        path="TIGER-Lab/SWE-Next-SFT-Trajectories",
        revision="e378a60ddd7050fe9519a31a4d41d4872eeec6ac",
        split="train",
        count=1226,
        license="mit",
        notes=(
            "2026 SWE-Next scalable real-world software engineering task trajectories from "
            "2,308 self-verifying instances. MIT licensed; higher provenance than PotatoHD."
        ),
    ),
    MagpieSource(
        name="thoughtworks_agentic_coding_trajectories",
        bucket="agentic_software",
        kind="hf_dataset",
        path="thoughtworks/agentic-coding-trajectories",
        revision="cef72d1f4d0caabf85937adf8337a14b7522c782",
        split="train",
        count=1226,
        license="other",
        notes=(
            "2026 ThoughtWorks agentic coding trajectories; practical enterprise-style "
            "software engineering agent traces with tool calls and debugging. Mixed license; "
            "use for observe/prune calibration only unless license review clears it."
        ),
    ),
    MagpieSource(
        name="exgentic_agent_llm_traces_v2",
        bucket="benchmark_agent_reasoning",
        kind="hf_dataset",
        path="Exgentic/agent-llm-traces-v2",
        revision="4b8ad4ab198438e5a170f9171c19c6a2cf7c1814",
        split="train",
        count=MAGPIE_COUNTS["benchmark_agent_reasoning"],
        notes=(
            "2026 OpenTelemetry-shaped chat-only LLM calls from 10,057 agent runs across "
            "AppWorld, SWE-bench, BrowseCompPlus, and tau2 Airline/Retail/Telecom. This "
            "replaces generic web-text ballast for default router observation."
        ),
    ),
    MagpieSource(
        name="open_r1_mixture_of_thoughts",
        bucket="structured_reasoning_anchor",
        kind="hf_dataset",
        path="open-r1/Mixture-of-Thoughts",
        config="all",
        revision="e55fa28006c0d0ec60fb3547520f775dd42d02cd",
        split="train",
        count=MAGPIE_COUNTS["structured_reasoning_anchor"],
        notes=(
            "Baseline REAP-compatible code/math/science structured reasoning anchor. "
            "Retained at moderate share because no clear 2026 frontier replacement with "
            "comparable adoption (6669 downloads, 321 likes) has emerged."
        ),
    ),
    MagpieSource(
        name="qwen35_122b_workplace_131k_opencode",
        bucket="long_context_reasoning",
        kind="hf_dataset",
        path="penfever/nemotron-gym-agent-workplace-v2-qwen3.5-122b-131k-opencode-traces",
        revision="a9c4e6f3b422c1e15b7b71c5b7c41f31a550c9c0",
        split="train",
        count=676,
        notes="Fresh 2026 Qwen3.5-122B 131k OpenCode workplace traces; sparse card, sample before heavy use.",
    ),
    MagpieSource(
        name="minimax_m27_workplace_131k",
        bucket="long_context_reasoning",
        kind="hf_dataset",
        path="penfever/nemotron-gym-agent-workplace-v2-minimax-m27-131k-traces",
        revision="455ca742ead2620429c4f23fefe4e19b4e5c9940",
        split="train",
        count=676,
        notes="Fresh 2026 MiniMax M27 131k workplace traces; sparse card, sample before heavy use.",
    ),
    MagpieSource(
        name="qwen35_122b_calendar_32k",
        bucket="long_context_reasoning",
        kind="hf_dataset",
        path="penfever/nemotron-gym-agent-calendar-qwen3.5-122b-32k-traces",
        revision="480310386d8f22f6c22c18699a933e98d5645157",
        split="train",
        count=675,
        notes="2026 Qwen3.5-122B 32k calendar-agent traces for long-context non-code tool reasoning.",
    ),
    MagpieSource(
        name="minimax_m27_calendar_131k",
        bucket="long_context_reasoning",
        kind="hf_dataset",
        path="penfever/nemotron-gym-agent-calendar-minimax-m27-131k-traces",
        revision="f654032fc1026bfe602127f98c5cdbe78f2ec789",
        split="train",
        count=676,
        notes="2026 MiniMax M27 131k calendar-agent traces for long-context non-code tool reasoning.",
    ),
    MagpieSource(
        name="hermes_agent_reasoning_traces_kimi",
        bucket="tool_function_calling",
        kind="hf_dataset",
        path="lambda/hermes-agent-reasoning-traces",
        config="kimi",
        revision="b92885e4f0161d4b2536512710e004d4892cac6e",
        split="train",
        count=1352,
        license="apache-2.0",
        notes="Recent Kimi-K2.5 agent/tool reasoning traces; replaces xLAM as the default tool-use source.",
    ),
    MagpieSource(
        name="hermes_agent_reasoning_traces_glm51",
        bucket="tool_function_calling",
        kind="hf_dataset",
        path="lambda/hermes-agent-reasoning-traces",
        config="glm-5.1",
        revision="b92885e4f0161d4b2536512710e004d4892cac6e",
        split="train",
        count=1351,
        license="apache-2.0",
        notes="Recent GLM-5.1-FP8 agent/tool reasoning traces for tool-use diversity.",
    ),
    MagpieSource(
        name="local_raw_fable5_pool",
        bucket="local_high_quality",
        kind="local_raw_fable_pool",
        path="/home/harri/qz-fable/reconstructed/pool/pool.jsonl",
        count=MAGPIE_COUNTS["local_high_quality"],
        notes=(
            "Derivative raw-pool checkpoint from the accepted 48k lineage. Accepted source "
            "families are kelexine, glint_cot, glint_raw, raw_uuid, and 747. This is "
            "kept as a bounded local observation source until the source-lineage adapter "
            "is complete; merged WithinUs rows are intentionally excluded by default."
        ),
    ),
    MagpieSource(
        name="local_voxtalk_fable5_segments",
        bucket="curated_fable5",
        kind="local_claude_segment_scan",
        path="/home/harri/.claude/projects/-home-harri-voxtalk",
        count=CURATED_FABLE5_COUNTS["local_voxtalk_fable5_segments"],
        notes=(
            "Verified local Voxtalk Fable 5 traces found with ClaudeTraceScanner. "
            "Includes surrounding context rows, filters <synthetic>, and preserves "
            "tool-call/model-evidence metadata."
        ),
    ),
    MagpieSource(
        name="local_scsi_fable5_segments",
        bucket="curated_fable5",
        kind="local_claude_segment_scan",
        path="/home/harri/.claude/projects/-home-harri-scsi-experimenter-software",
        count=CURATED_FABLE5_COUNTS["local_scsi_fable5_segments"],
        notes=(
            "Verified local SCSI Experimenter Fable 5 traces found with ClaudeTraceScanner. "
            "Long reverse-engineering/software traces with Bash, Read, Edit, and Write "
            "tool use; includes surrounding context rows and line-range metadata."
        ),
    ),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha16_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSONL row: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            yield row


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def source_to_dict(source: MagpieSource) -> dict[str, Any]:
    return {
        "name": source.name,
        "bucket": source.bucket,
        "kind": source.kind,
        "path": source.path,
        "config": source.config,
        "revision": source.revision,
        "split": source.split,
        "text_field": source.text_field,
        "count": source.count,
        "license": source.license,
        "notes": source.notes,
    }


def write_default_source_registry(path: Path) -> None:
    write_json(
        path,
        {
            "name": MAGPIE_NAME,
            "target_examples": MAGPIE_TARGET_EXAMPLES,
            "counts_by_bucket": MAGPIE_COUNTS,
            "sources": [source_to_dict(source) for source in DEFAULT_SOURCES],
        },
    )


def load_source_registry(path: Path | None) -> list[MagpieSource]:
    if path is None:
        return list(DEFAULT_SOURCES)
    obj = json.loads(path.read_text(encoding="utf-8"))
    sources = obj.get("sources")
    if not isinstance(sources, list):
        raise ValueError(f"{path}: missing sources list")
    return [
        MagpieSource(
            name=str(item["name"]),
            bucket=str(item["bucket"]),
            kind=str(item["kind"]),
            path=str(item["path"]),
            config=item.get("config"),
            revision=item.get("revision"),
            split=item.get("split"),
            text_field=item.get("text_field"),
            count=item.get("count"),
            license=item.get("license"),
            notes=item.get("notes"),
        )
        for item in sources
    ]


def looks_like_pretokenized(row: dict[str, Any]) -> bool:
    ids = row.get("input_ids")
    return isinstance(ids, list) and all(isinstance(x, int) for x in ids[:16])


def render_messages(messages: list[Any]) -> str:
    parts = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role", "unknown")
        content = message.get("content", "")
        if isinstance(content, list):
            content = json.dumps(content, ensure_ascii=False)
        if isinstance(content, str) and content.strip():
            parts.append(f"{role}: {content}")
    return "\n\n".join(parts)


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                if item.strip():
                    parts.append(item.strip())
                continue
            if not isinstance(item, dict):
                continue
            typ = item.get("type")
            if typ in {"text", "input_text", "output_text"} and isinstance(item.get("text"), str):
                parts.append(item["text"].strip())
            elif typ == "thinking":
                parts.append(f"<thinking>\n{item.get('thinking', '')}\n</thinking>")
            elif typ in {"tool_use", "tool_call"}:
                function = item.get("function")
                function_name = function.get("name") if isinstance(function, dict) else None
                name = item.get("name") or function_name or "tool"
                payload = item.get("input") if "input" in item else item.get("arguments")
                parts.append(f"<tool_use name={name}> {json.dumps(payload, ensure_ascii=False)}")
            elif typ in {"tool_result", "tool_response"}:
                result = item.get("content") or item.get("result")
                parts.append(f"<tool_result> {_tool_result_to_text(result)}")
            elif typ == "fallback":
                from_model = item.get("from", "?")
                to_model = item.get("to", "?")
                parts.append(f"<fallback from={from_model} to={to_model}>")
            elif typ == "resource":
                resource = item.get("resource", {})
                if isinstance(resource, dict):
                    if isinstance(resource.get("text"), str) and resource["text"].strip():
                        parts.append(resource["text"].strip())
                    elif isinstance(resource.get("blob"), str):
                        parts.append(f"[resource blob: {len(resource['blob'])} bytes]")
                    elif isinstance(resource.get("uri"), str):
                        parts.append(f"[resource: {resource['uri']}]")
            elif typ in {"image", "embedded"}:
                source = item.get("source", {})
                if isinstance(source, dict):
                    mtype = source.get("media_type", "") or source.get("mimeType", "")
                    parts.append(f"[{typ}: {mtype}]")
                else:
                    parts.append(f"[{typ}]")
            elif isinstance(item.get("content"), str):
                parts.append(item["content"].strip())
        return "\n".join(part for part in parts if part)
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False)
    return ""


def _content_list_has_structured_tool_items(content: Any) -> bool:
    return isinstance(content, list) and any(
        isinstance(item, dict) and item.get("type") in {"tool_use", "tool_call", "tool_result", "tool_response"}
        for item in content
    )


CODEX_RESPONSE_ITEM_TYPES = frozenset(
    {
        "message",
        "reasoning",
        "local_shell_call",
        "function_call",
        "function_call_output",
        "custom_tool_call",
        "custom_tool_call_output",
        "tool_search_call",
        "tool_search_output",
        "web_search_call",
        "image_generation_call",
        "compaction",
        "context_compaction",
        "compaction_trigger",
    }
)


def _stable_call_id(prefix: str, value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return f"{prefix}_{hashlib.sha256(payload.encode('utf-8', errors='replace')).hexdigest()[:16]}"


def _codex_call_id(call_id: str) -> str:
    """Normalize call ID prefix to Codex ``call_`` format.

    Known non-Codex ID prefixes that get normalized to ``call_``:

    - ``toolu_`` — Claude-native (e.g. ``toolu_vrtx_01AbCd``)
    - ``chatcmpl-tool-`` — OpenAI chat completions API
      (e.g. ``chatcmpl-tool-bf67d1e6a18613d8``)

    IDs that already use ``call_`` or another prefix are left unchanged.
    """
    for old_prefix in ("toolu_", "chatcmpl-tool-"):
        if call_id.startswith(old_prefix):
            return "call_" + call_id[len(old_prefix):]
    return call_id


def _codex_string_payload(value: Any, *, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _codex_output_payload(value: Any) -> str | list[Any]:
    if isinstance(value, list):
        return value
    return _codex_string_payload(value)


def _content_to_codex_items(content: Any, *, role: str) -> list[dict[str, Any]]:
    text = _content_to_text(content)
    if not text:
        return []
    typ = "output_text" if role == "assistant" else "input_text"
    return [{"type": typ, "text": text}]


def _normalize_codex_response_item(item: dict[str, Any]) -> dict[str, Any] | None:
    if item.get("type") == "response.output_item.done" and isinstance(item.get("item"), dict):
        item = item["item"]

    typ = item.get("type")
    if typ == "message":
        role = str(item.get("role") or "").strip().lower()
        if role not in {"system", "user", "assistant", "developer"}:
            return None
        content = item.get("content", [])
        if isinstance(content, str):
            content = _content_to_codex_items(content, role=role)
        elif not isinstance(content, list):
            content = _content_to_codex_items(content, role=role)
        return {"type": "message", "role": role, "content": content}

    if typ == "function_call":
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            return None
        call_id = item.get("call_id") or item.get("id") or _stable_call_id("call", item)
        out = {
            "type": "function_call",
            "call_id": str(call_id),
            "name": name.strip(),
            "arguments": _codex_string_payload(item.get("arguments"), default="{}"),
        }
        namespace = item.get("namespace")
        if isinstance(namespace, str) and namespace:
            out["namespace"] = namespace
        return out

    if typ == "custom_tool_call":
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            return None
        call_id = item.get("call_id") or item.get("id") or _stable_call_id("custom_call", item)
        out = {
            "type": "custom_tool_call",
            "call_id": str(call_id),
            "name": name.strip(),
            "input": _codex_string_payload(item.get("input")),
        }
        namespace = item.get("namespace")
        if isinstance(namespace, str) and namespace:
            out["namespace"] = namespace
        status = item.get("status")
        if isinstance(status, str) and status:
            out["status"] = status
        return out

    if typ == "local_shell_call":
        call_id = item.get("call_id") or item.get("id") or _stable_call_id("local_shell", item)
        action = item.get("action") if isinstance(item.get("action"), dict) else {}
        return {
            "type": "local_shell_call",
            "call_id": str(call_id),
            "status": str(item.get("status") or "completed"),
            "action": action,
        }

    if typ in {"function_call_output", "custom_tool_call_output"}:
        call_id = item.get("call_id")
        if not isinstance(call_id, str) or not call_id:
            return None
        out: dict[str, Any] = {
            "type": typ,
            "call_id": call_id,
            "output": _codex_output_payload(item.get("output", "")),
        }
        name = item.get("name")
        if typ == "custom_tool_call_output" and isinstance(name, str) and name:
            out["name"] = name
        status = item.get("status")
        if isinstance(status, str) and status:
            out["status"] = status
        return out

    if typ == "tool_search_call":
        call_id = item.get("call_id") or item.get("id") or _stable_call_id("tool_search", item)
        return {
            "type": "tool_search_call",
            "call_id": str(call_id),
            "execution": str(item.get("execution") or "client"),
            "arguments": item.get("arguments", {}),
            **({"status": item["status"]} if isinstance(item.get("status"), str) else {}),
        }

    if typ == "tool_search_output":
        call_id = item.get("call_id")
        raw_tools = item.get("tools") if isinstance(item.get("tools"), list) else []
        tools: list[dict[str, Any]] = []
        for t in raw_tools:
            if isinstance(t, dict) and t.get("type") == "namespace":
                ns_name = t.get("name", "")
                nested = t.get("tools") if isinstance(t.get("tools"), list) else []
                for nt in nested:
                    if isinstance(nt, dict):
                        nt_copy = dict(nt)
                        if ns_name:
                            nt_copy["name"] = f"{ns_name}__{nt.get('name', '')}"
                        tools.append(nt_copy)
            else:
                tools.append(t if isinstance(t, dict) else {})
        out = {
            "type": "tool_search_output",
            "status": str(item.get("status") or "completed"),
            "execution": str(item.get("execution") or "client"),
            "tools": tools,
        }
        if isinstance(call_id, str) and call_id:
            out["call_id"] = call_id
        return out

    if typ in {"web_search_call", "image_generation_call", "reasoning", "compaction", "context_compaction", "compaction_trigger"}:
        return {key: value for key, value in item.items() if isinstance(key, str)}

    return None


def looks_like_codex_response_items(value: Any) -> bool:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return False
    if isinstance(value, dict):
        if value.get("type") == "response.output_item.done" and isinstance(value.get("item"), dict):
            return True
        return value.get("type") in CODEX_RESPONSE_ITEM_TYPES
    if not isinstance(value, list):
        return False
    return any(isinstance(item, dict) and looks_like_codex_response_items(item) for item in value)


def normalize_codex_response_items(value: Any) -> list[dict[str, Any]]:
    """Normalize Codex Responses API history items to strict item objects."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    if isinstance(value, dict):
        if isinstance(value.get("input"), list) and looks_like_codex_response_items(value["input"]):
            value = value["input"]
        elif isinstance(value.get("response_items"), list):
            value = value["response_items"]
        elif isinstance(value.get("items"), list) and looks_like_codex_response_items(value["items"]):
            value = value["items"]
        else:
            value = [value]
    if not isinstance(value, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        if item.get("type") != "message" and (item.get("type") in {"system", "developer", "user", "assistant"} or "role" in item):
            role = str(item.get("role") or item.get("type") or "").strip().lower()
            if role in {"system", "developer", "user", "assistant"}:
                item = {"type": "message", "role": role, "content": _content_to_codex_items(item.get("content"), role=role)}
        normalized_item = _normalize_codex_response_item(item)
        if normalized_item is not None:
            normalized.append(normalized_item)
    return normalized


def validate_codex_response_items(items: list[dict[str, Any]], *, require_outputs: bool = False) -> list[str]:
    errors: list[str] = []
    calls: dict[str, str] = {}
    outputs: dict[str, str] = {}
    tool_search_calls: set[str] = set()
    tool_search_outputs: set[str] = set()
    for idx, item in enumerate(items):
        typ = item.get("type")
        call_id = item.get("call_id")
        if typ in {"function_call", "custom_tool_call", "local_shell_call"}:
            if not isinstance(call_id, str) or not call_id:
                errors.append(f"items[{idx}].call_id must be non-empty string")
                continue
            calls[call_id] = str(typ)
        elif typ == "tool_search_call":
            if not isinstance(call_id, str) or not call_id:
                errors.append(f"items[{idx}].call_id must be non-empty string")
                continue
            tool_search_calls.add(call_id)
        elif typ in {"function_call_output", "custom_tool_call_output"}:
            if not isinstance(call_id, str) or not call_id:
                errors.append(f"items[{idx}].call_id must be non-empty string")
                continue
            outputs[call_id] = str(typ)
            expected = {"function_call_output": {"function_call", "local_shell_call"}, "custom_tool_call_output": {"custom_tool_call"}}[typ]
            if calls.get(call_id) not in expected:
                errors.append(f"items[{idx}].{typ} has no prior matching call_id={call_id!r}")
        elif typ == "tool_search_output":
            execution = item.get("execution")
            if execution == "server" and not call_id:
                continue
            if not isinstance(call_id, str) or not call_id:
                errors.append(f"items[{idx}].call_id must be non-empty string")
                continue
            tool_search_outputs.add(call_id)
            if call_id not in tool_search_calls:
                errors.append(f"items[{idx}].tool_search_output has no prior matching call_id={call_id!r}")
    if require_outputs:
        for call_id, typ in calls.items():
            expected_output = "custom_tool_call_output" if typ == "custom_tool_call" else "function_call_output"
            if outputs.get(call_id) != expected_output:
                errors.append(f"{typ} call_id={call_id!r} is missing {expected_output}")
        for call_id in tool_search_calls:
            if call_id not in tool_search_outputs:
                errors.append(f"tool_search_call call_id={call_id!r} is missing tool_search_output")
    return errors


def visible_reasoning_text(item: dict[str, Any]) -> str:
    """Read visible reasoning only; encrypted payloads are never decoded.

    Source exports use summary blocks, content blocks, or a direct text field.
    Keep supplied sections in a stable order, including repeated text. JSON
    object key order is not evidence of chronology and can change on storage.
    """
    parts: list[str] = []
    for key in ("summary", "content", "text", "thinking"):
        value = item.get(key)
        values = value if isinstance(value, list) else [value]
        for block in values:
            text = block.get("text") if isinstance(block, dict) else block
            if isinstance(text, str) and text.strip():
                parts.append(text)
    return "\n".join(parts)


def codex_response_items_to_openai_messages(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    pending_reasoning: str | None = None
    for item in items:
        typ = item.get("type")

        # Accumulate reasoning text from separate reasoning items so it can
        # be merged into the following assistant message (Codex emits reasoning
        # as a standalone response item before the assistant message).
        if typ == "reasoning":
            visible = visible_reasoning_text(item)
            if visible:
                pending_reasoning = "\n".join(filter(None, [pending_reasoning, visible]))
            continue

        if typ == "message":
            role = item.get("role")
            if role not in {"system", "user", "assistant", "developer"}:
                continue
            content = _content_to_text(item.get("content"))
            if not content:
                continue
            if role != "assistant" and pending_reasoning:
                messages.append({"role": "assistant", "content": "", "reasoning_content": pending_reasoning})
                pending_reasoning = None
            msg: dict[str, Any] = {"role": role, "content": content}
            if role == "assistant" and pending_reasoning:
                msg["reasoning_content"] = pending_reasoning
                pending_reasoning = None
            messages.append(msg)
            continue

        if typ in {"function_call", "custom_tool_call"}:
            name = item.get("name")
            namespace = item.get("namespace")
            if isinstance(namespace, str) and namespace:
                name = f"{namespace}__{name}"
            call_id = item.get("call_id")
            if not isinstance(name, str) or not isinstance(call_id, str):
                pending_reasoning = None
                continue
            if typ == "function_call":
                arguments = item.get("arguments")
            else:
                arguments = {"input": item.get("input", "")}
            content = ""
            if pending_reasoning:
                content = f"<reasoning>\n{pending_reasoning}\n</reasoning>"
                pending_reasoning = None
            msg = {
                "role": "assistant",
                "content": content,
                "tool_calls": [_normalized_tool_call(name, arguments, call_id)],
            }
            messages.append(msg)
            continue

        if typ in {"function_call_output", "custom_tool_call_output"}:
            call_id = item.get("call_id")
            if not isinstance(call_id, str):
                continue
            msg = {"role": "tool", "tool_call_id": call_id, "content": _tool_result_to_text(item.get("output", ""))}
            # Preserve status metadata (e.g. "error") from Codex outputs
            # so downstream consumers can distinguish error from success.
            status = item.get("status")
            if isinstance(status, str) and status:
                msg["status"] = status
            messages.append(msg)
            continue

    if pending_reasoning:
        messages.append({"role": "assistant", "content": "", "reasoning_content": pending_reasoning})
    return messages


def _extract_tool_definitions_from_codex_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collect source schemas without inventing equivalent target schemas."""
    seen: set[str] = set()
    tools: list[dict[str, Any]] = []
    for item in items:
        if item.get("type") != "tool_search_output":
            continue
        for raw_tool in item.get("tools", []):
            normalized = normalize_tool_schema(raw_tool)
            if normalized is None:
                continue
            name = normalized["function"]["name"]
            if name not in seen:
                seen.add(name)
                tools.append(normalized)
    return tools


def normalize_messages(messages: Any) -> list[dict[str, Any]]:
    if isinstance(messages, str):
        try:
            messages = json.loads(messages)
        except json.JSONDecodeError:
            return []
    if not isinstance(messages, list):
        return []
    if looks_like_codex_response_items(messages):
        return codex_response_items_to_openai_messages(normalize_codex_response_items(messages))
    normalized: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        if _content_list_has_structured_tool_items(message.get("content")):
            converted = claude_row_to_openai_messages({"message": message}, row_index=len(normalized))
            normalized.extend(converted)
            continue
        role = str(message.get("role") or message.get("from") or message.get("type") or "").strip().lower()
        if role in {"human"}:
            role = "user"
        elif role in {"ai", "bot"}:
            role = "assistant"
        # Unknown roles remain visible for the canonical fidelity audit; do
        # not guess who said something based on its position in the list.
        if "content" in message:
            raw_content = message.get("content")
        elif "parts" in message:
            raw_content = message.get("parts")
        elif "value" in message:
            raw_content = message.get("value")
        else:
            raw_content = message.get("text")
        content = _tool_result_to_text(raw_content) if role == "tool" else _content_to_text(raw_content)
        out: dict[str, Any] = {"role": role, "content": content}
        tool_calls = message.get("tool_calls")
        if tool_calls is None:
            tool_calls = message.get("tool_calls_json")
        if isinstance(tool_calls, list):
            normalized_tool_calls = normalize_tool_calls(tool_calls)
            if normalized_tool_calls:
                out["tool_calls"] = normalized_tool_calls
        elif isinstance(tool_calls, str):
            normalized_tool_calls = normalize_tool_calls(tool_calls)
            if normalized_tool_calls:
                out["tool_calls"] = normalized_tool_calls
        function_call = message.get("function_call")
        if isinstance(function_call, dict):
            normalized_tool_calls = normalize_tool_calls([function_call])
            if normalized_tool_calls:
                out["tool_calls"] = normalized_tool_calls
        tool_call_id = message.get("tool_call_id")
        if isinstance(tool_call_id, str):
            out["tool_call_id"] = _codex_call_id(tool_call_id)
        for key in ("status", "is_error", "reasoning_content"):
            if key in message:
                out[key] = message[key]
        name = message.get("name")
        if isinstance(name, str):
            out["name"] = name
        if content or out.get("tool_calls") or role == "tool" or out.get("reasoning_content"):
            normalized.append(out)
    return normalized


def _extract_mcp_jsonrpc_call(call: dict[str, Any]) -> dict[str, Any] | None:
    """Extract an OpenAI-format tool call from an MCP JSON-RPC request shape.

    Handles::

        {"method": "tools/call", "params": {"name": "X", "arguments": {...}}, "id": "req_1"}

    Returns a dict with ``id``, ``type``, ``function`` or None if the shape
    doesn't match.
    """
    method = call.get("method")
    if method not in {"tools/call", "tools_call"}:
        return None
    params = call.get("params")
    if not isinstance(params, dict):
        return None
    name = params.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    arguments = params.get("arguments", {})
    call_id = call.get("id") or params.get("id") or ""
    if not isinstance(call_id, str) or not call_id.strip():
        call_id = "mcp_jsonrpc_" + hashlib.sha256(
            json.dumps(call, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]
    return _normalized_tool_call(name, arguments, str(call_id))


def _extract_codex_custom_tool_call(call: dict[str, Any]) -> dict[str, Any] | None:
    """Extract from OpenAI Codex CLI ``custom_tool_call`` / ``function_call`` event shapes.

    Handles::

        {"type": "custom_tool_call", "name": "X", "input": {...}, "call_id": "..."}
        {"type": "function_call", "name": "X", "arguments": "...", "call_id": "..."}
        {"type": "web_search_call", ...}
    """
    typ = call.get("type")
    name = call.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    if typ == "custom_tool_call":
        arguments = {"input": call.get("input", "")}
        call_id = call.get("call_id") or call.get("id") or ""
    elif typ == "function_call":
        arguments = call.get("arguments", "{}")
        call_id = call.get("call_id") or call.get("id") or ""
    else:
        return None
    if not isinstance(call_id, str) or not call_id.strip():
        call_id = "call_" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]
    return _normalized_tool_call(name, arguments, str(call_id))


def normalize_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    if isinstance(tool_calls, str):
        try:
            tool_calls = json.loads(tool_calls)
        except json.JSONDecodeError:
            return []
    if isinstance(tool_calls, dict):
        tool_calls = [tool_calls]
    if not isinstance(tool_calls, list):
        return []
    normalized: list[dict[str, Any]] = []
    for idx, call in enumerate(tool_calls):
        if not isinstance(call, dict):
            continue
        # Try specialised extractors first
        extracted = _extract_mcp_jsonrpc_call(call)
        if extracted is not None:
            normalized.append(extracted)
            continue
        extracted = _extract_codex_custom_tool_call(call)
        if extracted is not None:
            normalized.append(extracted)
            continue
        # Generic OpenAI / Claude style
        function = _maybe_json_mapping(call.get("function")) or call
        name = function.get("name") or call.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        arguments = function.get("arguments", function.get("input", call.get("arguments", call.get("input", {}))))
        call_id = _codex_call_id(call.get("id") or call.get("tool_call_id") or f"call_{idx}")
        normalized_call = _normalized_tool_call(name, arguments, call_id)
        if isinstance(call.get("translation"), dict):
            normalized_call["translation"] = dict(call["translation"])
        normalized.append(normalized_call)
    return normalized


def _homogenize_tool_call(name: str, arguments: Any) -> tuple[str, Any, str]:
    """Compatibility projection of conditional Layer 1 translation."""
    translated = translate_tool_call(name, arguments)
    return translated.name, translated.arguments, translated.type_hint


def _normalized_tool_call(name: str, arguments: Any, call_id: str) -> dict[str, Any]:
    translated = translate_tool_call(name, arguments)
    call = {
        "id": str(call_id),
        "type": "function",
        "function": {
            "name": _ornith_safe_name(translated.name, fallback="tool"),
            "arguments": _ornith_arguments_json(translated.arguments),
        },
    }
    if translated.status != "native":
        call["translation"] = translated.audit(name, arguments)
    if call["function"]["name"] != translated.name or (
        isinstance(translated.arguments, dict)
        and json.loads(call["function"]["arguments"]) != translated.arguments
    ):
        call["translation"] = {**translated.audit(name, arguments), "status": "deferred",
                               "reason": "XML name/argument sanitization requires target schema reconciliation"}
    return call


def normalize_tools(tools: Any) -> list[dict[str, Any]]:
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except json.JSONDecodeError:
            return []
    if isinstance(tools, dict):
        tools = [
            {"name": name, **schema} if isinstance(schema, dict) else {"name": name, "description": str(schema)}
            for name, schema in tools.items()
        ]
    if not isinstance(tools, list):
        return []
    normalized: list[dict[str, Any]] = []
    for tool in tools:
        if isinstance(tool, str):
            parsed = _maybe_json_mapping(tool)
            if parsed is None:
                continue
            tool = parsed
        norm = normalize_tool_schema(tool)
        if norm is not None:
            normalized.append(norm)
    return normalized


def _maybe_json_mapping(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, dict):
            return parsed
    return None


ORNITH_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:-]{0,127}$")


def _ornith_safe_name(value: Any, *, fallback: str) -> str:
    """Translate arbitrary source tool/parameter names into Ornith XML-safe names."""
    text = str(value or "").strip()
    text = re.sub(r"[^A-Za-z0-9_.:-]+", "_", text).lstrip(".:-").rstrip("_.:-")
    # Collapse runs of 3+ underscores only; preserve __ as a namespace
    # separator (e.g. mcp__ghidra_mcp__list_programs).
    text = re.sub(r"_{3,}", "_", text)
    if not text or not re.match(r"^[A-Za-z_]", text):
        text = f"{fallback}_{text}" if text else fallback
    return text[:128]


def _ornith_safe_argument_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            parsed: Any = json.loads(value) if value.strip() else {}
        except json.JSONDecodeError:
            parsed = {"input": value}
    else:
        parsed = value
    if not isinstance(parsed, dict):
        parsed = {"value": parsed}
    out: dict[str, Any] = {}
    for idx, (key, arg_value) in enumerate(parsed.items()):
        safe_key = _ornith_safe_name(key, fallback=f"arg_{idx}")
        if safe_key in out:
            safe_key = _ornith_safe_name(f"{safe_key}_{idx}", fallback=f"arg_{idx}")
        out[safe_key] = arg_value
    return out


def _ornith_arguments_json(value: Any) -> str:
    return json.dumps(_ornith_safe_argument_mapping(value), ensure_ascii=False)


def _object_schema(value: Any) -> dict[str, Any]:
    parsed = _maybe_json_mapping(value)
    if parsed is None:
        return {"type": "object", "properties": {}}
    json_schema = parsed.get("jsonSchema")
    if isinstance(json_schema, dict):
        parsed = json_schema
    if parsed.get("type") == "object" or "properties" in parsed:
        parsed.setdefault("type", "object")
        if not isinstance(parsed.get("properties"), dict):
            parsed["properties"] = {}
        return parsed
    return {"type": "object", "properties": parsed}


def _ornith_safe_object_schema(value: Any) -> dict[str, Any]:
    schema = dict(_object_schema(value))
    properties = schema.get("properties")
    if isinstance(properties, dict):
        remap: dict[str, str] = {}
        safe_properties: dict[str, Any] = {}
        for idx, (name, prop_schema) in enumerate(properties.items()):
            safe_name = _ornith_safe_name(name, fallback=f"arg_{idx}")
            if safe_name in safe_properties:
                safe_name = _ornith_safe_name(f"{safe_name}_{idx}", fallback=f"arg_{idx}")
            remap[str(name)] = safe_name
            safe_properties[safe_name] = prop_schema
        schema["properties"] = safe_properties
        required = schema.get("required")
        if isinstance(required, list):
            schema["required"] = [
                remap.get(str(name), _ornith_safe_name(name, fallback="arg"))
                for name in required
                if isinstance(name, str)
            ]
    return schema


def normalize_tool_schema(tool: Any) -> dict[str, Any] | None:
    if not isinstance(tool, dict):
        return None
    if tool.get("type") == "function":
        function = _maybe_json_mapping(tool.get("function"))
        if function is None:
            # Flat format: tool dict is the function (MCP tool_search_output
            # namespace flattening produces {"type": "function", "name": ...}
            # without a nested "function" wrapper).
            function = tool
    else:
        function = tool

    name = function.get("name") or tool.get("name") or function.get("id") or tool.get("id")
    if not isinstance(name, str) or not name.strip():
        return None
    description = function.get("description") or tool.get("description") or ""
    if not isinstance(description, str):
        description = str(description)
    parameters = (
        function.get("parameters")
        if "parameters" in function
        else function.get("input_schema", function.get("inputSchema", function.get("schema", tool.get("parameters"))))
    )
    return {
        "type": "function",
        "function": {
            "name": _ornith_safe_name(name, fallback="tool"),
            "description": description,
            "parameters": _ornith_safe_object_schema(parameters),
        },
    }


def _tool_result_to_text(value: Any) -> str:
    """Convert a tool result to plain text.

    Handles plain strings, MCP-style content block lists, and
    JSON-fallback for any other non-string value.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        # Flatten only plain text blocks. Mixed results and resource metadata
        # must survive together; extracting just their text drops evidence.
        text_parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                text_parts.append(item)
            elif (isinstance(item, dict) and set(item) == {"type", "text"}
                  and item.get("type") == "text" and isinstance(item.get("text"), str)):
                text_parts.append(item["text"])
            else:
                return json.dumps(value, ensure_ascii=False)
        return "\n\n".join(text_parts)
    return json.dumps(value, ensure_ascii=False)


def validate_openai_tool_messages(messages: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    seen_tool_calls: set[str] = set()
    for msg_idx, message in enumerate(messages):
        role = message.get("role")
        if role not in {"system", "developer", "user", "assistant", "tool"}:
            errors.append(f"messages[{msg_idx}].role={role!r}")
            continue
        if not isinstance(message.get("content", ""), str):
            errors.append(f"messages[{msg_idx}].content must be a string")
        tool_calls = message.get("tool_calls")
        if tool_calls is not None:
            if role != "assistant":
                errors.append(f"messages[{msg_idx}].tool_calls only valid on assistant messages")
            if not isinstance(tool_calls, list):
                errors.append(f"messages[{msg_idx}].tool_calls must be a list")
            else:
                for call_idx, call in enumerate(tool_calls):
                    if not isinstance(call, dict):
                        errors.append(f"messages[{msg_idx}].tool_calls[{call_idx}] must be an object")
                        continue
                    if call.get("type") != "function":
                        errors.append(f"messages[{msg_idx}].tool_calls[{call_idx}].type must be function")
                    call_id = call.get("id")
                    if not isinstance(call_id, str) or not call_id:
                        errors.append(f"messages[{msg_idx}].tool_calls[{call_idx}].id must be non-empty string")
                    else:
                        seen_tool_calls.add(call_id)
                    function = call.get("function")
                    if not isinstance(function, dict):
                        errors.append(f"messages[{msg_idx}].tool_calls[{call_idx}].function must be object")
                        continue
                    if not isinstance(function.get("name"), str) or not function["name"]:
                        errors.append(f"messages[{msg_idx}].tool_calls[{call_idx}].function.name must be non-empty string")
                    if not isinstance(function.get("arguments"), str):
                        errors.append(f"messages[{msg_idx}].tool_calls[{call_idx}].function.arguments must be JSON string")
        if role == "tool":
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or not call_id:
                errors.append(f"messages[{msg_idx}].tool_call_id must be non-empty string")
            elif seen_tool_calls and call_id not in seen_tool_calls:
                errors.append(f"messages[{msg_idx}].tool_call_id={call_id!r} has no prior assistant tool_call")
    return errors


def validate_openai_tools(tools: list[dict[str, Any]] | None) -> list[str]:
    errors: list[str] = []
    for tool_idx, tool in enumerate(tools or []):
        if not isinstance(tool, dict):
            errors.append(f"tools[{tool_idx}] must be object")
            continue
        if tool.get("type") != "function":
            errors.append(f"tools[{tool_idx}].type must be function")
        function = tool.get("function")
        if not isinstance(function, dict):
            errors.append(f"tools[{tool_idx}].function must be object")
            continue
        if not isinstance(function.get("name"), str) or not function["name"]:
            errors.append(f"tools[{tool_idx}].function.name must be non-empty string")
        if not isinstance(function.get("description", ""), str):
            errors.append(f"tools[{tool_idx}].function.description must be string")
        parameters = function.get("parameters")
        if not isinstance(parameters, dict):
            errors.append(f"tools[{tool_idx}].function.parameters must be JSON schema object")
    return errors


def validate_ornith_tool_messages(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> list[str]:
    errors = validate_openai_tool_messages(messages)
    for msg_idx, message in enumerate(messages):
        for call_idx, call in enumerate(message.get("tool_calls") or []):
            if not isinstance(call, dict):
                continue
            function = call.get("function")
            if not isinstance(function, dict):
                continue
            name = function.get("name")
            if not isinstance(name, str) or ORNITH_NAME_RE.fullmatch(name) is None:
                errors.append(f"messages[{msg_idx}].tool_calls[{call_idx}].function.name is not Ornith-safe")
            arguments = function.get("arguments")
            if not isinstance(arguments, str):
                continue
            try:
                parsed = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                errors.append(f"messages[{msg_idx}].tool_calls[{call_idx}].function.arguments is not JSON")
                continue
            if not isinstance(parsed, dict):
                errors.append(f"messages[{msg_idx}].tool_calls[{call_idx}].function.arguments must decode to object")
                continue
            for key in parsed:
                if not isinstance(key, str) or ORNITH_NAME_RE.fullmatch(key) is None:
                    errors.append(f"messages[{msg_idx}].tool_calls[{call_idx}].function.arguments key {key!r} is not Ornith-safe")
    for tool_idx, tool in enumerate(tools or []):
        if not isinstance(tool, dict):
            continue
        function = tool.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if not isinstance(name, str) or ORNITH_NAME_RE.fullmatch(name) is None:
            errors.append(f"tools[{tool_idx}].function.name is not Ornith-safe")
        parameters = function.get("parameters")
        properties = parameters.get("properties") if isinstance(parameters, dict) else None
        if isinstance(properties, dict):
            for key in properties:
                if not isinstance(key, str) or ORNITH_NAME_RE.fullmatch(key) is None:
                    errors.append(f"tools[{tool_idx}].function.parameters.properties key {key!r} is not Ornith-safe")
    return errors


def open_tool_call_ids(messages: list[dict[str, Any]]) -> set[str]:
    open_ids: set[str] = set()
    for message in messages:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                if isinstance(call, dict) and isinstance(call.get("id"), str):
                    open_ids.add(call["id"])
        elif message.get("role") == "tool":
            call_id = message.get("tool_call_id")
            if isinstance(call_id, str):
                open_ids.discard(call_id)
    return open_ids


def drop_orphan_tool_results(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    open_ids: set[str] = set()
    dropped_ids: list[str] = []
    cleaned: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "assistant":
            cleaned.append(message)
            for call in message.get("tool_calls") or []:
                if isinstance(call, dict) and isinstance(call.get("id"), str):
                    open_ids.add(call["id"])
            continue
        if message.get("role") == "tool":
            call_id = message.get("tool_call_id")
            if isinstance(call_id, str) and call_id in open_ids:
                cleaned.append(message)
                open_ids.discard(call_id)
            else:
                dropped_ids.append(str(call_id or ""))
            continue
        cleaned.append(message)
    return cleaned, {
        "openai_orphan_tool_results_dropped": len(dropped_ids),
        "openai_orphan_tool_result_ids_dropped": dropped_ids[:32],
    }


def count_message_tool_calls(messages: list[dict[str, Any]]) -> int:
    return sum(len(message.get("tool_calls") or []) for message in messages if isinstance(message, dict))


def messages_for_chat_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Adapt OpenAI tool-call history to templates that want argument mappings."""
    out: list[dict[str, Any]] = []
    for message in messages:
        copied = dict(message)
        # Map developer role to system for models/tokenizers that don't
        # support the OpenAI developer role natively.
        if copied.get("role") == "developer":
            copied["role"] = "system"
        tool_calls = []
        for call in copied.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            copied_call = dict(call)
            copied_call.pop("translation", None)
            function = copied_call.get("function")
            if isinstance(function, dict):
                copied_function = dict(function)
                arguments = copied_function.get("arguments")
                if isinstance(arguments, str):
                    copied_function["arguments"] = _ornith_safe_argument_mapping(arguments)
                else:
                    copied_function["arguments"] = _ornith_safe_argument_mapping(arguments)
                copied_function["name"] = _ornith_safe_name(copied_function.get("name"), fallback="tool")
                copied_call["function"] = copied_function
            tool_calls.append(copied_call)
        if tool_calls:
            copied["tool_calls"] = tool_calls
        out.append(copied)
    return out


def _template_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, dict) and isinstance(item.get("content"), str):
                parts.append(item["content"])
        return "\n".join(part for part in parts if part)
    return "" if content is None else str(content)


def render_qwen_xml_tool_messages(messages: list[dict[str, Any]]) -> str:
    """Render standalone OpenAI history chunks in the tokenizer's Qwen XML style."""
    rendered: list[str] = []
    in_tool_group = False
    pending_calls: list[str] = []
    for message in messages_for_chat_template(messages):
        role = message.get("role")
        if role not in {"system", "developer", "user", "assistant", "tool"}:
            raise ValueError(f"Qwen renderer cannot represent message role {role!r}")
        content = _template_content_to_text(message.get("content"))
        if role != "tool" and in_tool_group:
            rendered.append("<|im_end|>\n")
            in_tool_group = False
        if role == "system" or role == "developer":
            rendered.append(f"<|im_start|>system\n{content}<|im_end|>\n")
        elif role == "user":
            rendered.append(f"<|im_start|>user\n{content}<|im_end|>\n")
        elif role == "assistant":
            reasoning = message.get("reasoning_content", "")
            if not isinstance(reasoning, str):
                raise ValueError("Qwen reasoning_content must be text")
            rendered.append(f"<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{content}")
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                function = call.get("function")
                if not isinstance(function, dict):
                    continue
                call_id = call.get("id")
                if not isinstance(call_id, str) or not call_id or call_id in pending_calls:
                    raise ValueError("Qwen renderer requires unique tool call IDs")
                pending_calls.append(call_id)
                name = _ornith_safe_name(function.get("name"), fallback="tool")
                rendered.append(f"\n<tool_call>\n<function={name}>\n")
                arguments = function.get("arguments")
                if isinstance(arguments, dict):
                    for arg_name, arg_value in _ornith_safe_argument_mapping(arguments).items():
                        rendered.append(f"<parameter={arg_name}>\n")
                        rendered.append(arg_value if isinstance(arg_value, str) else json.dumps(arg_value, ensure_ascii=False))
                        rendered.append("\n</parameter>\n")
                rendered.append("</function>\n</tool_call>")
            rendered.append("<|im_end|>\n")
        elif role == "tool":
            # This format omits IDs. Only ordered responses preserve identity;
            # rendering out-of-order or orphan results would misattribute them.
            if not pending_calls or message.get("tool_call_id") != pending_calls[0]:
                raise ValueError("Qwen renderer cannot preserve orphan or out-of-order tool result identity")
            pending_calls.pop(0)
            if not in_tool_group:
                rendered.append("<|im_start|>user")
                in_tool_group = True
            rendered.append(f"\n<tool_response>\n{content}\n</tool_response>")
    if in_tool_group:
        rendered.append("<|im_end|>\n")
    return "".join(rendered)


def claude_row_to_openai_messages(row: dict[str, Any], *, row_index: int = 0) -> list[dict[str, Any]]:
    if is_synthetic_claude_row(row):
        return []
    message = row.get("message")
    if not isinstance(message, dict):
        return []
    role = str(message.get("role") or row.get("type") or "").strip().lower()
    if role == "assistant_message":
        role = "assistant"
    content = message.get("content")
    if isinstance(content, str):
        text = content.strip()
        return [{"role": role, "content": text}] if text else []
    if not isinstance(content, list):
        return []

    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    out: list[dict[str, Any]] = []
    for item_idx, item in enumerate(content):
        if isinstance(item, str):
            if item.strip():
                text_parts.append(item.strip())
            continue
        if not isinstance(item, dict):
            continue
        typ = item.get("type")
        if typ == "text" and isinstance(item.get("text"), str):
            if item["text"].strip():
                text_parts.append(item["text"].strip())
        elif typ == "thinking":
            thinking = item.get("thinking", "")
            text_parts.append(f"<thinking>\n{thinking}\n</thinking>")
        elif typ in {"tool_use", "tool_call"}:
            function = item.get("function")
            function_name = function.get("name") if isinstance(function, dict) else None
            name = item.get("name") or function_name or "tool"
            arguments = item.get("input") if "input" in item else item.get("arguments", {})
            call_id = _codex_call_id(item.get("id") or item.get("tool_call_id") or f"call_{row_index}_{item_idx}")
            tool_calls.append(_normalized_tool_call(name, arguments, call_id))
        elif typ in {"tool_result", "tool_response"}:
            call_id = _codex_call_id(item.get("tool_use_id") or item.get("tool_call_id") or item.get("id") or f"call_{row_index}_{item_idx}")
            result = item.get("content") if "content" in item else item.get("result", "")
            tool_msg: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": str(call_id),
                "content": _tool_result_to_text(result),
            }
            if "is_error" in item:
                tool_msg["is_error"] = item["is_error"]
            out.append(tool_msg)
        elif isinstance(item.get("content"), str) and item["content"].strip():
            text_parts.append(item["content"].strip())

    assistant_or_user: dict[str, Any] = {"role": role, "content": "\n".join(text_parts)}
    if tool_calls:
        assistant_or_user["role"] = "assistant"
        assistant_or_user["tool_calls"] = tool_calls
    if assistant_or_user["content"] or assistant_or_user.get("tool_calls"):
        return [assistant_or_user, *out]
    return out


def claude_events_to_openai_messages(events: list[Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for idx, event in enumerate(events):
        row = event.get("row") if isinstance(event, dict) else None
        if isinstance(row, dict):
            messages.extend(claude_row_to_openai_messages(row, row_index=idx))
    return normalize_messages(messages)


def _messages_char_len(messages: list[dict[str, Any]]) -> int:
    return len(json.dumps(messages, ensure_ascii=False))


def iter_claude_event_message_chunks(
    events: list[Any],
    *,
    max_chars: int,
) -> Iterator[tuple[str, list[dict[str, Any]], dict[str, Any]]]:
    chunk_events: list[Any] = []
    chunk_idx = 0
    line_start: int | None = None
    line_end: int | None = None
    event_count = 0
    assistant_turns = 0
    tool_uses = 0
    tool_results = 0

    def flush() -> tuple[str, list[dict[str, Any]], dict[str, Any]] | None:
        nonlocal chunk_events, chunk_idx, line_start, line_end, event_count, assistant_turns, tool_uses, tool_results
        if not chunk_events:
            return None
        messages, cleanup = drop_orphan_tool_results(claude_events_to_openai_messages(chunk_events))
        out = (
            str(chunk_idx),
            messages,
            {
                "chunk_index": chunk_idx,
                "line_start": line_start,
                "line_end": line_end,
                "events": event_count,
                "assistant_turns": assistant_turns,
                "tool_uses": tool_uses,
                "tool_results": tool_results,
                "openai_message_count": len(messages),
                "openai_tool_call_errors": validate_openai_tool_messages(messages),
                **cleanup,
            },
        )
        chunk_events = []
        chunk_idx += 1
        line_start = None
        line_end = None
        event_count = 0
        assistant_turns = 0
        tool_uses = 0
        tool_results = 0
        return out

    for event in events:
        if not isinstance(event, dict):
            continue
        event_messages = claude_events_to_openai_messages([event])
        if not event_messages:
            continue
        chunk_messages = claude_events_to_openai_messages(chunk_events) if chunk_events else []
        keep_with_open_tool_call = bool(open_tool_call_ids(chunk_messages))
        if (
            chunk_events
            and not keep_with_open_tool_call
            and _messages_char_len(claude_events_to_openai_messages([*chunk_events, event])) > max_chars
        ):
            pending = flush()
            if pending is not None:
                yield pending
        chunk_events.append(event)
        event_line = event.get("line")
        if isinstance(event_line, int):
            line_start = event_line if line_start is None else min(line_start, event_line)
            line_end = event_line if line_end is None else max(line_end, event_line)
        row_assistant, row_uses, row_results = _claude_event_counts(event)
        event_count += 1
        assistant_turns += row_assistant
        tool_uses += row_uses
        tool_results += row_results

    pending = flush()
    if pending is not None:
        yield pending


def _normalize_trajectory_messages(trajectory: list[Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for item in trajectory:
        if not isinstance(item, dict):
            continue
        message = dict(item)
        if "content" not in message:
            for key in ("text", "observation", "result"):
                if key in message:
                    message["content"] = message[key]
                    break
        messages.extend(normalize_messages([message]))
    return messages


def _parse_hermes_tool_call_block(block: str, call_idx: int) -> dict[str, Any] | None:
    stripped = block.strip()
    parsed = _maybe_json_mapping(stripped)
    if parsed is not None:
        calls = normalize_tool_calls([{**parsed, "id": parsed.get("id") or f"call_{call_idx}"}])
        return calls[0] if calls else None

    function_match = re.search(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", stripped, flags=re.DOTALL)
    if function_match is None:
        return None
    name = function_match.group(1).strip()
    body = function_match.group(2)
    arguments: dict[str, Any] = {}
    for param_match in re.finditer(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", body, flags=re.DOTALL):
        arguments[param_match.group(1).strip()] = param_match.group(2).strip()
    return {
        "id": f"call_{call_idx}",
        "type": "function",
        "function": {"name": _ornith_safe_name(name, fallback="tool"), "arguments": _ornith_arguments_json(arguments)},
    }


def _normalize_sharegpt_messages(conversations: list[Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    call_idx = 0
    pending_tool_call_ids: list[str] = []
    for item in conversations:
        if not isinstance(item, dict):
            continue
        value = item.get("value") if "value" in item else item.get("content")
        if not isinstance(value, str):
            continue
        from_role = str(item.get("from") or item.get("role") or "").strip().lower()
        role = {"human": "user", "gpt": "assistant", "tool": "tool"}.get(from_role, from_role)
        if role not in {"system", "developer", "user", "assistant", "tool"}:
            role = "user" if not messages else "assistant"

        tool_responses = re.findall(r"<tool_response>\s*(.*?)\s*</tool_response>", value, flags=re.DOTALL)
        if tool_responses:
            for response in tool_responses:
                call_id = pending_tool_call_ids.pop(0) if pending_tool_call_ids else f"call_{call_idx}"
                messages.append({"role": "tool", "tool_call_id": call_id, "content": response.strip()})
            continue

        tool_calls: list[dict[str, Any]] = []
        for block in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", value, flags=re.DOTALL):
            call = _parse_hermes_tool_call_block(block, call_idx)
            if call is None:
                continue
            tool_calls.append(call)
            pending_tool_call_ids.append(call["id"])
            call_idx += 1
        content = re.sub(r"<tool_call>\s*.*?\s*</tool_call>", "", value, flags=re.DOTALL).strip()
        content = re.sub(r"</?think>", "", content).strip()
        message: dict[str, Any] = {"role": "assistant" if tool_calls else role, "content": content}
        if tool_calls:
            message["tool_calls"] = tool_calls
        if message["content"] or message.get("tool_calls"):
            messages.append(message)
    return normalize_messages(messages)


def _otel_attribute_value(attributes: dict[str, Any], dotted_key: str) -> Any:
    if dotted_key in attributes:
        return attributes[dotted_key]
    current: Any = attributes
    for part in dotted_key.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


def _normalize_otel_spans(spans: list[Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for span in spans:
        if not isinstance(span, dict):
            continue
        attributes = span.get("attributes")
        if not isinstance(attributes, dict):
            continue
        for key in ("gen_ai.input.messages", "gen_ai.output.messages"):
            value = _otel_attribute_value(attributes, key)
            parsed = None
            if isinstance(value, str):
                try:
                    parsed = json.loads(value)
                except json.JSONDecodeError:
                    continue
            else:
                parsed = value
            normalized = normalize_messages(parsed)
            if normalized:
                messages.extend(normalized)
    return messages


def extract_magpie_example(row: dict[str, Any], text_field: str | None = None) -> MagpieExample:
    if isinstance(row.get("codex_events"), list):
        items = []
        for event in row["codex_events"]:
            if event.get("type") != "response_item":
                continue
            payload = event.get("payload")
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except json.JSONDecodeError:
                    continue
            if isinstance(payload, dict):
                items.append(payload)
        return extract_magpie_example({"response_items": items, "tools": row.get("tools")})

    if isinstance(row.get("context"), str) and isinstance(row.get("response"), str):
        thinking = row.get("thinking")
        assistant = {"role": "assistant", "content": row["response"]}
        if isinstance(thinking, str) and thinking:
            assistant["reasoning_content"] = thinking
        return MagpieExample(messages=[{"role": "user", "content": row["context"]}, assistant],
                             processor="fable_pool")

    if isinstance(row.get("opencode_messages"), list):
        converted: list[dict[str, Any]] = []
        for entry in row["opencode_messages"]:
            message = entry.get("message", {})
            role = message.get("role")
            if role not in {"user", "assistant"}:
                continue
            blocks = []
            entry_start = len(converted)
            for part in entry.get("parts", []):
                typ = part.get("type")
                if typ == "text":
                    blocks.append({"type": "text", "text": part.get("text", "")})
                elif typ == "reasoning":
                    blocks.append({"type": "thinking", "thinking": part.get("text", "")})
                elif typ == "tool":
                    state = part.get("state") or {}
                    call_id = part.get("callID") or part.get("id") or _stable_call_id("call", part)
                    blocks.append({"type": "tool_use", "id": call_id,
                                   "name": part.get("tool"), "input": state.get("input", {})})
                    # A stored assistant message can contain many sequential
                    # actions. Keep each observation before the next action or
                    # reasoning block rather than grouping all results last.
                    converted.extend(claude_row_to_openai_messages(
                        {"message": {"role": role, "content": blocks}}, row_index=len(converted)))
                    blocks = []
                    if "output" in state or "error" in state:
                        converted.append({"role": "tool", "tool_call_id": _codex_call_id(call_id),
                                        "content": _tool_result_to_text(state.get("output", state.get("error"))),
                                        "status": state.get("status", ""),
                                        "is_error": state.get("status") == "error"})
            if not blocks and len(converted) == entry_start and isinstance(message.get("content"), str):
                blocks.append({"type": "text", "text": message["content"]})
            converted.extend(claude_row_to_openai_messages({"message": {"role": role, "content": blocks}}, row_index=len(converted)))
        return MagpieExample(messages=normalize_messages(converted), processor="opencode_parts")

    codex_source = None
    for key in ("response_items", "items", "input"):
        candidate = row.get(key)
        if looks_like_codex_response_items(candidate):
            codex_source = candidate
            break
    if codex_source is not None:
        codex_items = normalize_codex_response_items(codex_source)
        codex_errors = validate_codex_response_items(codex_items)
        codex_messages = codex_response_items_to_openai_messages(codex_items)
        if codex_messages:
            codex_tools = _extract_tool_definitions_from_codex_items(codex_items)
            return MagpieExample(
                messages=codex_messages,
                tools=codex_tools or None,
                processor="codex_response_items",
                metadata={
                    "codex_response_item_count": len(codex_items),
                    "codex_response_item_errors": codex_errors,
                    "message_count": len(codex_messages),
                    "tool_count": count_message_tool_calls(codex_messages),
                },
            )

    messages = normalize_messages(row.get("messages") or row.get("conversation"))
    tools = normalize_tools(row.get("tools") or row.get("functions") or row.get("available_tools"))
    if messages:
        return MagpieExample(messages=messages, tools=tools or None, processor="messages", metadata={"message_count": len(messages), "tool_count": len(tools)})

    messages_json = row.get("messages_json")
    if isinstance(messages_json, str):
        json_messages = normalize_messages(messages_json)
        if json_messages:
            return MagpieExample(
                messages=json_messages,
                tools=tools or None,
                processor="messages_json",
                metadata={"message_count": len(json_messages), "tool_count": len(tools)},
            )

    trajectory = row.get("trajectory")
    if isinstance(trajectory, list):
        trajectory_messages = _normalize_trajectory_messages(trajectory)
        if trajectory_messages:
            return MagpieExample(
                messages=trajectory_messages,
                tools=tools or None,
                processor="open_swe_trajectory",
                metadata={"message_count": len(trajectory_messages), "tool_count": len(tools)},
            )

    conversations = row.get("conversations")
    if isinstance(conversations, list):
        is_sharegpt = any(isinstance(item, dict) and "from" in item and "value" in item for item in conversations)
        if is_sharegpt:
            sharegpt_messages = _normalize_sharegpt_messages(conversations)
            if sharegpt_messages:
                return MagpieExample(
                    messages=sharegpt_messages,
                    tools=tools or None,
                    processor="hermes_sharegpt",
                    metadata={"message_count": len(sharegpt_messages), "tool_count": len(tools)},
                )
        conversation_messages = normalize_messages(conversations)
        if conversation_messages:
            return MagpieExample(
                messages=conversation_messages,
                tools=tools or None,
                processor="messages",
                metadata={"message_count": len(conversation_messages), "tool_count": len(tools)},
            )

    spans = row.get("spans")
    if isinstance(spans, list):
        otel_messages = _normalize_otel_spans(spans)
        if otel_messages:
            return MagpieExample(
                messages=otel_messages,
                tools=tools or None,
                processor="exgentic_otel",
                metadata={"message_count": len(otel_messages), "tool_count": len(tools), "span_count": len(spans)},
            )

    # Claude trace segment format (from fable5.py ClaudeTraceScanner)
    source_path = row.get("source_path") or row.get("source_file")
    start_line = row.get("start_line")
    end_line = row.get("end_line")
    if source_path and start_line is not None and end_line is not None:
        try:
            with open(source_path) as _sf:
                _seg_lines = _sf.read().splitlines()[start_line:end_line]
            _seg_msgs = []
            for _sl in _seg_lines:
                try:
                    _sj = json.loads(_sl)
                except:
                    continue
                if _sj.get("type") == "user":
                    _md = _sj.get("message", {})
                    _ct = _md.get("content", "")
                    if isinstance(_ct, str) and _ct.strip():
                        _seg_msgs.append({"role": "user", "content": _ct.strip()})
                    elif isinstance(_ct, list):
                        _seg_msgs.append({"role": "user", "content": _ct})
                elif _sj.get("type") == "assistant":
                    _md = _sj.get("message", {})
                    _content_blocks = _md.get("content", [])
                    if isinstance(_content_blocks, list):
                        _seg_msgs.append({"role": "assistant", "content": _content_blocks})
                    elif isinstance(_content_blocks, str) and _content_blocks.strip():
                        _seg_msgs.append({"role": "assistant", "content": [{"type": "text", "text": _content_blocks}]})
            if _seg_msgs:
                _normalized = normalize_messages(_seg_msgs)
                if _normalized:
                    return MagpieExample(
                        messages=_normalized,
                        tools=normalize_tools(row.get("tools") or row.get("available_tools")),
                        processor="claude_trace_segment",
                        metadata={"message_count": len(_normalized), "source_path": source_path},
                    )
        except Exception:
            pass

    events = row.get("events")
    if isinstance(events, list):
        event_messages = claude_events_to_openai_messages(events)
        if event_messages:
            return MagpieExample(
                messages=event_messages,
                processor="claude_events_openai",
                metadata={"event_count": len(events), "message_count": len(event_messages)},
            )
        return MagpieExample(text=render_claude_events(events), processor="claude_events", metadata={"event_count": len(events)})

    query = row.get("query") or row.get("prompt") or row.get("instruction")
    answer = row.get("answer") or row.get("response") or row.get("completion") or row.get("output")
    if isinstance(query, str) and query.strip() and isinstance(answer, str) and answer.strip():
        return MagpieExample(
            messages=[{"role": "user", "content": query.strip()}, {"role": "assistant", "content": answer.strip()}],
            processor="qa_pair",
            metadata={"message_count": 2, "tool_count": 0},
        )

    return MagpieExample(text=extract_text(row, text_field), processor="generic_text", metadata={})


def render_example_for_hash(example: MagpieExample) -> str:
    if example.messages:
        return json.dumps({"messages": example.messages, "tools": example.tools or []}, ensure_ascii=False, sort_keys=True)
    return (example.text or "").strip()


def strip_message_tool_fields(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    stripped: list[dict[str, Any]] = []
    for message in messages:
        out = dict(message)
        out.pop("tool_calls", None)
        out.pop("tool_call_id", None)
        if out.get("role") == "tool":
            out["role"] = "user"
        stripped.append(out)
    return stripped


def render_claude_events(events: list[Any]) -> str:
    parts = []
    for event in events:
        if not isinstance(event, dict):
            continue
        row = event.get("row")
        if not isinstance(row, dict):
            continue
        message = row.get("message")
        if not isinstance(message, dict):
            continue
        role = message.get("role") or row.get("type") or "unknown"
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            parts.append(f"{role}: {content}")
            continue
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            typ = item.get("type")
            if typ == "text" and isinstance(item.get("text"), str):
                parts.append(f"{role}: {item['text']}")
            elif typ == "thinking":
                parts.append(f"{role}: <thinking>")
            elif typ == "tool_use":
                name = item.get("name") or "tool"
                tool_input = item.get("input")
                parts.append(f"{role}: <tool_use name={name}> {json.dumps(tool_input, ensure_ascii=False)}")
            elif typ == "tool_result":
                result = item.get("content")
                if isinstance(result, list):
                    result = json.dumps(result, ensure_ascii=False)
                parts.append(f"{role}: <tool_result> {result}")
    return "\n\n".join(parts)


def render_raw_fable_pool_row(row: dict[str, Any]) -> str:
    parts = []
    source = row.get("source")
    if isinstance(source, str) and source.strip():
        parts.append(f"Source: {source.strip()}")
    context = row.get("context")
    if isinstance(context, str) and context.strip():
        parts.append(f"Context:\n{context.strip()}")
    thinking = row.get("thinking")
    if isinstance(thinking, str) and thinking.strip():
        parts.append(f"Thinking:\n{thinking.strip()}")
    response = row.get("response")
    if isinstance(response, str) and response.strip():
        parts.append(f"Response:\n{response.strip()}")
    return "\n\n".join(parts)


def is_bad_raw_fable_pool_text(text: str) -> bool:
    lower = text.lower()
    return "<synthetic>" in text or "synthetic compression" in lower


def is_synthetic_claude_row(row: dict[str, Any]) -> bool:
    message = row.get("message")
    return isinstance(message, dict) and message.get("model") == "<synthetic>"


def render_claude_row(row: dict[str, Any]) -> str:
    if is_synthetic_claude_row(row):
        return ""
    message = row.get("message")
    if not isinstance(message, dict):
        return ""
    role = message.get("role") or row.get("type") or "unknown"
    content = message.get("content")
    if isinstance(content, str):
        content = content.strip()
        return f"{role}: {content}" if content else ""
    if not isinstance(content, list):
        return ""
    parts = []
    for item in content:
        if not isinstance(item, dict):
            continue
        typ = item.get("type")
        if typ == "text" and isinstance(item.get("text"), str) and item["text"].strip():
            parts.append(f"{role}: {item['text'].strip()}")
        elif typ == "thinking":
            parts.append(f"{role}: <thinking>")
        elif typ == "tool_use":
            name = item.get("name") or "tool"
            tool_input = item.get("input")
            parts.append(f"{role}: <tool_use name={name}> {json.dumps(tool_input, ensure_ascii=False)}")
        elif typ == "tool_result":
            result = item.get("content")
            if isinstance(result, list):
                result = json.dumps(result, ensure_ascii=False)
            if isinstance(result, str):
                result = result.strip()
            parts.append(f"{role}: <tool_result> {result}")
    return "\n\n".join(part for part in parts if part)


def iter_claude_trace_texts(path: Path, *, max_chars: int) -> Iterator[tuple[str, str, dict[str, Any]]]:
    candidates = [path] if path.is_file() else sorted(path.rglob("*.jsonl"))
    for file_path in candidates:
        parts: list[str] = []
        chunk_idx = 0
        row_count = 0
        synthetic_rows = 0
        assistant_turns = 0
        tool_uses = 0
        tool_results = 0
        for row_idx, row in enumerate(read_jsonl(file_path)):
            if is_synthetic_claude_row(row):
                synthetic_rows += 1
                continue
            rendered = render_claude_row(row)
            if not rendered:
                continue
            message = row.get("message")
            row_assistant_turns = 0
            row_tool_uses = 0
            row_tool_results = 0
            if isinstance(message, dict):
                if message.get("role") == "assistant":
                    row_assistant_turns = 1
                content = message.get("content")
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "tool_use":
                            row_tool_uses += 1
                        elif isinstance(item, dict) and item.get("type") == "tool_result":
                            row_tool_results += 1
            if len(rendered) > max_chars:
                if parts:
                    text = "\n\n".join(parts)
                    yield (
                        f"{file_path}:{chunk_idx}",
                        text,
                        {
                            "file": str(file_path),
                            "chunk_index": chunk_idx,
                            "rows": row_count,
                            "synthetic_rows_skipped": synthetic_rows,
                            "assistant_turns": assistant_turns,
                            "tool_uses": tool_uses,
                            "tool_results": tool_results,
                        },
                    )
                    parts = []
                    chunk_idx += 1
                    row_count = 0
                    assistant_turns = 0
                    tool_uses = 0
                    tool_results = 0
                for offset in range(0, len(rendered), max_chars):
                    piece = rendered[offset : offset + max_chars]
                    yield (
                        f"{file_path}:{chunk_idx}",
                        piece,
                        {
                            "file": str(file_path),
                            "chunk_index": chunk_idx,
                            "rows": 1 if offset == 0 else 0,
                            "synthetic_rows_skipped": synthetic_rows,
                            "assistant_turns": row_assistant_turns if offset == 0 else 0,
                            "tool_uses": row_tool_uses if offset == 0 else 0,
                            "tool_results": row_tool_results if offset == 0 else 0,
                            "split_oversized_row": True,
                        },
                    )
                    chunk_idx += 1
                continue
            if parts and sum(len(part) for part in parts) + len(rendered) > max_chars:
                text = "\n\n".join(parts)
                yield (
                    f"{file_path}:{chunk_idx}",
                    text,
                    {
                        "file": str(file_path),
                        "chunk_index": chunk_idx,
                        "rows": row_count,
                        "synthetic_rows_skipped": synthetic_rows,
                        "assistant_turns": assistant_turns,
                        "tool_uses": tool_uses,
                        "tool_results": tool_results,
                    },
                )
                parts = []
                chunk_idx += 1
                row_count = 0
                assistant_turns = 0
                tool_uses = 0
                tool_results = 0
            parts.append(rendered)
            row_count += 1
            assistant_turns += row_assistant_turns
            tool_uses += row_tool_uses
            tool_results += row_tool_results
        if parts:
            text = "\n\n".join(parts)
            yield (
                f"{file_path}:{chunk_idx}",
                text,
                {
                    "file": str(file_path),
                    "chunk_index": chunk_idx,
                    "rows": row_count,
                    "synthetic_rows_skipped": synthetic_rows,
                    "assistant_turns": assistant_turns,
                    "tool_uses": tool_uses,
                    "tool_results": tool_results,
                },
            )


def iter_claude_trace_message_chunks(
    path: Path,
    *,
    max_chars: int,
) -> Iterator[tuple[str, list[dict[str, Any]], dict[str, Any]]]:
    candidates = [path] if path.is_file() else sorted(path.rglob("*.jsonl"))
    for file_path in candidates:
        chunk_rows: list[dict[str, Any]] = []
        chunk_idx = 0
        row_count = 0
        synthetic_rows = 0
        assistant_turns = 0
        tool_uses = 0
        tool_results = 0

        def flush() -> tuple[str, list[dict[str, Any]], dict[str, Any]] | None:
            nonlocal chunk_rows, chunk_idx, row_count, assistant_turns, tool_uses, tool_results
            if not chunk_rows:
                return None
            messages: list[dict[str, Any]] = []
            for msg_idx, chunk_row in enumerate(chunk_rows):
                messages.extend(claude_row_to_openai_messages(chunk_row, row_index=msg_idx))
            messages, cleanup = drop_orphan_tool_results(normalize_messages(messages))
            out = (
                f"{file_path}:{chunk_idx}",
                messages,
                {
                    "file": str(file_path),
                    "chunk_index": chunk_idx,
                    "rows": row_count,
                    "synthetic_rows_skipped": synthetic_rows,
                    "assistant_turns": assistant_turns,
                    "tool_uses": tool_uses,
                    "tool_results": tool_results,
                    "openai_message_count": len(messages),
                    "openai_tool_call_errors": validate_openai_tool_messages(messages),
                    **cleanup,
                },
            )
            chunk_rows = []
            chunk_idx += 1
            row_count = 0
            assistant_turns = 0
            tool_uses = 0
            tool_results = 0
            return out

        for row_idx, row in enumerate(read_jsonl(file_path)):
            if is_synthetic_claude_row(row):
                synthetic_rows += 1
                continue
            row_messages = claude_row_to_openai_messages(row, row_index=row_idx)
            if not row_messages:
                continue
            if chunk_rows:
                candidate_messages: list[dict[str, Any]] = []
                for msg_idx, chunk_row in enumerate([*chunk_rows, row]):
                    candidate_messages.extend(claude_row_to_openai_messages(chunk_row, row_index=msg_idx))
                chunk_messages: list[dict[str, Any]] = []
                for msg_idx, chunk_row in enumerate(chunk_rows):
                    chunk_messages.extend(claude_row_to_openai_messages(chunk_row, row_index=msg_idx))
                keep_with_open_tool_call = bool(open_tool_call_ids(normalize_messages(chunk_messages)))
                if not keep_with_open_tool_call and _messages_char_len(normalize_messages(candidate_messages)) > max_chars:
                    pending = flush()
                    if pending is not None:
                        yield pending
            chunk_rows.append(row)
            row_assistant_turns = 0
            row_tool_uses = 0
            row_tool_results = 0
            message = row.get("message")
            if isinstance(message, dict):
                if message.get("role") == "assistant":
                    row_assistant_turns = 1
                content = message.get("content")
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "tool_use":
                            row_tool_uses += 1
                        elif isinstance(item, dict) and item.get("type") == "tool_result":
                            row_tool_results += 1
            row_count += 1
            assistant_turns += row_assistant_turns
            tool_uses += row_tool_uses
            tool_results += row_tool_results

        pending = flush()
        if pending is not None:
            yield pending


def _claude_event_counts(event: dict[str, Any]) -> tuple[int, int, int]:
    row = event.get("row")
    if not isinstance(row, dict):
        return 0, 0, 0
    message = row.get("message")
    if not isinstance(message, dict):
        return 0, 0, 0
    assistant_turns = 1 if message.get("role") == "assistant" else 0
    tool_uses = 0
    tool_results = 0
    content = message.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "tool_use":
                tool_uses += 1
            elif isinstance(item, dict) and item.get("type") == "tool_result":
                tool_results += 1
    return assistant_turns, tool_uses, tool_results


def iter_claude_event_texts(
    events: list[Any],
    *,
    max_chars: int,
) -> Iterator[tuple[str, str, dict[str, Any]]]:
    parts: list[str] = []
    chunk_idx = 0
    line_start: int | None = None
    line_end: int | None = None
    event_count = 0
    assistant_turns = 0
    tool_uses = 0
    tool_results = 0

    def flush() -> tuple[str, str, dict[str, Any]] | None:
        nonlocal parts, chunk_idx, line_start, line_end, event_count, assistant_turns, tool_uses, tool_results
        if not parts:
            return None
        out = (
            str(chunk_idx),
            "\n\n".join(parts),
            {
                "chunk_index": chunk_idx,
                "line_start": line_start,
                "line_end": line_end,
                "events": event_count,
                "assistant_turns": assistant_turns,
                "tool_uses": tool_uses,
                "tool_results": tool_results,
            },
        )
        parts = []
        chunk_idx += 1
        line_start = None
        line_end = None
        event_count = 0
        assistant_turns = 0
        tool_uses = 0
        tool_results = 0
        return out

    for event in events:
        if not isinstance(event, dict):
            continue
        rendered = render_claude_events([event])
        if not rendered:
            continue
        event_line = event.get("line")
        row_assistant, row_uses, row_results = _claude_event_counts(event)
        if len(rendered) > max_chars:
            pending = flush()
            if pending is not None:
                yield pending
            for offset in range(0, len(rendered), max_chars):
                piece = rendered[offset : offset + max_chars]
                yield (
                    str(chunk_idx),
                    piece,
                    {
                        "chunk_index": chunk_idx,
                        "line_start": event_line,
                        "line_end": event_line,
                        "events": 1 if offset == 0 else 0,
                        "assistant_turns": row_assistant if offset == 0 else 0,
                        "tool_uses": row_uses if offset == 0 else 0,
                        "tool_results": row_results if offset == 0 else 0,
                        "split_oversized_event": True,
                    },
                )
                chunk_idx += 1
            continue
        if parts and sum(len(part) for part in parts) + len(rendered) > max_chars:
            pending = flush()
            if pending is not None:
                yield pending
        parts.append(rendered)
        if isinstance(event_line, int):
            line_start = event_line if line_start is None else min(line_start, event_line)
            line_end = event_line if line_end is None else max(line_end, event_line)
        event_count += 1
        assistant_turns += row_assistant
        tool_uses += row_uses
        tool_results += row_results

    pending = flush()
    if pending is not None:
        yield pending


def chunk_char_budget_for_token_window(max_seq_len: int | None, *, multiplier: int = 12) -> int:
    """Large enough to avoid premature trace cuts, bounded enough for tokenizer calls."""
    base = int(max_seq_len or 16_384)
    return max(32_768, base * multiplier)


def extract_text(row: dict[str, Any], text_field: str | None = None) -> str:
    events = row.get("events")
    if isinstance(events, list):
        return render_claude_events(events)
    pi2_fields = ("context", "question", "llm_generated_reasoning_traces", "final_answer_sql")
    if any(isinstance(row.get(key), str) and row[key].strip() for key in pi2_fields):
        labels = {
            "context": "Context",
            "question": "Question",
            "llm_generated_reasoning_traces": "Reasoning",
            "final_answer_sql": "Answer",
        }
        return "\n\n".join(
            f"{labels[key]}:\n{row[key].strip()}"
            for key in pi2_fields
            if isinstance(row.get(key), str) and row[key].strip()
        )
    if text_field and isinstance(row.get(text_field), str):
        return row[text_field]
    for key in ("text", "content", "prompt", "response", "completion", "messages"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
        if key == "messages" and isinstance(value, list):
            return render_messages(value)
    parts = []
    for key, value in sorted(row.items()):
        if isinstance(value, str) and value.strip():
            parts.append(f"{key}: {value}")
    return "\n\n".join(parts)


def normalize_pretokenized_row(
    row: dict[str, Any],
    *,
    source: MagpieSource,
    original_id: str,
    max_seq_len: int | None,
) -> dict[str, Any] | None:
    ids = list(row["input_ids"])
    if not ids:
        return None
    attention_mask = row.get("attention_mask")
    if not isinstance(attention_mask, list):
        attention_mask = [1] * len(ids)
    else:
        attention_mask = list(attention_mask[: len(ids)])
    labels = row.get("labels")
    if not isinstance(labels, list):
        labels = [-100] * len(ids)
    else:
        labels = list(labels[: len(ids)])
    sha = str(row.get("sha16") or sha16_text(json.dumps(ids[:256])))
    return {
        "input_ids": ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "source": source.name,
        "bucket": source.bucket,
        "split": "calibration",
        "row_id": f"{source.name}:{original_id}",
        "seq_len": len(ids),
        "sha16": sha,
        "magpie": {
            "source": source.name,
            "bucket": source.bucket,
            "source_path": source.path,
            "source_revision": source.revision,
            "original_id": original_id,
        },
    }


def clip_text_for_tokenizer(text: str, *, max_seq_len: int | None) -> tuple[str, dict[str, Any]]:
    original_chars = len(text)
    if not max_seq_len:
        return text, {"text_char_len": original_chars, "text_was_preclipped": False}
    max_chars = max(4096, int(max_seq_len) * 8)
    if original_chars <= max_chars:
        return text, {"text_char_len": original_chars, "text_was_preclipped": False}
    marker = "\n\n[... clipped for calibration tokenization ...]\n\n"
    side = max(1, (max_chars - len(marker)) // 2)
    clipped = text[:side].rstrip() + marker + text[-side:].lstrip()
    return clipped, {
        "text_char_len": original_chars,
        "text_preclip_char_len": len(clipped),
        "text_was_preclipped": True,
    }


def tokenize_text_row(
    text: str,
    *,
    tokenizer: Any,
    source: MagpieSource,
    original_id: str,
    max_seq_len: int | None,
) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    text_stats = {"text_char_len": len(text), "text_was_preclipped": False}
    encoded = tokenizer(text, add_special_tokens=True, truncation=False, max_length=None)
    ids = list(encoded["input_ids"])
    if not ids:
        return None
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": [-100] * len(ids),
        "source": source.name,
        "bucket": source.bucket,
        "split": "calibration",
        "row_id": f"{source.name}:{original_id}",
        "seq_len": len(ids),
        "sha16": sha16_text(text),
        "magpie": {
            "source": source.name,
            "bucket": source.bucket,
            "source_path": source.path,
            "source_revision": source.revision,
            "original_id": original_id,
            "processor": "text",
            "render_kind": "text",
            **text_stats,
        },
    }


def tokenize_magpie_example(
    example: MagpieExample,
    *,
    tokenizer: Any,
    source: MagpieSource,
    original_id: str,
    max_seq_len: int | None,
    anonymize: bool = False,
    allow_lossy_tool_fallback: bool = False,
) -> dict[str, Any] | None:
    if anonymize and example.messages:
        from dataclasses import replace
        from stratum.data.anonymize import anonymize_messages

        example = replace(example, messages=anonymize_messages(example.messages))
    rendered = render_example_for_hash(example)
    if not rendered:
        return None
    template_errors = (TypeError, ValueError)
    text_stats: dict[str, Any]
    if example.messages and hasattr(tokenizer, "apply_chat_template"):
        tool_definition_count = len(example.tools or [])
        message_tool_call_count = count_message_tool_calls(example.messages)
        tool_count = tool_definition_count + message_tool_call_count
        has_tool_history = bool(tool_count or any(m.get("role") == "tool" for m in example.messages))
        ornith_tool_errors = validate_ornith_tool_messages(example.messages, example.tools)
        if ornith_tool_errors:
            raise RuntimeError(
                f"{source.name}:{original_id}: invalid Ornith tool-call shape after normalization: "
                f"{ornith_tool_errors[:8]}"
            )
        tool_count_rendered = tool_count
        tool_template_error: str | None = None
        try:
            encoded = tokenizer.apply_chat_template(
                messages_for_chat_template(example.messages),
                tools=example.tools,
                tokenize=True,
                add_generation_prompt=False,
                truncation=False,
            )
            visible_reasoning = [m["reasoning_content"] for m in example.messages
                                 if isinstance(m.get("reasoning_content"), str) and m["reasoning_content"]]
            if visible_reasoning:
                # Successful tokenization alone cannot prove the template used
                # reasoning_content. Several templates silently ignore it.
                try:
                    preview = tokenizer.apply_chat_template(
                        messages_for_chat_template(example.messages), tools=example.tools,
                        tokenize=False, add_generation_prompt=False, truncation=False,
                    )
                except Exception as preview_exc:
                    raise RuntimeError(f"{source.name}:{original_id}: cannot verify visible reasoning in chat template") from preview_exc
                if not isinstance(preview, str) or any(text not in preview for text in visible_reasoning):
                    raise RuntimeError(f"{source.name}:{original_id}: chat template omitted visible reasoning; refusing lossy tokenization")
        except Exception as exc:
            if not isinstance(exc, template_errors) and exc.__class__.__name__ != "TemplateError":
                raise
            tool_template_error = str(exc)[:300]
            if has_tool_history and not example.tools and "No user query found in messages." in tool_template_error:
                text = render_qwen_xml_tool_messages(example.messages)
                encoded = tokenizer(text, add_special_tokens=False, truncation=False, max_length=None)
                ids = list(encoded["input_ids"])
                if not ids:
                    return None
                metadata = example.metadata or {}
                return {
                    "input_ids": ids,
                    "attention_mask": [1] * len(ids),
                    "labels": [-100] * len(ids),
                    "source": source.name,
                    "bucket": source.bucket,
                    "split": "calibration",
                    "row_id": f"{source.name}:{original_id}",
                    "seq_len": len(ids),
                    "sha16": sha16_text(rendered),
                    "magpie": {
                        "source": source.name,
                        "bucket": source.bucket,
                        "source_path": source.path,
                        "source_revision": source.revision,
                        "original_id": original_id,
                        "processor": example.processor,
                        "render_kind": "manual_qwen_xml_tool_template",
                        "manual_tool_template_reason": tool_template_error,
                        "message_count": len(example.messages),
                        "tool_count": tool_count,
                        "tool_definition_count": tool_definition_count,
                        "message_tool_call_count": message_tool_call_count,
                        "tool_count_rendered": tool_count,
                        "tool_count_dropped": 0,
                        "text_char_len": len(rendered),
                        "text_was_preclipped": False,
                        **metadata,
                    },
                }
            if has_tool_history and not allow_lossy_tool_fallback:
                raise RuntimeError(
                    f"{source.name}:{original_id}: chat template rejected tool history; "
                    "refusing to strip actions or schemas. "
                    f"Original error: {tool_template_error}"
                ) from exc
            if tool_count:
                tool_count_rendered = 0
            stripped_messages = strip_message_tool_fields(example.messages)
            try:
                encoded = tokenizer.apply_chat_template(
                    stripped_messages,
                    tools=None,
                    tokenize=True,
                    add_generation_prompt=False,
                    truncation=False,
                )
            except Exception as stripped_exc:
                if not isinstance(stripped_exc, template_errors) and stripped_exc.__class__.__name__ != "TemplateError":
                    raise
                text = render_messages(stripped_messages)
                text_stats = {"text_char_len": len(text), "text_was_preclipped": False}
                encoded = tokenizer(text, add_special_tokens=True, truncation=False, max_length=None)
                ids = list(encoded["input_ids"])
                text_stats.update(
                    {
                        "processor": example.processor,
                        "render_kind": "text_after_chat_template_error",
                        "message_count": len(example.messages),
                        "tool_count": tool_count,
                        "tool_definition_count": tool_definition_count,
                        "message_tool_call_count": message_tool_call_count,
                        "tool_count_rendered": 0,
                        "tool_count_dropped": tool_count,
                        "tool_template_error": tool_template_error,
                        "message_tool_template_error": str(stripped_exc)[:300],
                    }
                )
                if not ids:
                    return None
                metadata = example.metadata or {}
                return {
                    "input_ids": ids,
                    "attention_mask": [1] * len(ids),
                    "labels": [-100] * len(ids),
                    "source": source.name,
                    "bucket": source.bucket,
                    "split": "calibration",
                    "row_id": f"{source.name}:{original_id}",
                    "seq_len": len(ids),
                    "sha16": sha16_text(rendered),
                    "magpie": {
                        "source": source.name,
                        "bucket": source.bucket,
                        "source_path": source.path,
                        "source_revision": source.revision,
                        "original_id": original_id,
                        **text_stats,
                        **metadata,
                    },
                }
        ids_obj = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
        if isinstance(ids_obj, list) and ids_obj and isinstance(ids_obj[0], list):
            ids_obj = ids_obj[0]
        ids = list(ids_obj)
        text_stats = {
            "processor": example.processor,
            "render_kind": "chat_template",
            "message_count": len(example.messages),
            "tool_count": tool_count,
            "tool_definition_count": tool_definition_count,
            "message_tool_call_count": message_tool_call_count,
            "tool_count_rendered": tool_count_rendered,
            "tool_count_dropped": tool_count - tool_count_rendered,
            "text_char_len": len(rendered),
            "text_was_preclipped": False,
        }
        if tool_template_error:
            text_stats["tool_template_error"] = tool_template_error
    else:
        text = rendered if example.text is None else example.text
        text_stats = {"text_char_len": len(text), "text_was_preclipped": False}
        encoded = tokenizer(text, add_special_tokens=True, truncation=False, max_length=None)
        ids = list(encoded["input_ids"])
        text_stats.update({"processor": example.processor, "render_kind": "text"})
    if not ids:
        return None
    metadata = example.metadata or {}
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": [-100] * len(ids),
        "source": source.name,
        "bucket": source.bucket,
        "split": "calibration",
        "row_id": f"{source.name}:{original_id}",
        "seq_len": len(ids),
        "sha16": sha16_text(rendered),
        "magpie": {
            "source": source.name,
            "bucket": source.bucket,
            "source_path": source.path,
            "source_revision": source.revision,
            "original_id": original_id,
            **text_stats,
            **metadata,
        },
    }


def split_tokenized_row(
    row: dict[str, Any],
    *,
    max_seq_len: int | None,
    overlap_tokens: int = 256,
) -> list[dict[str, Any]]:
    if not max_seq_len or max_seq_len <= 0:
        return [row]
    ids = row.get("input_ids")
    if not isinstance(ids, list) or len(ids) <= max_seq_len:
        return [row]
    stride = max(1, max_seq_len - max(0, min(overlap_tokens, max_seq_len // 2)))
    windows: list[dict[str, Any]] = []
    total = len(ids)
    deduped_starts: list[int] = []
    start = 0
    while start + max_seq_len < total:
        deduped_starts.append(start)
        start += stride
    final_start = max(0, total - max_seq_len)
    if not deduped_starts:
        deduped_starts.append(final_start)
    elif final_start > deduped_starts[-1]:
        if final_start - deduped_starts[-1] < max(1, overlap_tokens):
            deduped_starts[-1] = final_start
        else:
            deduped_starts.append(final_start)
    attention = row.get("attention_mask")
    labels = row.get("labels")
    for window_idx, start in enumerate(deduped_starts):
        end = min(total, start + max_seq_len)
        out = dict(row)
        out["input_ids"] = ids[start:end]
        out["attention_mask"] = (
            attention[start:end]
            if isinstance(attention, list) and len(attention) >= end
            else [1] * (end - start)
        )
        out["labels"] = (
            labels[start:end]
            if isinstance(labels, list) and len(labels) >= end
            else [-100] * (end - start)
        )
        base_row_id = str(row.get("row_id") or "")
        out["row_id"] = f"{base_row_id}:window-{window_idx:04d}-of-{len(deduped_starts):04d}"
        out["seq_len"] = end - start
        out["sha16"] = sha16_text(json.dumps(ids[start:end]))
        magpie = dict(row.get("magpie") or {})
        magpie["window"] = {
            "index": window_idx,
            "count": len(deduped_starts),
            "start_token": start,
            "end_token": end,
            "source_seq_len": total,
            "overlap_tokens": overlap_tokens,
        }
        magpie["sequence_was_windowed"] = True
        out["magpie"] = magpie
        windows.append(out)
    return windows


def select_rows(rows: Iterable[dict[str, Any]], *, count: int, seed: int, prefer_long: bool) -> list[dict[str, Any]]:
    pool = list(rows)
    if count <= 0 or len(pool) <= count:
        return pool
    rng = random.Random(seed)
    rng.shuffle(pool)
    if prefer_long:
        pool.sort(key=lambda row: (int(row.get("seq_len") or 0), str(row.get("sha16") or "")), reverse=True)
    return pool[:count]


class BoundedRowSelector:
    def __init__(self, *, count: int, seed: int, prefer_long: bool):
        self.count = max(0, int(count))
        self.prefer_long = prefer_long
        self.rng = random.Random(seed)
        self.seen = 0
        self._rows: list[dict[str, Any]] = []
        self._heap: list[tuple[int, str, int, dict[str, Any]]] = []

    def add(self, row: dict[str, Any]) -> None:
        self.seen += 1
        if self.count <= 0:
            self._rows.append(row)
            return
        if self.prefer_long:
            key = (int(row.get("seq_len") or 0), str(row.get("sha16") or ""), self.seen)
            item = (*key, row)
            if len(self._heap) < self.count:
                heapq.heappush(self._heap, item)
            elif key > self._heap[0][:3]:
                heapq.heapreplace(self._heap, item)
            return
        if len(self._rows) < self.count:
            self._rows.append(row)
            return
        replacement = self.rng.randrange(self.seen)
        if replacement < self.count:
            self._rows[replacement] = row

    def add_many(self, rows: Iterable[dict[str, Any]]) -> None:
        for row in rows:
            self.add(row)

    def selected(self) -> list[dict[str, Any]]:
        if self.prefer_long and self.count > 0:
            return [
                item[3]
                for item in sorted(
                    self._heap,
                    key=lambda item: (item[0], item[1], item[2]),
                    reverse=True,
                )
            ]
        return list(self._rows)


def select_text_candidates(
    rows: Iterable[tuple[str, str, dict[str, Any]]],
    *,
    count: int,
    seed: int,
    prefer_long: bool,
) -> list[tuple[str, str, dict[str, Any]]]:
    pool = list(rows)
    if count <= 0 or len(pool) <= count:
        return pool
    rng = random.Random(seed)
    rng.shuffle(pool)
    if prefer_long:
        pool.sort(key=lambda item: (len(item[1]), sha16_text(item[1])), reverse=True)
    return pool[:count]


def select_message_candidates(
    rows: Iterable[tuple[str, list[dict[str, Any]], dict[str, Any]]],
    *,
    count: int,
    seed: int,
    prefer_long: bool,
) -> list[tuple[str, list[dict[str, Any]], dict[str, Any]]]:
    pool = list(rows)
    if count <= 0 or len(pool) <= count:
        return pool
    rng = random.Random(seed)
    rng.shuffle(pool)
    if prefer_long:
        pool.sort(key=lambda item: (_messages_char_len(item[1]), sha16_text(json.dumps(item[1], sort_keys=True))), reverse=True)
    return pool[:count]


def select_raw_fable_pool_candidates(
    rows: Iterable[tuple[str, str, dict[str, Any]]],
    *,
    count: int,
    seed: int,
) -> list[tuple[str, str, dict[str, Any]]]:
    pool = list(rows)
    if count <= 0:
        return pool
    rng = random.Random(seed)
    rng.shuffle(pool)

    def score(item: tuple[str, str, dict[str, Any]]) -> tuple[int, int, int, str]:
        _, text, metadata = item
        raw_pool = metadata.get("raw_pool", {})
        source_name = str(raw_pool.get("source") or "")
        has_thinking = bool(raw_pool.get("has_thinking"))
        has_response = bool(raw_pool.get("has_response"))
        has_context = bool(raw_pool.get("has_context"))
        source_rank = RAW_FABLE_POOL_SOURCE_RANK.get(source_name, 99)
        quality = (10_000 if has_thinking else 0) + (1_000 if has_response else 0) + (100 if has_context else 0)
        return (quality, -source_rank, len(text), sha16_text(text))

    pool.sort(key=score, reverse=True)
    return pool[:count] if len(pool) > count else pool


def build_local_source_rows(
    source: MagpieSource,
    *,
    tokenizer: Any | None,
    max_seq_len: int | None,
    seed: int,
    require_tokenizer_for_text: bool = True,
    anonymize: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = Path(source.path)
    if not path.exists():
        return [], {"source": source.name, "status": "missing", "path": str(path)}
    raw_rows: list[dict[str, Any]] = []
    skipped_rows = 0
    filtered_rows = 0
    candidate_rows: int | None = None
    if source.kind == "local_raw_fable_pool":
        if tokenizer is None and require_tokenizer_for_text:
            return [], {"source": source.name, "status": "needs_tokenizer", "path": str(path)}
        candidates: list[tuple[str, str, dict[str, Any]]] = []
        seen_content: dict[str, tuple[str, str, dict[str, Any]]] = {}
        for row_idx, row in enumerate(read_jsonl(path)):
            raw_source = str(row.get("source") or "")
            if raw_source not in RAW_FABLE_POOL_SOURCES:
                skipped_rows += 1
                continue
            original_id = str(row.get("row_id") or row.get("id") or f"{path}:{row_idx}")
            text = render_raw_fable_pool_row(row)
            if is_bad_raw_fable_pool_text(text):
                filtered_rows += 1
                continue
            thinking = str(row.get("thinking") or "").strip()
            dedupe_key = sha16_text(thinking if thinking else text)
            candidate = (
                original_id,
                text,
                {
                    "raw_pool": {
                        "source": raw_source,
                        "has_context": bool(str(row.get("context") or "").strip()),
                        "has_thinking": bool(thinking),
                        "has_response": bool(str(row.get("response") or "").strip()),
                        "dedupe_key": dedupe_key,
                    }
                },
            )
            existing = seen_content.get(dedupe_key)
            if existing is None:
                seen_content[dedupe_key] = candidate
                continue
            existing_source = existing[2].get("raw_pool", {}).get("source")
            if RAW_FABLE_POOL_SOURCE_RANK.get(raw_source, 99) < RAW_FABLE_POOL_SOURCE_RANK.get(str(existing_source), 99):
                seen_content[dedupe_key] = candidate
        candidates = list(seen_content.values())
        selected_candidates = select_raw_fable_pool_candidates(
            candidates,
            count=int(source.count or len(candidates)),
            seed=seed,
        )
        candidate_rows = len(candidates)
        for original_id, text, metadata in selected_candidates:
            norm = (
                tokenize_text_row(
                    text,
                    tokenizer=tokenizer,
                    source=source,
                    original_id=original_id,
                    max_seq_len=max_seq_len,
                )
                if tokenizer is not None
                else None
            )
            if norm is not None:
                norm["magpie"].update(metadata)
                raw_rows.extend(split_tokenized_row(norm, max_seq_len=max_seq_len))
    elif source.kind == "local_claude_segment_scan":
        if tokenizer is None and require_tokenizer_for_text:
            return [], {"source": source.name, "status": "needs_tokenizer", "path": str(path)}
        from stratum.data.fable5 import ClaudeTraceScanner, export_claude_segment

        segments = ClaudeTraceScanner().scan_project_dirs([path] if path.is_dir() else [path.parent])
        candidates: list[tuple[str, list[dict[str, Any]], dict[str, Any]]] = []
        for segment in segments:
            if path.is_file() and Path(segment.source_file) != path:
                continue
            exported = export_claude_segment(segment)
            max_chars = chunk_char_budget_for_token_window(max_seq_len)
            for chunk_id, messages, provenance in iter_claude_event_message_chunks(exported["events"], max_chars=max_chars):
                errors = provenance.get("openai_tool_call_errors") or []
                if errors:
                    raise RuntimeError(f"{source.name}:{exported['id']}:{chunk_id}: invalid OpenAI tool-call shape: {errors}")
                candidates.append(
                    (
                        f"{exported['id']}:{chunk_id}",
                        messages,
                        {
                            "claude_segment": {
                                "source_path": exported["source_path"],
                                "session_id": exported["session_id"],
                                "start_line": exported["start_line"],
                                "end_line": exported["end_line"],
                                "context_start_line": exported["context_start_line"],
                                "context_end_line": exported["context_end_line"],
                                "model_evidence_count": exported["model_evidence_count"],
                                "tool_names": exported["tool_names"],
                                "tool_uses": exported["tool_uses"],
                                "tool_results": exported["tool_results"],
                                "events": len(exported["events"]),
                                "chunk": provenance,
                            }
                        },
                    )
                )
        selected_candidates = select_message_candidates(
            candidates,
            count=int(source.count or len(candidates)),
            seed=seed,
            prefer_long=source.bucket in {"curated_fable5", "local_high_quality", "long_context_reasoning"},
        )
        candidate_rows = len(candidates)
        for original_id, messages, metadata in selected_candidates:
            norm = (
                tokenize_magpie_example(
                    MagpieExample(
                        messages=messages,
                        processor="claude_segment_openai",
                        metadata={
                            "message_count": len(messages),
                            "tool_count": sum(len(message.get("tool_calls") or []) for message in messages),
                        },
                    ),
                    tokenizer=tokenizer,
                    source=source,
                    original_id=original_id,
                    max_seq_len=max_seq_len,
                    anonymize=anonymize,
                )
                if tokenizer is not None
                else None
            )
            if norm is not None:
                norm["magpie"].update(metadata)
                raw_rows.extend(split_tokenized_row(norm, max_seq_len=max_seq_len))
    elif source.kind == "local_claude_trace_jsonl":
        if tokenizer is None and require_tokenizer_for_text:
            return [], {"source": source.name, "status": "needs_tokenizer", "path": str(path)}
        max_chars = chunk_char_budget_for_token_window(max_seq_len)
        candidates: list[tuple[str, list[dict[str, Any]], dict[str, Any]]] = []
        for original_id, messages, provenance in iter_claude_trace_message_chunks(path, max_chars=max_chars):
            errors = provenance.get("openai_tool_call_errors") or []
            if errors:
                raise RuntimeError(f"{source.name}:{original_id}: invalid OpenAI tool-call shape: {errors}")
            candidates.append((original_id, messages, {"claude_trace": provenance}))
        selected_candidates = select_message_candidates(
            candidates,
            count=int(source.count or len(candidates)),
            seed=seed,
            prefer_long=source.bucket in {"curated_fable5", "local_high_quality", "long_context_reasoning"},
        )
        candidate_rows = len(candidates)
        for original_id, messages, metadata in selected_candidates:
            norm = (
                tokenize_magpie_example(
                    MagpieExample(
                        messages=messages,
                        processor="claude_trace_openai",
                        metadata={
                            "message_count": len(messages),
                            "tool_count": sum(len(message.get("tool_calls") or []) for message in messages),
                        },
                    ),
                    tokenizer=tokenizer,
                    source=source,
                    original_id=original_id,
                    max_seq_len=max_seq_len,
                    anonymize=anonymize,
                )
                if tokenizer is not None
                else None
            )
            if norm is not None:
                norm["magpie"].update(metadata)
                raw_rows.extend(split_tokenized_row(norm, max_seq_len=max_seq_len))
    else:
        candidates = [path] if path.is_file() else sorted(path.rglob("*.jsonl"))
        candidate_rows = 0
        for file_path in candidates:
            for row_idx, row in enumerate(read_jsonl(file_path)):
                candidate_rows += 1
                original_id = str(row.get("row_id") or row.get("id") or f"{file_path}:{row_idx}")
                if looks_like_pretokenized(row):
                    norm = normalize_pretokenized_row(row, source=source, original_id=original_id, max_seq_len=max_seq_len)
                else:
                    if tokenizer is None and require_tokenizer_for_text:
                        continue
                    example = extract_magpie_example(row, source.text_field)
                    norm = (
                        tokenize_magpie_example(
                            example,
                            tokenizer=tokenizer,
                            source=source,
                            original_id=original_id,
                            max_seq_len=max_seq_len,
                            anonymize=anonymize,
                        )
                        if tokenizer is not None
                        else None
                    )
                if norm is not None:
                    raw_rows.extend(split_tokenized_row(norm, max_seq_len=max_seq_len))
    selected = select_rows(
        raw_rows,
        count=int(source.count or len(raw_rows)),
        seed=seed,
        prefer_long=source.bucket in {"curated_fable5", "local_high_quality", "long_context_reasoning"},
    )
    return selected, {
        "source": source.name,
        "status": "ok",
        "path": str(path),
        "raw_rows": candidate_rows if candidate_rows is not None else len(raw_rows),
        "tokenized_rows": len(raw_rows),
        "skipped_rows": skipped_rows,
        "filtered_rows": filtered_rows,
        "selected_rows": len(selected),
    }


def build_hf_source_rows(
    source: MagpieSource,
    *,
    tokenizer: Any,
    max_seq_len: int | None,
    seed: int,
    max_scan_rows: int | None,
    shuffle_buffer_size: int,
    anonymize: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("build requires the `datasets` package for HF sources") from exc

    split = source.split or "train"
    load_kwargs: dict[str, Any] = {}
    if source.path.startswith("penfever/nemotron-gym-agent-"):
        from datasets import Features, Value

        try:
            from datasets import List
        except ImportError:
            from datasets.features.features import List

        load_kwargs["features"] = Features(
            {
                "conversations": List({"role": Value("string"), "content": Value("string")}),
                "agent": Value("string"),
                "model": Value("string"),
                "model_provider": Value("string"),
                "date": Value("string"),
                "task": Value("string"),
                "episode": Value("string"),
                "run_id": Value("string"),
                "trial_name": Value("string"),
                "result": Value("string"),
                "verifier_output": Value("string"),
            }
        )
    dataset = load_dataset(
        source.path,
        source.config,
        split=split,
        revision=source.revision,
        streaming=True,
        **load_kwargs,
    )
    if shuffle_buffer_size > 0:
        dataset = dataset.shuffle(seed=seed, buffer_size=shuffle_buffer_size)

    raw_rows = 0
    skipped_rows = 0
    target = int(source.count or 0)
    prefer_long = source.bucket in {"long_context_reasoning", "agentic_software"}
    selector = BoundedRowSelector(count=target, seed=seed, prefer_long=prefer_long)
    tokenized_rows = 0
    scan_limit = max_scan_rows
    if scan_limit is None and target:
        scan_limit = max(target * 4, target + 1000)
    for row_idx, row in enumerate(dataset):
        if scan_limit is not None and raw_rows >= scan_limit:
            break
        raw_rows += 1
        if not isinstance(row, dict):
            skipped_rows += 1
            continue
        if should_skip_hf_row(source, row):
            skipped_rows += 1
            continue
        example = extract_magpie_example(row, source.text_field)
        original_id = str(row.get("id") or row.get("uuid") or row.get("row_id") or row_idx)
        norm = tokenize_magpie_example(
            example,
            tokenizer=tokenizer,
            source=source,
            original_id=original_id,
            max_seq_len=max_seq_len,
            anonymize=anonymize,
        )
        if norm is None:
            skipped_rows += 1
            continue
        windows = split_tokenized_row(norm, max_seq_len=max_seq_len)
        tokenized_rows += len(windows)
        selector.add_many(windows)

    selected = selector.selected()
    status = "ok" if not target or len(selected) >= target else "short"
    return selected, {
        "source": source.name,
        "status": status,
        "path": source.path,
        "split": split,
        "revision": source.revision,
        "raw_rows": raw_rows,
        "tokenized_rows": tokenized_rows,
        "skipped_rows": skipped_rows,
        "selected_rows": len(selected),
        "target_rows": target,
        "max_scan_rows": scan_limit,
    }


def should_skip_hf_row(source: MagpieSource, row: dict[str, Any]) -> bool:
    if not source.path.startswith("penfever/nemotron-gym-agent-"):
        return False
    if str(row.get("result") or "").strip() != "0.0":
        return False
    conversations = row.get("conversations")
    if not isinstance(conversations, list) or len(conversations) != 1:
        return False
    message = conversations[0]
    if not isinstance(message, dict):
        return False
    return str(message.get("role") or "").strip().lower() == "assistant"


def summarize_labels_file(path: Path, *, limit: int | None = None) -> dict[str, Any]:
    rows = 0
    seq_lens = []
    sources: dict[str, int] = {}
    buckets: dict[str, int] = {}
    for row in read_jsonl(path):
        rows += 1
        seq_lens.append(int(row.get("seq_len") or len(row.get("input_ids") or [])))
        source = str(row.get("source") or "unknown")
        bucket = str(row.get("bucket") or row.get("magpie", {}).get("bucket") or "unknown")
        sources[source] = sources.get(source, 0) + 1
        buckets[bucket] = buckets.get(bucket, 0) + 1
        if limit and rows >= limit:
            break
    seq_lens_sorted = sorted(seq_lens)
    p95 = seq_lens_sorted[int((len(seq_lens_sorted) - 1) * 0.95)] if seq_lens_sorted else 0
    return {
        "path": str(path),
        "rows": rows,
        "seq_len_min": min(seq_lens) if seq_lens else 0,
        "seq_len_max": max(seq_lens) if seq_lens else 0,
        "seq_len_p95": p95,
        "counts_by_source": dict(sorted(sources.items())),
        "counts_by_bucket": dict(sorted(buckets.items())),
    }


def build_manifest(
    *,
    output_file: Path,
    sources: list[MagpieSource],
    source_reports: list[dict[str, Any]],
    sample_seed: int,
    max_seq_len: int,
    tokenizer_name: str,
    builder_git_commit: str | None,
) -> dict[str, Any]:
    summary = summarize_labels_file(output_file)
    return {
        "name": MAGPIE_NAME,
        "created_at": utc_now(),
        "builder_git_commit": builder_git_commit,
        "sample_seed": sample_seed,
        "target_examples": MAGPIE_TARGET_EXAMPLES,
        "target_max_seq_len": max_seq_len,
        "tokenizer": tokenizer_name,
        "sources": [source_to_dict(source) for source in sources],
        "source_reports": source_reports,
        "counts_by_bucket": summary["counts_by_bucket"],
        "counts_by_source": summary["counts_by_source"],
        "output_files": {"labels": str(output_file)},
        "summary": summary,
    }
