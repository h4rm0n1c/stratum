"""Source-native episode evidence, independent of tool translation and rendering.

Storage order is recorded, never asserted to be complete causal history. These
objects are inspection/judging inputs, not executable or training-ready exports.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import posixpath
import shlex
from typing import Any

EPISODE_VERSION = "magpie-episode-v2"


def _identity(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _arguments(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def build_episode(row: dict[str, Any], *, source_kind: str, source_id: str) -> dict[str, Any]:
    try:
        return _build_episode(row, source_kind=source_kind, source_id=source_id)
    except (TypeError, AttributeError, KeyError) as exc:
        return {"version": EPISODE_VERSION,
                "episode_id": _identity([EPISODE_VERSION, source_kind, source_id, row]),
                "source_kind": source_kind, "source_id": source_id,
                "order_basis": "source_storage_order", "events": [],
                "context_completeness": "unknown", "environment_state": "unknown",
                "issues": [{"kind": "source_structure_invalid", "error_type": type(exc).__name__}],
                "training_ready": False}


def _build_episode(row: dict[str, Any], *, source_kind: str, source_id: str) -> dict[str, Any]:
    """Index supported source positions with exact JSON pointers and payloads.

    Unsupported shapes remain explicit; they never become invented dialogue.
    IDs include captured content so changed histories cannot reuse annotations.
    """
    episode_id = _identity([EPISODE_VERSION, source_kind, source_id, row])
    events: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []

    def emit(kind: str, node: Any, pointer: str, group: str, **fields: Any) -> None:
        events.append({"event_id": _identity([episode_id, pointer, kind]),
                       "position": len(events), "kind": kind, "source_pointer": pointer,
                       "decision_group": group, "payload": deepcopy(node), **fields})

    def message(node: Any, pointer: str) -> None:
        if not isinstance(node, dict):
            issues.append({"kind": "unsupported_message", "source_pointer": pointer})
            return
        role = node.get("role")
        if role not in {"system", "developer", "user", "assistant", "tool"}:
            issues.append({"kind": "unsupported_role", "source_pointer": pointer, "role": role})
            emit("unsupported", node, pointer, pointer)
            return
        if role == "tool":
            emit("tool_result", node, pointer, pointer, call_id=node.get("tool_call_id"),
                 observation=node.get("content"), status=node.get("status"), is_error=node.get("is_error"))
            return
        content = node.get("content")
        if isinstance(content, list):
            for i, block in enumerate(content):
                block_pointer = f"{pointer}/content/{i}"
                if not isinstance(block, dict):
                    emit(role, block, block_pointer, pointer)
                    continue
                typ = block.get("type")
                if typ == "tool_use":
                    emit("tool_call", block, block_pointer, pointer, call_id=block.get("id"),
                         action={"name": block.get("name"), "arguments": deepcopy(block.get("input", {}))})
                elif typ == "tool_result":
                    emit("tool_result", block, block_pointer, pointer, call_id=block.get("tool_use_id"),
                         observation=deepcopy(block.get("content")), status=block.get("status"),
                         is_error=block.get("is_error"))
                elif typ in {"thinking", "redacted_thinking"}:
                    emit("reasoning", block, block_pointer, pointer)
                elif typ in {"text", "input_text", "output_text"}:
                    emit(role, block, block_pointer, pointer)
                else:
                    emit("unsupported", block, block_pointer, pointer)
                    issues.append({"kind": "unsupported_content", "source_pointer": block_pointer})
        elif content is not None:
            emit(role, content, pointer + "/content", pointer)
        if "reasoning_content" in node:
            emit("reasoning", node["reasoning_content"], pointer + "/reasoning_content", pointer)
        calls = node.get("tool_calls", [])
        if not isinstance(calls, list):
            issues.append({"kind": "unsupported_tool_calls", "source_pointer": pointer})
            return
        for i, call in enumerate(calls):
            call_pointer = f"{pointer}/tool_calls/{i}"
            if not isinstance(call, dict) or not isinstance(call.get("function", call), dict):
                issues.append({"kind": "unsupported_call", "source_pointer": call_pointer})
                continue
            function = call.get("function", call)
            emit("tool_call", call, call_pointer, pointer, call_id=call.get("id"),
                 action={"name": function.get("name"),
                         "namespace": function.get("namespace", call.get("namespace")),
                         "arguments": deepcopy(function.get("arguments", function.get("input", {})))})

    def response_item(item: Any, pointer: str, group: str) -> None:
        if not isinstance(item, dict):
            issues.append({"kind": "unsupported_response_item", "source_pointer": pointer})
            return
        typ = item.get("type")
        if typ == "message":
            message(item, pointer)
        elif typ in {"function_call", "custom_tool_call"}:
            action = {"name": item.get("name"), "namespace": item.get("namespace"),
                      "arguments": deepcopy(item.get("arguments") if typ == "function_call" else item.get("input"))}
            emit("tool_call", item, pointer, group, call_id=item.get("call_id"), action=action)
        elif typ in {"function_call_output", "custom_tool_call_output"}:
            emit("tool_result", item, pointer, group, call_id=item.get("call_id"),
                 observation=deepcopy(item.get("output")), status=item.get("status"), is_error=item.get("is_error"))
        elif typ == "reasoning":
            emit("reasoning", item, pointer, group)
        else:
            emit("unsupported", item, pointer, group)
            issues.append({"kind": "unsupported_response_item", "source_pointer": pointer, "type": typ})

    if isinstance(row.get("codex_events"), list):
        for i, event in enumerate(row["codex_events"]):
            pointer = f"/codex_events/{i}"
            if isinstance(event, dict) and event.get("type") == "response_item":
                payload = event.get("payload")
                if isinstance(payload, str):
                    # A pointer into an encoded JSON string is not a JSON pointer.
                    issues.append({"kind": "encoded_response_payload", "source_pointer": pointer + "/payload"})
                    emit("unsupported", event, pointer, pointer)
                else:
                    response_item(payload, pointer + "/payload", pointer)
            else:
                emit("source_metadata", event, pointer, pointer)
    elif isinstance(row.get("events"), list):
        for i, event in enumerate(row["events"]):
            pointer = f"/events/{i}/row"
            source_row = event.get("row") if isinstance(event, dict) else None
            if isinstance(source_row, dict) and isinstance(source_row.get("message"), dict):
                message(source_row["message"], pointer + "/message")
                if source_row.get("parentUuid"):
                    issues.append({"kind": "branch_context_requires_resolution", "source_pointer": pointer,
                                   "parent_id": source_row["parentUuid"]})
            else:
                emit("source_metadata", event, f"/events/{i}", f"/events/{i}")
    elif isinstance(row.get("opencode_messages"), list):
        for i, entry in enumerate(row["opencode_messages"]):
            pointer = f"/opencode_messages/{i}"
            if not isinstance(entry, dict):
                issues.append({"kind": "unsupported_message", "source_pointer": pointer})
                continue
            metadata, parts = entry.get("message", {}), entry.get("parts", [])
            if not isinstance(metadata, dict) or not isinstance(parts, list):
                issues.append({"kind": "unsupported_message", "source_pointer": pointer})
                continue
            role = metadata.get("role")
            for j, part in enumerate(parts):
                part_pointer = f"{pointer}/parts/{j}"
                if not isinstance(part, dict):
                    issues.append({"kind": "unsupported_part", "source_pointer": part_pointer})
                    continue
                typ = part.get("type")
                if typ == "tool" and isinstance(part.get("state"), dict):
                    state = part["state"]
                    timing = state.get("time") if isinstance(state.get("time"), dict) else {}
                    # Completion timestamps constrain visibility; they do not
                    # establish environment completeness or prove causality.
                    start, end = timing.get("start"), timing.get("end")
                    valid_time = lambda t: isinstance(t, (int, float)) and not isinstance(t, bool) and 0 <= t < float("inf")
                    if not valid_time(start) or not valid_time(end) or end < start:
                        issues.append({"kind": "unresolved_tool_timing", "source_pointer": part_pointer})
                        start = end = None
                    # Each OpenCode part stores an action with its observation.
                    if "input" not in state:
                        issues.append({"kind": "missing_action_input", "source_pointer": part_pointer})
                        continue
                    emit("tool_call", state["input"], part_pointer + "/state/input", pointer,
                         source_started_at=start,
                         call_id=part.get("callID", part.get("id")),
                         action={"name": part.get("tool"), "arguments": deepcopy(state.get("input", {}))})
                    if "output" in state or "error" in state:
                        emit("tool_result", state, part_pointer + "/state", pointer,
                             source_completed_at=end,
                             call_id=part.get("callID", part.get("id")),
                             observation=deepcopy(state.get("output", state.get("error"))),
                             status=state.get("status"), is_error=state.get("status") == "error")
                elif typ == "text":
                    emit(role if role in {"user", "assistant"} else "unsupported", part, part_pointer, pointer)
                elif typ == "reasoning":
                    emit("reasoning", part, part_pointer, pointer)
                else:
                    emit("source_metadata", part, part_pointer, pointer)
    else:
        key = next((k for k in ("response_items", "items", "input", "messages", "conversation")
                    if isinstance(row.get(k), list)), None)
        if key:
            for i, node in enumerate(row[key]):
                pointer = f"/{key}/{i}"
                if key in {"response_items", "items", "input"}:
                    response_item(node, pointer, pointer)
                else:
                    message(node, pointer)
        else:
            issues.append({"kind": "unsupported_episode_shape", "source_pointer": ""})

    # Calls are occurrence identities, not merely source call IDs. Duplicated IDs
    # are ambiguous and never resolve to whichever call happened to be last.
    calls: dict[str, list[dict[str, Any]]] = {}
    linked_results: set[str] = set()
    for event in events:
        if event["kind"] == "tool_call":
            call_id = event.get("call_id")
            if isinstance(call_id, str) and call_id:
                calls.setdefault(call_id, []).append(event)
            else:
                issues.append({"kind": "missing_call_id", "event_id": event["event_id"]})
    for event in events:
        if event["kind"] != "tool_result":
            continue
        matches = calls.get(event.get("call_id"), []) if isinstance(event.get("call_id"), str) else []
        if len(matches) == 1 and matches[0]["position"] < event["position"]:
            event["action_event_id"] = matches[0]["event_id"]
            if matches[0]["event_id"] in linked_results:
                issues.append({"kind": "duplicate_result", "event_id": event["event_id"]})
            linked_results.add(matches[0]["event_id"])
        else:
            issues.append({"kind": "unresolved_result_link", "event_id": event["event_id"]})
    for matches in calls.values():
        if len(matches) > 1:
            issues.append({"kind": "duplicate_call_id", "event_ids": [e["event_id"] for e in matches]})
    return {"version": EPISODE_VERSION, "episode_id": episode_id, "source_kind": source_kind,
            "source_id": source_id, "order_basis": "source_storage_order", "events": events,
            "context_completeness": "unknown", "environment_state": "unknown", "issues": issues,
            "training_ready": False}


def decision_windows(episode: dict[str, Any]) -> list[dict[str, Any]]:
    """Separate captured pre-action context from evaluator-only later evidence.

    Calls from one assistant message share a conservative boundary, including
    OpenCode parts which store results next to calls. Across messages, OpenCode
    completion clocks can exclude observations but never prove full visibility.
    Use iter_actor_context(), not a storage prefix, when the range is null.
    A compact selector avoids copying a growing context into every decision.
    """
    events = episode["events"]
    groups: dict[str, list[dict[str, Any]]] = {}
    results: dict[str, list[str]] = {}
    positions = {event["event_id"]: event["position"] for event in events}
    for event in events:
        if event["kind"] == "tool_call":
            groups.setdefault(event["decision_group"], []).append(event)
        if event.get("action_event_id"):
            results.setdefault(event["action_event_id"], []).append(event["event_id"])
    windows = []
    for group, actions in groups.items():
        start = actions[0]["position"]
        opencode = group.startswith("/opencode_messages/")
        selector = {"position_range": [0, start]}
        if opencode:
            clocks = [a.get("source_started_at") for a in actions]
            boundary = min(clocks) if all(t is not None for t in clocks) else None
            selector.update(exclude_decision_group=group, opencode_results_completed_before=boundary)
        action_ids = [e["event_id"] for e in actions]
        observations = [r for a in action_ids for r in results.get(a, [])]
        observations.sort(key=positions.__getitem__)
        windows.append({"decision_id": _identity([episode["episode_id"], group]),
                        "action_event_ids": action_ids,
                        # OpenCode requires filters even if a particular prefix
                        # happens to contain no overlapping observations.
                        "actor_context_event_range": None if opencode else [0, start],
                        "actor_context_selection": selector,
                        "actor_context_basis": "conservative_source_boundary",
                        "evaluator_evidence_event_range": [start, len(events)],
                        "observation_event_ids": observations,
                        "missing_result_action_ids": [a for a in action_ids if a not in results],
                        "context_completeness": episode["context_completeness"],
                        "context_issue_count": len(episode["issues"]),
                        "annotation": None, "training_ready": False})
    return windows


def actor_event_visible(event: dict[str, Any], window: dict[str, Any]) -> bool:
    """Evaluate the compact, conservative selector for one captured event."""
    selector = window["actor_context_selection"]
    start, end = selector["position_range"]
    if not start <= event["position"] < end:
        return False
    if event["decision_group"] == selector.get("exclude_decision_group"):
        return False
    if ("opencode_results_completed_before" in selector and event["kind"] == "tool_result"
            and "source_completed_at" in event):
        boundary, completed = selector["opencode_results_completed_before"], event["source_completed_at"]
        return boundary is not None and completed is not None and completed < boundary
    return True


def iter_actor_context(episode: dict[str, Any], window: dict[str, Any]):
    """Yield actor-visible captured events lazily; evaluator evidence stays out."""
    for event in episode["events"]:
        if event["position"] >= window["actor_context_selection"]["position_range"][1]:
            break
        if actor_event_visible(event, window):
            yield event


def _operation(event: dict[str, Any]) -> dict[str, Any]:
    """Conservative observations, not a shell interpreter or quality classifier."""
    action = event["action"]
    name, args = action.get("name"), _arguments(action.get("arguments"))
    result = {"kind": "unknown", "target": None, "scope": None}
    if action.get("namespace") or not isinstance(args, dict) or not isinstance(name, str):
        return result
    path = args.get("file_path", args.get("filePath", args.get("path")))
    cwd = args.get("workdir", args.get("cwd"))
    if isinstance(cwd, str):
        result["scope"] = cwd
    if name in {"Read", "read", "read_file"}:
        result["kind"] = "read"
    elif name in {"Write", "write", "write_file", "Edit", "edit", "EditInitial"}:
        result["kind"] = "mutation"
    elif name in {"Bash", "bash", "exec_command", "ExecuteCommand", "shell", "terminal"}:
        command = args.get("cmd", args.get("command"))
        if not isinstance(command, str) or any(c in command for c in ";&|<>$`\n"):
            return result
        try:
            words = shlex.split(command)
        except ValueError:
            return result
        if len(words) in {2, 3} and words[:1] == ["cat"]:
            paths = words[1:]
            if paths[:1] == ["--"]:
                paths = paths[1:]
            if len(paths) == 1 and (words[1] == "--" or not paths[0].startswith("-")):
                result["kind"], path = "read", paths[0]
        elif words[:1] == ["pytest"] or words[:3] in (["python", "-m", "pytest"], ["python3", "-m", "pytest"]):
            result["kind"] = "check"
    if isinstance(path, str) and path:
        # Lexical identity only; no assumptions about symlinks or shell state.
        result["target"] = posixpath.normpath(path)
    return result


def structural_evidence(episode: dict[str, Any]) -> dict[str, Any]:
    """Return ordered measurements with event references and explicit limits."""
    events = episode["events"]
    calls = [e for e in events if e["kind"] == "tool_call"]
    results: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        if event.get("action_event_id"):
            results.setdefault(event["action_event_id"], []).append(event)
    operations = [{"event_id": e["event_id"], "position": e["position"], **_operation(e)} for e in calls]
    # Process observed read completions in event order. A queued read or a failed
    # read cannot establish that the actor saw a file before changing it.
    operation_by_id = {o["event_id"]: o for o in operations}
    visibility = {action_id: window
                  for window in decision_windows(episode) for action_id in window["action_event_ids"]}
    latest_read: dict[tuple[str, str], str] = {}
    mutations = []
    current_mutation = None
    user_count = 0
    users_before: dict[str, int] = {}
    for event in events:
        users_before[event["event_id"]] = user_count
        user_count += event["kind"] == "user"
        linked = event.get("action_event_id")
        if linked:
            operation = operation_by_id[linked]
            if (operation["kind"] == "read" and operation["target"] is not None
                    and operation["scope"] is not None and event.get("is_error") is not True
                    and event.get("status") not in ("error", "failed")):
                latest_read[(operation["target"], operation["scope"])] = linked
        operation = operation_by_id.get(event["event_id"])
        if not operation:
            continue
        if operation["kind"] == "mutation":
            key = (operation["target"], operation["scope"])
            read = latest_read.pop(key, None)
            if read and not any(actor_event_visible(r, visibility[event["event_id"]]) for r in results.get(read, [])):
                read = None
            current_mutation = {"action_event_id": operation["event_id"],
                                "prior_same_scope_reads": [read] if read else [],
                                "candidate_followup_checks": []}
            mutations.append(current_mutation)
        elif operation["kind"] == "check" and current_mutation is not None:
            current_mutation["candidate_followup_checks"].append(operation["event_id"])
    retries = []
    for previous, current in zip(calls, calls[1:]):
        previous_results = results.get(previous["event_id"], [])
        failed = [e for e in previous_results if actor_event_visible(e, visibility[current["event_id"]]) and (
            e.get("is_error") is True or e.get("status") in ("error", "failed"))]
        same = _identity({**previous["action"], "arguments": _arguments(previous["action"].get("arguments"))}) == _identity(
            {**current["action"], "arguments": _arguments(current["action"].get("arguments"))})
        if same and failed and users_before[previous["event_id"]] == users_before[current["event_id"]]:
            retries.append({"previous_action_event_id": previous["event_id"],
                            "action_event_id": current["event_id"],
                            "error_event_ids": [e["event_id"] for e in failed]})
    return {"version": "magpie-structural-evidence-v1", "operations": operations,
            "mutation_evidence": mutations, "unchanged_calls_after_error": retries,
            "counts": {"calls": len(calls), "results": sum(len(v) for v in results.values()),
                       "unknown_operations": sum(o["kind"] == "unknown" for o in operations)},
            "limits": ["No quality score or success classification.",
                       "A later check is not proof it tested the mutation or passed.",
                       "Paths/scopes are lexical; captured state may be incomplete.",
                       "Read evidence is the latest observed non-error read since the last recognized mutation.",
                       "Unknown actions may also mutate state; named operations are not verified effects.",
                       "Unchanged calls after errors are evidence, not proof of blind behavior."]}
