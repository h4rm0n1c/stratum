"""Conditional, auditable Layer 1 tool translation.

Names identify candidates, never proof of equivalence. Unsupported arguments and
context-dependent behavior stay in the source vocabulary for Layer 2.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import shlex
from typing import Any

TRANSLATION_VERSION = "magpie-tools-v2"

# Candidate targets, retained for callers that inventory source vocabularies.
TOOL_NAME_MAP = {
    **{name: ("exec_command", "function") for name in (
        "Bash", "bash", "ExecuteCommand", "Read", "read", "read_file",
        "Glob", "glob", "search_files", "Grep", "grep", "Tool", "build",
        "shell", "terminal", "process", "execute_code",
    )},
    **{name: ("apply_patch", "custom") for name in (
        "Write", "write", "Edit", "edit", "EditInitial", "patch",
    )},
    "View": ("view_image", "function"),
    **{name: ("web_search", "function") for name in ("Browser", "WebSearch", "web_search")},
    **{name: ("update_plan", "function") for name in ("todowrite", "TodoWrite", "todo")},
}

ACTION_CATEGORIES = {
    **{name: "read" for name in ("Read", "read", "read_file", "View", "view_image")},
    **{name: "write" for name in ("Write", "write", "write_file", "Edit", "edit", "EditInitial", "patch", "apply_patch")},
    **{name: "search" for name in ("Glob", "glob", "Grep", "grep", "search_files", "session_search", "ToolSearch", "Browser", "WebSearch", "web_search")},
    **{name: "control" for name in ("todowrite", "TodoWrite", "todo", "update_plan", "delegate_task", "Agent", "skills_list", "skill_view", "skill_manage", "TaskCreate", "TaskUpdate", "TaskStop", "ExitPlanMode", "EnterPlanMode")},
    **{name: "communicate" for name in ("clarify", "AskUserQuestion", "request_user_input")},
    **{name: "execute" for name in ("Bash", "bash", "ExecuteCommand", "Tool", "build", "shell", "terminal", "process", "execute_code", "exec_command", "write_stdin", "memory", "SendUserFile", "Monitor")},
}

# Already in the target vocabulary: preserved, not certified against a runtime
# schema. A later target-profile validator must check that these tools exist.
NATIVE_TOOLS = frozenset({
    "exec_command", "write_stdin", "apply_patch", "view_image", "update_plan",
    "web_search", "request_user_input", "spawn_agent", "send_message",
    "followup_task", "wait_agent", "list_agents", "close_agent", "interrupt_agent",
    "create_goal", "update_goal", "get_goal",
})


@dataclass(frozen=True)
class ToolTranslation:
    name: str
    arguments: Any
    type_hint: str
    status: str
    reason: str
    action_category: str

    def audit(self, source_name: str, source_arguments: Any) -> dict[str, Any]:
        return {
            "version": TRANSLATION_VERSION,
            "status": self.status,
            "reason": self.reason,
            "action_category": self.action_category,
            "source_name": source_name,
            "source_arguments": source_arguments,
            "target_name": self.name,
            "target_type": self.type_hint,
        }


def translate_tool_call(name: str, arguments: Any) -> ToolTranslation:
    """Translate only supported argument shapes; never synthesize a no-op."""
    category = ACTION_CATEGORIES.get(name, "unknown")

    def result(target: str, args: Any, status: str, reason: str, kind: str = "function") -> ToolTranslation:
        return ToolTranslation(target, args, kind, status, reason, category)

    def defer(reason: str) -> ToolTranslation:
        return result(name, arguments, "deferred", reason)

    if isinstance(arguments, str):
        try:
            args = json.loads(arguments)
        except json.JSONDecodeError:
            if name == "apply_patch":
                return result(name, {"input": arguments}, "native", "native patch grammar", "custom")
            return defer("arguments are not a JSON object; preserve for contextual translation")
    else:
        args = arguments
    if not isinstance(args, dict):
        return defer("arguments are not an object")
    if name in NATIVE_TOOLS:
        return result(name, args, "native", "target vocabulary; runtime schema validation still required", "custom" if name == "apply_patch" else "function")

    if name in {"Bash", "bash", "ExecuteCommand", "shell", "terminal", "Tool"}:
        allowed = {"command", "cmd", "workdir", "cwd", "description"}
        if set(args) - allowed:
            return defer("command options have no verified target equivalent: " + ", ".join(sorted(set(args) - allowed)))
        cmd = args.get("cmd", args.get("command"))
        if not isinstance(cmd, str) or not cmd.strip():
            return defer("missing command; do not invent a successful no-op")
        if "cmd" in args and "command" in args and args["cmd"] != args["command"]:
            return defer("conflicting command fields")
        if "cwd" in args and "workdir" in args and args["cwd"] != args["workdir"]:
            return defer("conflicting working directories")
        out = {"cmd": cmd}
        if "workdir" in args or "cwd" in args:
            workdir = args.get("workdir", args.get("cwd"))
            if not isinstance(workdir, str) or not workdir:
                return defer("invalid working directory")
            out["workdir"] = workdir
        if "description" in args:
            if not isinstance(args["description"], str):
                return defer("invalid command description")
            # Description stays in the audit; it is not an exec_command argument.
        return result("exec_command", out, "translated", "command and explicit working directory preserved")

    if name in {"Read", "read", "read_file"}:
        if set(args) - {"file_path", "path", "filePath"}:
            return defer("read ranges, encodings, and other options require source-specific semantics")
        paths = [args[k] for k in ("file_path", "path", "filePath") if k in args]
        if not paths or any(not isinstance(p, str) or not p or p != paths[0] for p in paths):
            return defer("missing or conflicting file paths")
        return result("exec_command", {"cmd": "cat -- " + shlex.quote(paths[0])}, "translated", "whole-file read; observation formatting must be reconciled downstream")

    if name == "View":
        if set(args) - {"file_path", "path", "detail"}:
            return defer("unsupported image-view options")
        path = args.get("path", args.get("file_path"))
        if "path" in args and "file_path" in args and args["path"] != args["file_path"]:
            return defer("conflicting image paths")
        detail = args.get("detail", "high")
        if not isinstance(path, str) or not path or not isinstance(detail, str) or detail not in {"high", "original"}:
            return defer("invalid image path or detail")
        return result("view_image", {"path": path, "detail": detail}, "translated", "image path and detail preserved")

    if name in {"todowrite", "TodoWrite", "todo"}:
        todos = args.get("todos")
        if set(args) != {"todos"} or not isinstance(todos, list):
            return defer("todo lifecycle or argument shape needs contextual translation")
        plan = []
        for item in todos:
            if not isinstance(item, dict) or set(item) != {"content", "status"}:
                return defer("todo metadata cannot be silently discarded")
            if not isinstance(item["content"], str) or not item["content"].strip() or not isinstance(item["status"], str) or item["status"] not in {"pending", "in_progress", "completed"}:
                return defer("unsupported todo content or lifecycle state")
            plan.append({"step": item["content"], "status": item["status"]})
        return result("update_plan", {"plan": plan}, "translated", "complete todo list and lifecycle states preserved")

    if name == "execute_code":
        if set(args) - {"code", "language"} or not isinstance(args.get("language"), str) or args["language"] not in {"python", "python3"}:
            return defer("execution language/environment is not explicitly supported")
        if not isinstance(args.get("code"), str) or not args["code"].strip():
            return defer("missing code")
        return result("exec_command", {"cmd": "python3 -c " + shlex.quote(args["code"])}, "translated", "explicit Python code; source sandbox equivalence requires downstream review")

    if name == "patch":
        patch = args.get("input")
        if set(args) == {"input"} and isinstance(patch, str) and patch.startswith("*** Begin Patch\n") and patch.rstrip().endswith("*** End Patch"):
            return result("apply_patch", {"input": patch}, "translated", "source already supplies target patch grammar", "custom")
        return defer("patch dialect is not verified as target grammar")

    reasons = {
        "write": "file creation versus overwrite requires filesystem context",
        "search": "search dialect, scope, ordering, and output shape require contextual translation",
        "control": "control action depends on conversation context",
        "communicate": "communication action requires contextual translation",
    }
    return defer(reasons.get(category, "no verified argument mapping; retain the source action for Layer 2"))
