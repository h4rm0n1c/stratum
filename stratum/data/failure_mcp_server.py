#!/usr/bin/env python3
"""failure-tools MCP server — wraps failure_triple_tools for the failure analysis agent.

Usage:
    python3 stratum/data/failure_mcp_server.py

Registered in opencode.json via env var so it's only available during
failure analysis runs, never to interactive sessions.
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from stratum.data import failure_triple_tools as ftt
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("failure-tools")

# ── Guidance resource ────────────────────────────────────────────────

GUIDANCE = """\
# failure-tools — MCP for failure analysis agents

An internal MCP server available ONLY during failure analysis dispatch.

## What every failure analysis agent needs to know

- You have NO bash access. NO file write/edit. NO other MCP servers.
- Your ONLY outputs are tool calls — write_triple() to record findings.
- You never create, modify, or delete log files.
- Read session data using the scanner tools below, then classify failures.

## Available tools

### Scanning Codex CLI sessions
- `codex_sessions()` — list all available session files
- `codex_read_session(path)` — read a session's JSONL lines
- `codex_tool_failures(path)` — find tool call failures in a session

### Scanning OpenCode DB
- `opencode_self_corrections(limit_per_type)` — find reasoning self-corrections

### Scanning Claude Code projects
- `claude_task_corrections()` — find TaskCreate/TaskUpdate corrections

### Output
- `write_triple(source, failure_type, severity, task, bad_answer, correction, swear)` — record one triple
- `flush_triples()` — write all buffered triples to output file
"""

@mcp.resource("guidance://failure-tools")
def guidance_resource() -> str:
    return GUIDANCE

@mcp.tool()
def get_guidance() -> str:
    """Read this guidance document — the full tool reference for failure analysis."""
    return GUIDANCE

# ── Codex CLI tools ─────────────────────────────────────────────────

_codex_scanner = ftt.CodexScanner()

@mcp.tool()
def codex_sessions() -> str:
    """List all Codex CLI session files with metadata (path, size, date)."""
    sessions = _codex_scanner.sessions()
    return json.dumps(sessions, indent=2, default=str)

@mcp.tool()
def codex_read_session(path: str) -> str:
    """Read a Codex CLI session file. Returns JSONL lines as a JSON array.
    
    Args:
        path: Full path to the session file (from codex_sessions output)
    """
    lines = _codex_scanner.read_session(path)
    return json.dumps(lines[:500], indent=2, default=str)  # limit to 500 lines

@mcp.tool()
def codex_tool_failures(path: str) -> str:
    """Find tool call failures with user swearing markers in a Codex CLI session.
    
    Args:
        path: Full path to the session file
    Returns:
        JSON array of candidate failures with task/bad_answer/correction context
    """
    lines = _codex_scanner.read_session(path)
    failures = _codex_scanner.find_tool_failures(lines, path)
    return json.dumps(failures, indent=2, default=str)

# ── OpenCode tools ──────────────────────────────────────────────────

_opencode_scanner = ftt.OpenCodeScanner()

@mcp.tool()
def opencode_self_corrections(limit_per_type: int = 10) -> str:
    """Find reasoning self-corrections in OpenCode logs.
    
    Args:
        limit_per_type: Maximum candidates per failure type (default 10)
    Returns:
        JSON array of candidate failures with task/bad_answer/correction/reasoning
    """
    failures = _opencode_scanner.find_self_corrections(limit_per_type)
    return json.dumps(failures, indent=2, default=str)

# ── Claude Code tools ───────────────────────────────────────────────

_claude_scanner = ftt.ClaudeScanner()

@mcp.tool()
def claude_task_corrections() -> str:
    """Find TaskCreate/TaskUpdate transitions with corrections in Claude Code sessions.
    
    Returns:
        JSON array of candidate failures
    """
    failures = _claude_scanner.find_task_corrections()
    return json.dumps(failures, indent=2, default=str)

# ── Output tools ────────────────────────────────────────────────────

_triple_buffer = []
_triple_counter = 0

@mcp.tool()
def write_triple(
    source: str,
    failure_type: str,
    severity: str,
    task: str,
    bad_answer: str,
    correction: str,
    swear: bool = False,
) -> str:
    """Record one failure triple. Buffered — call flush_triples() to write.
    
    Args:
        source: 'opencode', 'codex', or 'claude'
        failure_type: From taxonomy: unsupported_claim, invented_evidence, silent_pivot, 
                      ignored_constraint, wrong_target, fake_success, overlong_waffle,
                      premature_completion, no_validation, unsafe_file_operation,
                      bad_tool_choice, missed_user_correction, lazy_shortcut, tool_misuse,
                      instruction_violation, wrong_approach, wrong_conclusion,
                      missed_edge_case, wrong_data, sandbox_violation, wrong_config,
                      quality_failure, wrong_service, missing_constraints, invention
        severity: 'critical', 'moderate', or 'low'
        task: The original user instruction
        bad_answer: What the model actually produced that was wrong
        correction: What should have been done instead
        swear: True if user swearing indicated severity
    Returns:
        Confirmation with row_id
    """
    global _triple_counter
    _triple_counter += 1
    _triple_buffer.append({
        "source": source,
        "failure_type": failure_type,
        "severity": severity,
        "swear_indicator": swear,
        "task": task,
        "bad_answer": bad_answer,
        "correction": correction,
    })
    return f"Triple {_triple_counter} buffered (type: {failure_type}, source: {source})"

@mcp.tool()
def flush_triples(output_path: str | None = None) -> str:
    """Write all buffered triples to output file via the normalizer.
    
    Args:
        output_path: Where to write. Defaults to the agent_triples.jsonl path.
    Returns:
        Summary of what was written
    """
    global _triple_buffer, _triple_counter
    if not _triple_buffer:
        return "No triples in buffer."
    
    if output_path is None:
        output_path = "/home/harri/magpie-failure-triples/source_rows/quality/agent_triples.jsonl"
    
    rows = ftt.build_triple_rows(_triple_buffer, prefix="FA")
    count = ftt.write_triples(rows, output_path)
    
    _triple_buffer = []
    _triple_counter = 0
    
    return f"Wrote {count} triples to {output_path}"

# ── Main ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    mcp.run(transport="stdio")
