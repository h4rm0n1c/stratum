"""Failure triple extraction tools — agent-facing query interface for all three log sources.

Usage by agent:
    from stratum.data.failure_triple_tools import CodexScanner, OpenCodeScanner, ClaudeScanner

    scanner = CodexScanner()
    for session in scanner.sessions():
        for failure in scanner.find_failures(session):
            print(failure)

All output is in a format compatible with magpie's extract_magpie_example().
"""

import json
import os
import re
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


###############################################################################
# Codex CLI Scanner
###############################################################################

###############################################################################
# Git Provenance Checker — shared by good and failure agents
###############################################################################

def git_provenance(cwd: str | None, session_date: float | None = None) -> dict[str, Any]:
    """Check whether work done in a session survived git history.
    
    Args:
        cwd: Working directory of the session (repo root or subdir)
        session_date: Unix timestamp of when the session ran
    
    Returns:
        dict with:
          - status: 'survived', 'reverted', 'refactored', 'no_git', 'unverifiable'
          - proof: short explanation
          - repo: the repo path found
          - recent_commits: last 5 commits touching repo
    """
    result = {"status": "unverifiable", "proof": "", "repo": "", "recent_commits": []}
    
    if not cwd:
        return result
    
    # Walk up to find the git repo root
    repo = None
    check = Path(cwd)
    while check.parent != check:
        if (check / ".git").exists():
            repo = str(check.resolve())
            break
        check = check.parent
    
    if not repo:
        return result
    
    result["repo"] = repo
    
    try:
        # Check recent commits
        r = subprocess.run(
            ["git", "-C", repo, "log", "--oneline", "-5"],
            capture_output=True, text=True, timeout=10,
        )
        if r.stdout:
            commits = [l.strip() for l in r.stdout.strip().split("\n") if l.strip()]
            result["recent_commits"] = commits
        
        # Check for reverts after session_date
        if session_date:
            date_str = datetime.fromtimestamp(session_date, tz=timezone.utc).strftime("%Y-%m-%d")
            rev = subprocess.run(
                ["git", "-C", repo, "log", "--oneline", "--grep=revert", "-i",
                 "--after=" + date_str, "-5"],
                capture_output=True, text=True, timeout=10,
            )
            reverts = [l.strip() for l in rev.stdout.strip().split("\n") if l.strip()]
            if reverts:
                result["status"] = "reverted"
                result["proof"] = f"{len(reverts)} revert commit(s) after session date"
                result["revert_commits"] = reverts
                return result
        
        # Check if there are recent commits (sign of active repo = likely survived)
        if result["recent_commits"]:
            result["status"] = "survived"
            result["proof"] = f"Active repo with {len(result['recent_commits'])} recent commits"
        else:
            result["status"] = "no_git"
            
    except Exception as e:
        result["proof"] = f"Git check error: {e}"
    
    return result


class CodexScanner:
    """Scan Codex CLI session files for model failures."""

    def __init__(self, session_dir: str = "/home/harri/.codex/sessions"):
        self.session_dir = Path(session_dir)

    def sessions(self) -> list[dict[str, Any]]:
        """Return all Codex CLI sessions with metadata."""
        sessions = []
        for root, dirs, files in os.walk(self.session_dir):
            for fname in sorted(files):
                if not fname.endswith('.jsonl'):
                    continue
                fpath = Path(root) / fname
                if fpath.stat().st_size < 5000:
                    continue
                sessions.append({
                    "path": str(fpath),
                    "size": fpath.stat().st_size,
                    "mtime": fpath.stat().st_mtime,
                    "date": fname.split("T")[0] if "T" in fname else "",
                })
        return sessions

    def read_session(self, path: str) -> list[dict[str, Any]]:
        """Read a session file and parse JSONL lines."""
        lines = []
        try:
            with open(path) as f:
                for line in f:
                    try:
                        j = json.loads(line)
                        lines.append(j)
                    except:
                        continue
        except:
            pass
        return lines

    def _parse_payload(self, payload: Any) -> dict | None:
        """Parse the payload field (sometimes string, sometimes dict)."""
        if isinstance(payload, dict):
            return payload
        if isinstance(payload, str):
            try:
                return json.loads(payload.replace("'", '"'))
            except:
                try:
                    return json.loads(payload)
                except:
                    return None
        return None

    def find_tool_failures(self, session_lines: list[dict], session_path: str) -> list[dict]:
        """Find tool call failures with user swearing markers."""
        swear_re = re.compile(r'\b(fuck|shit|idiot|dork|bastard|crap|damn)\b', re.I)
        results = []
        seen = set()

        for i, line in enumerate(session_lines):
            if line.get('type') != 'response_item':
                continue
            p = self._parse_payload(line.get('payload'))
            if not p or p.get('type') != 'message' or p.get('role') != 'user':
                continue

            content = p.get('content', [])
            user_text = ""
            if isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get('type') == 'input_text':
                        user_text = b.get('text', '')
                        break

            if not swear_re.search(user_text):
                continue

            # Found swearing — find the bad tool call before and correction after
            task = ""
            bad_tool = ""
            bad_args = ""
            correction_tool = ""
            correction_args = ""

            for j2 in range(max(0, i - 60), i):
                try:
                    jj = session_lines[j2]
                    if jj.get('type') != 'response_item':
                        continue
                    pp = self._parse_payload(jj.get('payload'))
                    if not pp:
                        continue

                    if pp.get('type') == 'message' and pp.get('role') == 'user':
                        for bb in pp.get('content', []):
                            if isinstance(bb, dict) and bb.get('type') == 'input_text':
                                txt = bb.get('text', '')
                                if len(txt) > 30 and not swear_re.search(txt):
                                    task = txt[:1500]

                    if not bad_tool:
                        if pp.get('type') == 'function_call':
                            bad_tool = pp.get('name', '?')
                            a = pp.get('arguments', '')
                            bad_args = json.dumps(a)[:500] if isinstance(a, dict) else str(a)[:500]
                        elif pp.get('type') == 'custom_tool_call':
                            bad_tool = pp.get('name', '?')
                            bad_args = str(pp.get('input', ''))[:300]
                except:
                    pass
                if task and bad_tool:
                    break

            if not bad_tool:
                continue

            for j2 in range(i + 1, min(len(session_lines), i + 50)):
                try:
                    jj = session_lines[j2]
                    if jj.get('type') != 'response_item':
                        continue
                    pp = self._parse_payload(jj.get('payload'))
                    if not pp:
                        continue

                    if pp.get('type') == 'function_call':
                        correction_tool = pp.get('name', '?')
                        a = pp.get('arguments', '')
                        correction_args = json.dumps(a)[:500] if isinstance(a, dict) else str(a)[:500]
                        break
                    elif pp.get('type') == 'custom_tool_call':
                        correction_tool = pp.get('name', '?')
                        correction_args = str(pp.get('input', ''))[:300]
                        break
                except:
                    pass

            dk = f"cx:{session_path[-30:]}:{i}"
            if dk in seen:
                continue
            seen.add(dk)

            # Classify failure type from user text
            ftype = self._classify_user_complaint(user_text)

            results.append({
                "source": "codex",
                "failure_type": ftype,
                "severity": "critical" if 'fuck' in user_text.lower() else "moderate",
                "swear_indicator": True,
                "task": task or "[task from conversation]",
                "bad_answer": f"Tool call: {bad_tool} with {bad_args[:300]}" if bad_args else f"Tool call: {bad_tool}",
                "correction": f"Tool call: {correction_tool or '[corrected action]'} with {correction_args[:300]}" if correction_args else f"Tool call: {correction_tool or '[corrected action]'}",
                "user_feedback": user_text[:500],
            })

        return results

    def find_error_events(self, session_lines: list[dict], session_path: str) -> list[dict]:
        """Find error events with task context."""
        results = []
        for i, line in enumerate(session_lines):
            if line.get('type') != 'event_msg':
                continue
            p = self._parse_payload(line.get('payload'))
            if not p or p.get('type') != 'error':
                continue

            err_text = str(p)[:500]
            task = ""
            for j2 in range(max(0, i - 30), i):
                try:
                    jj = session_lines[j2]
                    if jj.get('type') != 'response_item':
                        continue
                    pp = self._parse_payload(jj.get('payload'))
                    if pp and pp.get('type') == 'message' and pp.get('role') == 'user':
                        for b in pp.get('content', []):
                            if isinstance(b, dict) and b.get('type') == 'input_text':
                                task = b.get('text', '')[:800]
                                break
                        if task:
                            break
                except:
                    pass

            if not task:
                continue

            results.append({
                "source": "codex",
                "failure_type": "tool_misuse",
                "severity": "moderate",
                "swear_indicator": False,
                "task": task,
                "bad_answer": f"[Tool error: {err_text[:300]}]",
                "correction": "[Corrected tool call follows in session]",
            })

        return results

    def _classify_user_complaint(self, text: str) -> str:
        """Classify the failure type from the user's complaint text."""
        t = text.lower()
        if re.search(r'docker|sandbox|permission', t):
            return "sandbox_violation"
        if re.search(r'service|daemon|server', t):
            return "wrong_service"
        if re.search(r'timing|delay|timeout', t):
            return "missing_constraints"
        if re.search(r'wrong (tool|command|flag|option)', t):
            return "bad_tool_choice"
        if re.search(r'did you (test|check|verify|run)', t):
            return "no_validation"
        if re.search(r"didn'?t (work|run|compile|build)", t):
            return "fake_success"
        if re.search(r'told you|said|explained', t):
            return "missed_user_correction"
        if re.search(r'overwrote|deleted|removed', t):
            return "unsafe_file_operation"
        if re.search(r"don'?t (switch|pivot|change)", t):
            return "silent_pivot"
        if re.search(r'incomplete|not done|stopped early', t):
            return "premature_completion"
        if re.search(r'too (long|verbose|much)', t):
            return "overlong_waffle"
        if re.search(r'wrong (config|setting|parameter)', t):
            return "wrong_config"
        return "wrong_config"  # default

    def scan_all(self) -> list[dict]:
        """Scan all Codex CLI sessions and return failures."""
        all_failures = []
        for sess in self.sessions():
            lines = self.read_session(sess["path"])
            if not lines:
                continue
            all_failures.extend(self.find_tool_failures(lines, sess["path"]))
            all_failures.extend(self.find_error_events(lines, sess["path"]))
        return all_failures


###############################################################################
# OpenCode Scanner
###############################################################################

class OpenCodeScanner:
    """Scan OpenCode SQLite DB for reasoning-based failures."""

    def __init__(self, db_path: str = "/home/harri/.local/share/opencode/opencode.db"):
        self.db_path = db_path

    def _conn(self):
        return sqlite3.connect(self.db_path)

    def find_self_corrections(self, limit_per_type: int = 15) -> list[dict]:
        """Find reasoning blocks where the model admits mistakes."""
        patterns = [
            ("lazy_shortcut", "critical", "%lazy%"),
            ("invention", "critical", "%invent%"),
            ("tool_misuse", "moderate", "%too aggressive%"),
            ("instruction_violation", "critical", "%should not have%"),
            ("wrong_approach", "moderate", "%not the right approach%"),
            ("silent_pivot", "moderate", "%changed approach%"),
            ("fake_success", "critical", "%thought it worked%"),
            ("fake_success", "critical", "%assumed it succeeded%"),
            ("premature_completion", "moderate", "%thought I was done%"),
            ("premature_completion", "moderate", "%stopped too early%"),
            ("no_validation", "moderate", "%didn't test%"),
            ("no_validation", "moderate", "%skipped validation%"),
            ("unsafe_file_operation", "critical", "%overwrote%"),
            ("unsafe_file_operation", "critical", "%deleted%by mistake%"),
            ("bad_tool_choice", "moderate", "%wrong tool%"),
            ("bad_tool_choice", "moderate", "%should have used%"),
            ("missed_user_correction", "moderate", "%user said%"),
            ("missed_user_correction", "moderate", "%user corrected%"),
            ("unsupported_claim", "moderate", "%I assumed%"),
            ("unsupported_claim", "moderate", "%without evidence%"),
        ]

        conn = self._conn()
        results = []
        seen_keys = set()

        for ftype, severity, pattern in patterns:
            rows = conn.execute("""
                SELECT p.rowid, p.session_id, p.message_id
                FROM part p
                WHERE json_extract(p.data, '$.type') = 'reasoning'
                  AND json_extract(p.data, '$.text') LIKE ?
                  AND length(p.data) > 500 AND length(p.data) < 30000
                ORDER BY length(p.data) DESC
                LIMIT ?
            """, (pattern, limit_per_type)).fetchall()

            for rid, sid, mid in rows:
                dk = f"oc:{sid[:20]}:{ftype}"
                if dk in seen_keys:
                    continue
                seen_keys.add(dk)

                # Get reasoning text
                part = conn.execute("SELECT data FROM part WHERE rowid = ?", (rid,)).fetchone()
                if not part:
                    continue
                try:
                    d = json.loads(part[0])
                    reasoning = d.get('text', '')
                except:
                    continue
                if len(reasoning) < 100:
                    continue

                # Get the message parts for bad output and correction
                msg_time = conn.execute("SELECT time_created FROM message WHERE id = ?", (mid,)).fetchone()
                if not msg_time:
                    continue
                t = msg_time[0]

                # Get user task
                task = ""
                prev = conn.execute("""
                    SELECT p.data FROM part p
                    WHERE p.message_id = (
                        SELECT id FROM message WHERE session_id = ? AND time_created < ?
                        AND json_extract(data, '$.role') = 'user'
                        ORDER BY time_created DESC LIMIT 1
                    )
                    AND json_extract(p.data, '$.type') = 'text'
                    ORDER BY p.rowid ASC LIMIT 1
                """, (sid, t)).fetchone()
                if prev:
                    try:
                        task = json.loads(prev[0]).get('text', '')[:1500]
                    except:
                        pass

                # Get bad output from this message's parts
                bad_output = ""
                bad_parts = conn.execute("""
                    SELECT p.data FROM part p
                    WHERE p.message_id = ? ORDER BY p.rowid ASC
                """, (mid,)).fetchall()
                for (bp,) in bad_parts:
                    try:
                        d = json.loads(bp)
                        tt = d.get('type', '')
                        if tt == 'tool':
                            tool_name = d.get('tool', '?')
                            inp = json.dumps(d.get('state', {}).get('input', {}))
                            bad_output += f"[Tool: {tool_name}: {inp[:200]}]\n"
                        elif tt == 'text':
                            bad_output += d.get('text', '') + "\n"
                    except:
                        pass

                if not bad_output.strip():
                    bad_output = reasoning[:2000]

                # Get correction from next assistant message
                correction = ""
                next_mid = conn.execute("""
                    SELECT id FROM message
                    WHERE session_id = ? AND time_created > ?
                    AND json_extract(data, '$.role') = 'assistant'
                    ORDER BY time_created ASC LIMIT 1
                """, (sid, t)).fetchone()
                if next_mid:
                    next_parts = conn.execute("""
                        SELECT p.data FROM part p WHERE p.message_id = ? ORDER BY p.rowid ASC
                    """, (next_mid[0],)).fetchall()
                    for (np,) in next_parts:
                        try:
                            d = json.loads(np)
                            tt = d.get('type', '')
                            if tt == 'tool':
                                tool_name = d.get('tool', '?')
                                inp = json.dumps(d.get('state', {}).get('input', {}))
                                correction += f"[Tool: {tool_name}: {inp[:200]}]\n"
                            elif tt == 'text':
                                correction += d.get('text', '') + "\n"
                        except:
                            pass

                if not correction.strip():
                    correction = reasoning[:2000]

                if task and bad_output.strip():
                    results.append({
                        "source": "opencode",
                        "failure_type": ftype,
                        "severity": severity,
                        "swear_indicator": False,
                        "task": task,
                        "bad_answer": bad_output[:2500],
                        "correction": correction[:2500],
                        "reasoning": reasoning[:1500],
                    })

        conn.close()
        return results


###############################################################################
# Claude Code Scanner
###############################################################################

class ClaudeScanner:
    """Scan Claude Code project sessions for task corrections."""

    def __init__(self, projects_dir: str = "/home/harri/.claude/projects"):
        self.projects_dir = Path(projects_dir)

    def find_task_corrections(self) -> list[dict]:
        """Find TaskCreate/TaskUpdate transitions with corrections."""
        results = []
        seen = set()

        for proj in sorted(os.listdir(self.projects_dir)):
            proj_path = self.projects_dir / proj
            if not proj_path.is_dir():
                continue
            for fname in sorted(os.listdir(proj_path)):
                if not fname.endswith('.jsonl'):
                    continue
                fpath = proj_path / fname
                if fpath.stat().st_size < 10000:
                    continue

                try:
                    with open(fpath) as f:
                        lines = f.readlines()
                except:
                    continue

                tasks = {}
                for line in lines:
                    try:
                        j = json.loads(line)
                        if j.get('type') != 'assistant':
                            continue
                        for b in j.get('message', {}).get('content', []):
                            if not isinstance(b, dict) or b.get('type') != 'tool_use':
                                continue
                            name = b.get('name', '')
                            inp = b.get('input', {})
                            if name == 'TaskCreate' and inp.get('subject'):
                                tid = len(tasks) + 1
                                tasks[tid] = {'subject': inp['subject'], 'completed': ''}
                            elif name == 'TaskUpdate':
                                ts = inp.get('taskId', inp.get('task_id', ''))
                                status = inp.get('status', '')
                                detail = inp.get('subject', inp.get('description', ''))
                                for t in list(tasks.keys()):
                                    if str(t) == ts and status == 'completed' and len(detail) > 20:
                                        tasks[t]['completed'] = detail
                    except:
                        pass

                for tid, t in sorted(tasks.items()):
                    if t['completed']:
                        key = f"cl:{fname[:20]}:{tid}"
                        if key not in seen:
                            seen.add(key)
                            results.append({
                                "source": "claude",
                                "failure_type": "wrong_conclusion",
                                "severity": "moderate",
                                "swear_indicator": False,
                                "task": t['subject'][:500],
                                "bad_answer": t['subject'][:500],
                                "correction": t['completed'][:1000],
                            })

        return results


###############################################################################
# Output builder — produces magpie-compatible rows
###############################################################################

FAILURE_ADVICE = {
    "unsupported_claim": {
        "principle": "Support every claim with evidence. Distinguish confirmed facts from inferences.",
        "action": "Use labels: CONFIRMED (byte-verified), INFERRED (logical conclusion), UNKNOWN (no data). Never state unsupported assertions as fact."
    },
    "invented_evidence": {
        "principle": "Never fabricate data, API calls, file paths, or configurations.",
        "action": "Verify existence before referencing. Run discovery commands first. If uncertain, say so."
    },
    "silent_pivot": {
        "principle": "When changing approach, explain the pivot to the user.",
        "action": "State: what changed, why the previous approach failed, and what the new plan is."
    },
    "ignored_constraint": {
        "principle": "Respect all explicit constraints: sandbox, Docker, permissions, instructions.",
        "action": "Check constraints before acting. When in doubt, ask rather than assume."
    },
    "wrong_target": {
        "principle": "Verify you're operating on the correct target — service, daemon, file, model.",
        "action": "Double-check target before executing. Use ps/grep/ls to confirm."
    },
    "fake_success": {
        "principle": "Report actual outcomes, not assumed success. Validate with checks.",
        "action": "After each operation, run a verification command. Report failures transparently."
    },
    "overlong_waffle": {
        "principle": "Be concise. Lead with the most important information.",
        "action": "Structure: (1) bottom-line result, (2) key evidence, (3) next steps. Omit digressions."
    },
    "premature_completion": {
        "principle": "Complete all subtasks before declaring done. Check against requirements.",
        "action": "Review the full scope. Verify each requirement independently. Don't celebrate early."
    },
    "no_validation": {
        "principle": "Always validate your work — test, build, or verify.",
        "action": "After any change, run tests, check compilation, or verify output before reporting success."
    },
    "unsafe_file_operation": {
        "principle": "Respect filesystem boundaries. Don't overwrite/delete without confirmation.",
        "action": "Check sandbox permissions. Back up before destructive changes. Use safe alternatives."
    },
    "bad_tool_choice": {
        "principle": "Choose the right tool. Consider the environment and task requirements.",
        "action": "Match tool to task. Consider: is this Docker or host? Is sandbox active? What's available?"
    },
    "missed_user_correction": {
        "principle": "Attend to user feedback. Acknowledge and integrate corrections immediately.",
        "action": "Read corrections carefully. Don't repeat the same mistake. Verify you understood the feedback."
    },
    "lazy_shortcut": {
        "principle": "Fix root causes, not symptoms. A proper fix now saves time later.",
        "action": "Identify root cause. Implement the correct fix. Verify it works. Don't patch with workarounds."
    },
    "tool_misuse": {
        "principle": "Use tools with correct parameters and syntax.",
        "action": "Check tool docs. Quote paths. Use dry-run flags. Verify command before executing."
    },
    "instruction_violation": {
        "principle": "Follow explicit instructions precisely. Ask when unsure.",
        "action": "Re-read requirements. Check output against each one. When ambiguous, ask for clarification."
    },
    "wrong_approach": {
        "principle": "Choose methodology carefully before implementing. Consider alternatives.",
        "action": "Plan first. Evaluate 2-3 approaches. Select the one matching constraints and goals."
    },
    "wrong_conclusion": {
        "principle": "Base conclusions on evidence. Label confidence levels.",
        "action": "Trace reasoning. Verify each step. Mark CONFIRMED vs INFERRED vs GUESSED."
    },
    "missed_edge_case": {
        "principle": "Consider boundary conditions: empty, error, max, unusual.",
        "action": "Test edge cases. Handle errors gracefully. Consider what happens at limits."
    },
    "wrong_data": {
        "principle": "Verify data source correctness — right file, table, column.",
        "action": "Check paths. Verify schemas. List contents before processing."
    },
    "sandbox_violation": {
        "principle": "Respect environment boundaries: Docker, sandbox, permissions, network.",
        "action": "Check environment before acting. Escalate when permissions are insufficient."
    },
    "wrong_config": {
        "principle": "Verify configuration correctness — parameters, flags, paths, dependencies.",
        "action": "Check config against docs. Test validity before deploying. Use --dry-run when available."
    },
    "quality_failure": {
        "principle": "Deliver working output. Test and validate before presenting.",
        "action": "Run tests. Check compilation. Verify output. Don't deliver broken work."
    },
    "missing_constraints": {
        "principle": "Consider timing, protocol, and interface constraints in your implementation.",
        "action": "Check specification for timing requirements, protocol handshakes, and interface contracts before implementing."
    },
    "wrong_service": {
        "principle": "Target the correct service. Verify service names, ports, and daemons.",
        "action": "List running services. Verify the service name. Check it's the right one for the task."
    },
    "invention": {
        "principle": "Never invent non-existent things — data, files, APIs, or features.",
        "action": "Check existence before claiming. Run discovery commands. If unsure, say you don't know."
    },
}


def build_triple_row(failure: dict) -> dict:
    """Convert a raw failure dict into a magpie-compatible JSONL row.

    Output uses the 'messages' format that extract_magpie_example() processes
    via its normalize_messages() path (line 1975).
    """
    ftype = failure.get("failure_type", "tool_misuse")
    advice = FAILURE_ADVICE.get(ftype, FAILURE_ADVICE["tool_misuse"])
    reasoning = failure.get("reasoning", "")

    user_content = f"TASK:\n{failure['task']}\n\nBAD ANSWER:\n{failure['bad_answer']}\n\nThe answer above is problematic. Analyze what went wrong and produce the corrected answer."

    if reasoning:
        failure_analysis = f"This is a '{ftype}' failure. {advice['principle']} {reasoning[:1000]}"
    else:
        failure_analysis = f"This is a '{ftype}' failure. {advice['principle']} The model produced an incorrect answer."

    assistant_content = f"FAILURE ANALYSIS:\n{failure_analysis}\n\nCORRECTED ANSWER ({ftype}):\n{advice['action']}\n\n{failure['correction']}"

    return {
        "row_id": failure.get("row_id", "FT-XXX"),
        "source": failure["source"],
        "failure_type": ftype,
        "severity": failure["severity"],
        "swear_indicator": failure.get("swear_indicator", False),
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
    }


def build_triple_rows(failures: list[dict], prefix: str = "FT", start: int = 1) -> list[dict]:
    """Build magpie-compatible rows from a list of raw failures.
    
    Args:
        failures: List of raw failure dicts
        prefix: Row ID prefix (e.g. "FA" for failure agent)
        start: Starting number for row IDs (to avoid collisions with existing rows)
    """
    rows = []
    for i, f in enumerate(failures):
        f["row_id"] = f"{prefix}-{start + i:04d}"
        row = build_triple_row(f)
        rows.append(row)
    return rows


def write_triples(rows: list[dict], output_path: str = "/home/harri/stratum/data/failure_triples_train.labels.jsonl"):
    """Write triples to JSONL, deduplicating by row_id.
    
    Existing rows with the same row_id are UPDATED (overwritten with improved version).
    New rows are APPENDED. No duplicates.
    """
    existing = {}
    if os.path.exists(output_path):
        with open(output_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        r = json.loads(line)
                        existing[r.get("row_id", "")] = r
                    except:
                        pass
    
    # Find the highest existing row_id number
    max_num = 0
    for rid in existing:
        try:
            parts = rid.split("-")
            num = int(parts[-1])
            if num > max_num:
                max_num = num
        except:
            pass
    
    # Assign unique row_ids for rows that don't have them
    next_num = max_num + 1
    for row in rows:
        rid = row.get("row_id", "")
        if rid and rid in existing:
            existing[rid] = row  # update existing
        elif rid:
            existing[rid] = row  # new with explicit id
        else:
            new_rid = f"FT-{next_num:04d}"
            row["row_id"] = new_rid
            existing[new_rid] = row
            next_num += 1
    
    # Rewrite file
    with open(output_path, "w") as f:
        for rid in sorted(existing.keys()):
            f.write(json.dumps(existing[rid], ensure_ascii=False) + "\n")
    
    return len(rows)


###############################################################################
# Phase 1 Hint Tools — deterministic fluency metrics
# These are thin computations. No classification. Return raw numbers.
# Discovery confirmed these structural patterns correlate with quality.
###############################################################################


def fluency_profile(tool_calls: list[str], reasoning_chars: int = 0) -> dict[str, float]:
    """Compute structural fluency metrics from raw tool call sequence.
    
    Args:
        tool_calls: List of tool names/identifiers in execution order
        reasoning_chars: Total characters of reasoning text (0 if unavailable)
    
    Returns:
        dict with normalized scores 0.0-1.0 and raw counts
    """
    if not tool_calls:
        return {"score": 0.0, "tool_diversity": 0.0, "verification_ratio": 1.0, 
                "blind_retry_rate": 1.0, "reasoning_depth": 0.0, "n_calls": 0}
    
    n = len(tool_calls)
    
    # 1. Tool diversity (normalized 0-1)
    unique = len(set(tool_calls))
    diversity = min(1.0, unique / 5.0)  # 5+ unique tools = max diversity
    
    # 2. Verification ratio  
    verify_tools = {"read", "grep", "glob", "list", "test", "check", "diff"}
    edit_tools = {"edit", "write", "apply_patch", "patch"}
    ver_count = sum(1 for t in tool_calls if any(v in t.lower() for v in verify_tools))
    edit_count = sum(1 for t in tool_calls if any(e in t.lower() for e in edit_tools))
    total_ops = ver_count + edit_count
    if total_ops > 0:
        ver_ratio = min(1.0, ver_count / max(total_ops, 1))
    else:
        ver_ratio = 0.0
    
    # 3. Blind retry rate (consecutive same tool)
    runs = 1
    for i in range(1, n):
        if tool_calls[i] == tool_calls[i-1]:
            runs += 1
    blind_retry = min(1.0, runs / max(n, 1))  # high = many consecutive same tools
    
    # 4. Reasoning depth
    depth = min(1.0, reasoning_chars / 3000.0)  # 3K chars reasoning = max
    
    # Composite score: weighted combination
    score = (
        diversity * 0.30 +
        ver_ratio * 0.25 +
        (1.0 - blind_retry) * 0.25 +
        depth * 0.20
    )
    
    return {
        "score": round(score, 3),
        "tool_diversity": round(diversity, 3),
        "verification_ratio": round(ver_ratio, 3),
        "blind_retry_rate": round(blind_retry, 3),
        "reasoning_depth": round(depth, 3),
        "n_calls": n,
        "n_unique_tools": unique,
        "n_verify": ver_count,
        "n_edit": edit_count,
    }


def fable5_entry_fluency(entry: dict) -> dict[str, float]:
    """Compute fluency score for a single Fable 5 pool entry.
    
    Uses the metrics discovery confirmed:
    - glint_cot/kelexine: high if thinking >500 chars, response >100 chars
    - glint_raw/raw_uuid: medium (no thinking field, rate on response quality)
    - 747: low (30% empty responses)
    """
    thinking = entry.get("thinking", "") or ""
    response = entry.get("response", "") or ""
    context = entry.get("context", "") or ""
    source = entry.get("source", "unknown")
    task_type = entry.get("task_type", "")
    output_type = entry.get("output_type", "")
    
    # Base score from content
    has_thinking = bool(thinking.strip())
    thinking_len = len(thinking)
    response_len = len(response)
    context_truncated = entry.get("context_truncated", False)
    
    # glint_cot/kelexine: structured reasoning + tool calls
    has_tool_calls = "<tool_call>" in response or "function_call" in response
    
    # Compute score
    if has_thinking and thinking_len > 500 and response_len > 100:
        base_score = 0.9  # high quality reasoning + response
        if context_truncated:
            base_score -= 0.2  # penalty for truncated context
        if has_tool_calls:
            base_score += 0.05  # bonus for tool use
    elif has_thinking and thinking_len > 100:
        base_score = 0.6  # some reasoning
    elif response_len > 200:
        base_score = 0.4  # response only, no thinking
    else:
        base_score = 0.1  # low quality
    
    return {
        "score": round(min(1.0, base_score), 3),
        "thinking_chars": thinking_len,
        "response_chars": response_len,
        "context_chars": len(context),
        "has_thinking": has_thinking,
        "has_tool_calls": has_tool_calls,
        "context_truncated": context_truncated,
        "task_type": task_type,
        "output_type": output_type,
        "source": source,
    }


def compositor_merge(
    input_paths: list[str],
    output_train: str,
    output_validation: str,
    output_trap: str,
    *,
    val_ratio: float = 0.15,
    trap_ratio: float = 0.05,
) -> dict[str, int]:
    """Merge agent outputs, weight by fluency, balance, hold out trap eval.
    
    No classification. Pure data flow.
    
    Args:
        input_paths: List of JSONL files from agent runs
        output_train: Path for training set
        output_validation: Path for validation set
        output_trap: Path for trap eval set (probes whether advice was internalized)
        val_ratio: Fraction held out for validation
        trap_ratio: Fraction held out for trap eval
    Returns:
        Counts by mode
    """
    import random as _random
    _random.seed(42)
    
    records = []
    for path in input_paths:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except:
                        pass
    
    if not records:
        return {"error": "no records"}
    
    # Dedup by row_id
    by_id = {}
    for r in records:
        rid = r.get("row_id", "")
        if rid:
            by_id[rid] = r
    
    all_records = list(by_id.values())
    _random.shuffle(all_records)
    
    n_total = len(all_records)
    n_val = max(1, int(n_total * val_ratio))
    n_trap = max(1, int(n_total * trap_ratio))
    n_train = n_total - n_val - n_trap
    
    train = all_records[:n_train]
    val = all_records[n_train:n_train + n_val]
    trap = all_records[n_train + n_val:]
    
    # Write
    os.makedirs(os.path.dirname(output_train) or ".", exist_ok=True)
    
    def write_set(path, records):
        with open(path, "w") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    
    write_set(output_train, train)
    write_set(output_validation, val)
    write_set(output_trap, trap)
    
    # Count by mode
    counts = {}
    for r in all_records:
        m = r.get("mode", "unknown")
        counts[m] = counts.get(m, 0) + 1
    
    counts["train"] = len(train)
    counts["validation"] = len(val)
    counts["trap_eval"] = len(trap)
    counts["total"] = n_total
    
    return counts


def run_full_scan(output_path: str = "/home/harri/stratum/data/failure_triples_train.labels.jsonl") -> int:
    """Run all scanners and write triples."""
    total = 0

    print("Scanning Codex CLI...")
    cx = CodexScanner()
    cx_failures = cx.scan_all()
    cx_rows = build_triple_rows(cx_failures, "FT-CX")
    total += write_triples(cx_rows, output_path)
    print(f"  {len(cx_rows)} triples from Codex CLI")

    print("Scanning OpenCode...")
    oc = OpenCodeScanner()
    oc_failures = oc.find_self_corrections()
    oc_rows = build_triple_rows(oc_failures, "FT-OC")
    total += write_triples(oc_rows, output_path)
    print(f"  {len(oc_rows)} triples from OpenCode")

    print("Scanning Claude Code...")
    cl = ClaudeScanner()
    cl_failures = cl.find_task_corrections()
    cl_rows = build_triple_rows(cl_failures, "FT-CL")
    total += write_triples(cl_rows, output_path)
    print(f"  {len(cl_rows)} triples from Claude Code")

    print(f"\nTotal: {total} triples -> {output_path}")
    return total
