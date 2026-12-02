#!/usr/bin/env python3
"""Export all ``todoreasoning/`` sessions as a uniform HuggingFace ``messages`` dataset.

Handles three session types transparently:

1. **Opencode sessions** (01-12) — ``todo_chain.json`` has ``[{content, status, ...}]``
2. **Codex CLI session rollouts** (15-24) — ``session.json`` has ``session_path``
   pointing to a Codex rollout file with ``update_plan`` calls and reasoning.
3. **Claude/Fable variant** (25) — ``todo_chain.json`` has ``[{task_id, title, transitions}]``

Every session produces the **same message shape**::

    [developer, user, assistant(<reasoning> + update_plan), tool]

Usage::

    python3 scripts/export_todoreasoning.py --out-dir out/todoreasoning-v1
    python3 scripts/export_todoreasoning.py --out-dir out/todoreasoning-v1 --no-anonymize
    HF_TOKEN=... python3 scripts/export_todoreasoning.py \\
        --out-dir out/todoreasoning-v1 \\
        --publish-to h4rm0n1c/stratum-todoreasoning-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stratum.data.anonymize import anonymize_pii, anonymize_messages
from stratum.data.magpie import (
    normalize_codex_response_items,
    codex_response_items_to_openai_messages,
)


# ---- Helpers ---------------------------------------------------------------
_SES_ID_RE = re.compile(r"ses_[0-9a-f]+")
_SESSIONS_DIR = Path.home() / ".codex" / "sessions"


def _stable_session_hash(session_id: str, dir_name: str = "") -> str:
    raw = session_id or dir_name or "unknown"
    match = _SES_ID_RE.search(raw)
    if match:
        raw = match.group(0)
    h = hashlib.sha256(raw.encode()).hexdigest()[:12]
    return f"ses_{h}"


def _call_id(seed: str, suffix: str) -> str:
    h = hashlib.sha256(f"{seed}_{suffix}".encode()).hexdigest()[:16]
    return f"call_{h}"


def _read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _index(src_dir: Path) -> list[tuple[int, Path]]:
    entries: list[tuple[int, Path]] = []
    for child in sorted(src_dir.iterdir()):
        if not child.is_dir():
            continue
        try:
            num = int(child.name.split("-")[0])
        except (ValueError, IndexError):
            continue
        entries.append((num, child))
    return sorted(entries)


# ---- Codex rollout reader (sessions 15-24) ---------------------------------
def _find_rollout_path(meta: dict) -> Path | None:
    """Resolve the Codex CLI rollout file from session metadata."""
    spath = meta.get("session_path")
    if not isinstance(spath, str) or not spath:
        return None
    candidate = _SESSIONS_DIR / spath
    if candidate.exists():
        return candidate
    return None


def _read_codex_rollout(
    rollout_path: Path, meta: dict
) -> tuple[str, list[dict], str | None]:
    """Read a Codex CLI rollout file and extract reasoning + update_plan calls.

    Returns (reasoning_text, plan_steps, prompt).
    """
    raw_items: list[dict] = []
    with open(rollout_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("type") == "response_item":
                payload = obj.get("payload")
                if isinstance(payload, dict):
                    raw_items.append(payload)

    if not raw_items:
        return "", [], None

    # Normalize through the magpie pipeline
    normalized = normalize_codex_response_items(raw_items)
    if not normalized:
        return "", [], None

    messages = codex_response_items_to_openai_messages(normalized)

    # Extract reasoning from assistant messages
    reasoning_parts: list[str] = []
    for m in messages:
        if m.get("role") == "assistant":
            content = m.get("content", "") or ""
            ridx = content.find("<reasoning>")
            if ridx >= 0:
                end = content.find("</reasoning>", ridx)
                if end >= 0:
                    reasoning_parts.append(content[ridx + len("<reasoning>"):end].strip())

    reasoning_text = "\n\n".join(reasoning_parts)

    # Extract update_plan calls — collect all plan items from all calls
    seen_steps: set[str] = set()
    plan: list[dict] = []
    # Process messages in reverse so the last update_plan for each step wins
    for m in reversed(messages):
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", {})
            if fn.get("name") != "update_plan":
                continue
            try:
                args = json.loads(fn.get("arguments", "{}"))
            except (json.JSONDecodeError, TypeError):
                continue
            for step in args.get("plan", []):
                if not isinstance(step, dict):
                    continue
                s = step.get("step", "")
                if s and s not in seen_steps:
                    seen_steps.add(s)
                    plan.append({"step": s, "status": step.get("status", "pending")})

    plan.reverse()  # back to chronological

    # Derive a user prompt from the session title
    prompt = meta.get("title", "") or ""

    return reasoning_text, plan, prompt


# ---- Session reader --------------------------------------------------------
def read_session(session_dir: Path) -> dict | None:
    """Read a session directory.

    Returns meta + either ``codex_rollout`` info or ``todo_chain`` + ``reasoning``.
    """
    meta = _read_json(session_dir / "session.json")
    if not isinstance(meta, dict):
        return None

    verification = _read_json(session_dir / "verification.json") if (session_dir / "verification.json").exists() else {}
    if not isinstance(verification, dict):
        verification = {}

    rollout_path = _find_rollout_path(meta)
    if rollout_path is not None:
        reasoning_text, plan_steps, prompt = _read_codex_rollout(rollout_path, meta)
        return {
            "meta": meta,
            "verification": verification,
            "source_kind": "codex_rollout",
            "reasoning_text": reasoning_text,
            "plan_steps": plan_steps,
            "derived_prompt": prompt,
        }

    # Fallback: read todo_chain + reasoning_excerpts
    todo_chain = _read_json(session_dir / "todo_chain.json") if (session_dir / "todo_chain.json").exists() else []

    reasoning: list[dict] = []
    for name in ("reasoning_excerpts.jsonl", "reasoning_excerpts.json"):
        path = session_dir / name
        if path.exists():
            data = _read_json(path)
            if isinstance(data, list):
                reasoning = [e for e in data if isinstance(e, dict)]
                break

    return {
        "meta": meta,
        "verification": verification,
        "source_kind": "todo_chain",
        "todo_chain": todo_chain if isinstance(todo_chain, list) else [],
        "reasoning": reasoning,
    }


# ---- Message builder -------------------------------------------------------
def build_messages(session: dict, *, anonymize: bool) -> list[dict]:
    """Build an OpenAI-format message chain.

    Every session produces the same shape::

        [developer, user, assistant(<reasoning> + update_plan), tool]
    """
    meta = session["meta"]
    verification = session["verification"]
    session_title = meta.get("title", "") or ""
    session_id = meta.get("session_id", "")
    seed = session_id or session_title

    msgs: list[dict] = []

    # ---------- developer message ----------
    dev_parts = [f"Session: {session_title}"]
    agent = meta.get("agent", "")
    if agent:
        dev_parts.append(f"Agent: {agent}")
    verdict = verification.get("verdict", "")
    if verdict:
        dev_parts.append(f"Verdict: {verdict}")
    tokens = meta.get("tokens", {})
    if isinstance(tokens, dict) and tokens.get("reasoning"):
        dev_parts.append(f"Reasoning tokens: {tokens['reasoning']}")
    dev_text = "\n".join(dev_parts)
    if anonymize:
        dev_text = anonymize_pii(dev_text)
    if dev_text.strip():
        msgs.append({"role": "developer", "content": dev_text.strip()})

    # ---------- user message ----------
    prompt = ""
    source_kind = session.get("source_kind", "")

    if source_kind == "codex_rollout":
        prompt = session.get("derived_prompt") or session_title
    else:
        prompt = re.sub(r"^(?:Complete |Implement |Fix |Add |Audit |Create |Port )?", "", session_title).strip()
    if not prompt:
        prompt = session_title
    if anonymize:
        prompt = anonymize_pii(prompt)
    msgs.append({"role": "user", "content": prompt})

    # ---------- assistant message ----------
    assistant_parts: list[str] = []
    tool_calls: list[dict] = []
    plan: list[dict] = []

    if source_kind == "codex_rollout":
        # Reasoning from Codex rollout
        reasoning_text = session.get("reasoning_text", "")
        if reasoning_text:
            if anonymize:
                reasoning_text = anonymize_pii(reasoning_text)
            assistant_parts.append(f"<reasoning>\n{reasoning_text}\n</reasoning>")
        # Plan steps from update_plan calls
        plan = session.get("plan_steps", [])

    else:
        # Reasoning excerpts
        reasoning_texts: list[str] = []
        for excerpt in session.get("reasoning", []):
            text = excerpt.get("text", "") or excerpt.get("content", "") or ""
            if text.strip():
                reasoning_texts.append(text.strip())
        if reasoning_texts:
            joined = "\n\n".join(reasoning_texts)
            if anonymize:
                joined = anonymize_pii(joined)
            assistant_parts.append(f"<reasoning>\n{joined}\n</reasoning>")

        # Todo chain → plan
        todos = session.get("todo_chain", [])

        if isinstance(todos, list) and todos:
            first = todos[0] if isinstance(todos[0], dict) else {}
            # Claude variant: [{task_id, title, transitions}]
            if "task_id" in first:
                for t in todos:
                    if not isinstance(t, dict):
                        continue
                    title = t.get("title") or t.get("content") or ""
                    if not isinstance(title, str):
                        continue
                    status = "pending"
                    transitions = t.get("transitions", [])
                    if isinstance(transitions, list) and transitions:
                        last = transitions[-1]
                        if isinstance(last, dict):
                            status = last.get("status", "completed")
                    plan.append({"step": title.strip(), "status": status.strip()})
            else:
                # Standard opencode: [{content, status}]
                for t in todos:
                    if not isinstance(t, dict):
                        continue
                    content = t.get("content") or t.get("title") or ""
                    if not isinstance(content, str):
                        content = str(content)
                    if anonymize:
                        content = anonymize_pii(content)
                    status = t.get("status", "pending")
                    plan.append({"step": content.strip(), "status": status.strip()})

        elif isinstance(todos, dict):
            # Codex aggregated stats: {total_starts, total_completes}
            starts = todos.get("total_starts", 0)
            completes = todos.get("total_completes", 0)
            if starts:
                plan.append({
                    "step": f"Process {starts} Codex CLI tasks ({completes} completed)",
                    "status": "completed" if completes >= starts else "in_progress",
                })

    # Build tool calls from plan
    if plan:
        call_id = _call_id(seed, "plan_0")
        tool_calls.append({
            "id": call_id,
            "type": "function",
            "function": {
                "name": "update_plan",
                "arguments": json.dumps({"plan": plan}, ensure_ascii=False),
            },
        })

    assistant_content = "\n\n".join(part for part in assistant_parts if part) or ""
    msg: dict[str, Any] = {"role": "assistant"}
    msg["content"] = assistant_content
    if tool_calls:
        msg["tool_calls"] = tool_calls
    msgs.append(msg)

    # ---------- tool result ----------
    result_text = f"Session completed. Verdict: {verdict}" if verdict else "Session completed."
    if anonymize:
        result_text = anonymize_pii(result_text)
    result_call_id = tool_calls[0]["id"] if tool_calls else _call_id(seed, "result")
    msgs.append({
        "role": "tool",
        "tool_call_id": result_call_id,
        "content": result_text,
    })

    return msgs


# ---- Row metadata ----------------------------------------------------------
def enumerate_session(session: dict, dir_name: str = "") -> dict:
    meta = session["meta"]
    verification = session["verification"]
    return {
        "session_id": _stable_session_hash(meta.get("session_id", ""), dir_name),
        "title": meta.get("title", "") or "",
        "verdict": verification.get("verdict", "unknown"),
        "reasoning_tokens": (
            meta.get("tokens", {}).get("reasoning", 0)
            if isinstance(meta.get("tokens"), dict) else 0
        ),
        "agent": meta.get("agent", ""),
        "source_kind": session.get("source_kind", "todo_chain"),
    }


# ---- Dataset card ----------------------------------------------------------
_DATASET_CARD = """\
---
license: apache-2.0
tags:
- reasoning
- tool-use
- codex
language:
- en
size_categories:
- 1K<n<10K
---

# Stratum TodoReasoning Dataset

High-quality reasoning traces where the model planned and executed
multi-step tasks tracked via update_plan tool calls.

## Source

{tot_sessions} sessions from three sources:

- **Opencode sessions**: multi-step engineering tasks managed via
  ``todowrite`` — normalised to ``update_plan``.
- **Codex CLI rollouts**: full Codex CLI sessions with ``update_plan``
  calls and reasoning traces.
- **Claude/Fable variant**: Claude Code task-management traces.

## Annotation

Every session uses the same four-message shape:

1. **Developer** — session metadata (title, agent, verdict, token count).
2. **User** — task prompt.
3. **Assistant** — chain-of-thought reasoning in
   ``<reasoning>...</reasoning>`` (when available) plus ``update_plan``
   tool call with the full step plan.
4. **Tool** — completion summary.

## PII Handling (NIST SP 800-188)

All PII suppressed per NIST SP 800-188:

- API keys / tokens → ``[REDACTED]``
- Email addresses → ``[EMAIL]``
- IP addresses → ``[IP]``
- ``/home/<user>/`` → ``/home/[USER]/``
- Git SHAs → ``[HASH]``

## Normalization

Processed through the Stratum magpie normaliser:

- ``todowrite`` → ``update_plan``
- Non-Codex tool names → Codex equivalents
- ``toolu_`` / ``chatcmpl-tool-`` IDs → ``call_`` prefix

## Build

```
{commands}
```
"""


def write_dataset_card(out_dir: Path, total: int, commands: str) -> None:
    (out_dir / "README.md").write_text(
        _DATASET_CARD.format(tot_sessions=total, commands=commands),
        encoding="utf-8",
    )


# ---- Main ------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Export todoreasoning as HF dataset")
    ap.add_argument("--src", default=str(Path.home() / "todoreasoning"),
                    help="Source directory (default: ~/todoreasoning)")
    ap.add_argument("--out-dir", default="out/todoreasoning-v1",
                    help="Output directory")
    ap.add_argument("--no-anonymize", dest="anonymize", action="store_false",
                    help="Skip PII anonymisation")
    ap.add_argument("--seed", type=int, default=42,
                    help="Random seed for train/val split")
    ap.add_argument("--val-ratio", type=float, default=0.05,
                    help="Validation split ratio (default: 0.05)")
    ap.add_argument("--publish-to", default=None,
                    help="HF repo to upload to")
    args = ap.parse_args()

    src_dir = Path(args.src).expanduser().resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not src_dir.is_dir():
        print(f"ERROR: source directory not found: {src_dir}", file=sys.stderr)
        sys.exit(1)

    sessions = _index(src_dir)
    if not sessions:
        print(f"ERROR: no session directories found in {src_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(sessions)} sessions in {src_dir}")
    print(f"  PII anonymization: {'ENABLED' if args.anonymize else 'DISABLED'}")

    all_rows: list[dict] = []
    skipped = 0

    for num, session_dir in sessions:
        label = session_dir.name
        try:
            session = read_session(session_dir)
            if not session:
                skipped += 1
                continue

            messages = build_messages(session, anonymize=args.anonymize)
            if len(messages) < 2:
                skipped += 1
                continue

            meta_row = enumerate_session(session, dir_name=label)
            row = {"messages": messages, **meta_row}
            all_rows.append(row)

        except Exception as exc:
            print(f"  SKIP {label}: {exc}", file=sys.stderr)
            skipped += 1

    # Shuffle and split
    rng = random.Random(args.seed)
    rng.shuffle(all_rows)
    split_idx = max(1, int(len(all_rows) * (1 - args.val_ratio)))
    train = all_rows[:split_idx]
    val = all_rows[split_idx:]

    # Write outputs
    def _write_jsonl(rows: list[dict], path: Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    _write_jsonl(train, out_dir / "train.jsonl")
    _write_jsonl(val, out_dir / "validation.jsonl")

    commands = f"python3 scripts/export_todoreasoning.py --src {args.src} --out-dir {args.out_dir}"
    write_dataset_card(out_dir, len(all_rows), commands)

    # Report
    kinds: dict[str, int] = {}
    for r in all_rows:
        k = r.get("source_kind", "unknown")
        kinds[k] = kinds.get(k, 0) + 1
    print(f"\nWrote {len(train)} train + {len(val)} validation = {len(all_rows)} total to {out_dir}")
    print(f"Skipped {skipped} sessions")
    print(f"\nSession types:")
    for k, c in sorted(kinds.items()):
        print(f"  {k}: {c}")

    # Optionally publish
    if args.publish_to:
        try:
            from huggingface_hub import HfApi, create_repo
            api = HfApi()
            create_repo(args.publish_to, exist_ok=True)
            api.upload_folder(
                repo_id=args.publish_to,
                folder_path=str(out_dir),
                path_in_repo=".",
            )
            print(f"Published to https://huggingface.co/{args.publish_to}")
        except Exception as exc:
            print(f"WARNING: publish failed: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
