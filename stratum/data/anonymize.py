"""NIST SP 800-188 PII anonymization for ML training data.

Implements de-identification via suppression-with-placeholder for the PII
classes defined in NIST Special Publication 800-188 *"De-Identifying Government
Datasets: Techniques and Governance"*:

- Credentials (API keys, tokens)
- Electronic contact (email addresses)
- Network identifiers (IP addresses)
- Directory paths containing user home directories
- Long hashes (git commits, quasi-identifiers via git history)

Each pattern uses a unique ``[PLACEHOLDER]`` token so downstream consumers
can identify what was redacted without recovering the original value.
Placeholders are designed to never collide with each other.
"""

from __future__ import annotations

import json
import re
from typing import Any


# ---- NIST SP 800-188 PII patterns (ordered by specificity) ----

_PII_PATTERNS: list[tuple[re.Pattern, str]] = [
    # 1. API keys and tokens (high-entropy credentials)
    #    OpenAI: sk-<40+ hex/alnum>
    #    HuggingFace: hf_<20+ alnum>
    #    GitHub: ghp_/gho_/ghu_<36+ alnum>
    #    Anthropic: sk-ant-<...>
    #    Discord: <...>
    (re.compile(
        r"\b("
        r"sk-[A-Za-z0-9]{20,}"
        r"|hf_[A-Za-z0-9]{20,}"
        r"|gh[opu]_[A-Za-z0-9]{36,}"
        r"|sk-ant-[A-Za-z0-9]{20,}"
        r"|xox[bpras]-[A-Za-z0-9-]{20,}"
        r")\b"
    ), "[REDACTED]"),

    # 2. Email addresses (RFC 5322 simplified)
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[EMAIL]"),

    # 3. IPv4 addresses
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[IP]"),

    # 4. IPv6 addresses (RFC 4291 basic — colon-hex notation)
    (re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b"), "[IP]"),
    (re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){1,7}:?\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[IP]"),

    # 5. Home directory paths — replaces any /home/<name>/ or /Users/<name>/
    #    so that username is not recoverable from the path structure.
    (re.compile(r"/home/[\w.-]+(?:/|(?=\s|$))"), "/home/[USER]/"),
    (re.compile(r"/Users/[\w.-]+(?:/|(?=\s|$))"), "/Users/[USER]/"),

    # 6. Git commit SHAs and other long hex hashes (quasi-identifiers via
    #    git history).  40-char hex strings are almost certainly git SHAs.
    (re.compile(r"\b[0-9a-f]{40}\b"), "[HASH]"),
]


def anonymize_pii(text: str) -> str:
    """Remove or suppress PII in *text* per NIST SP 800-188 patterns.

    Each PII class is replaced with a stable ``[PLACEHOLDER]`` token.
    The replacement is idempotent: applying it twice to the same text
    produces the same result, and already-anonymized text is unchanged.
    """
    for pattern, replacement in _PII_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def anonymize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Anonymize PII in a list of OpenAI-format messages.

    Applies ``anonymize_pii()`` to:
    - Every message's ``content`` text (string content only)
    - Every ``tool_calls[].function.arguments`` JSON string
    - Every tool result message's ``content`` text

    Non-text fields (IDs, roles) are not touched — they are structural,
    not PII.
    """
    out: list[dict[str, Any]] = []
    for msg in messages:
        copied = dict(msg)

        if isinstance(copied.get("content"), str):
            copied["content"] = anonymize_pii(copied["content"])

        for tc in copied.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            if not isinstance(fn, dict):
                continue
            if isinstance(fn.get("arguments"), str):
                fn["arguments"] = anonymize_pii(fn["arguments"])

        out.append(copied)

    return out


# ---- Self-test ----
if __name__ == "__main__":
    # Quick smoke
    samples = [
        "/home/harri/turboquant/codex/",
        "/Users/harri/projects/",
        "email me at harri@example.com",
        "API key: sk-abc123def456ghi789jkl012mno345pqr",
        "token: hf_abcdefghijklmnopqrstuvwxyz0123456789",
        "github: ghp_abcdefghijklmnopqrstuvwxyz0123456789abcd",
        "server: 192.168.1.1",
        "commit abcdef0123456789abcdef0123456789abcdef01",
    ]
    for s in samples:
        result = anonymize_pii(s)
        changed = " → " if result != s else " (unchanged)"
        print(f"  {s!r}{changed}{result!r}")
