"""Read-only local source inventory and reproducible format-testing samples.

Size/source strata test adapters across different shapes. They are NOT semantic
quality strata, task cohorts, or a representative training distribution. Large
episodes are inventoried but left out of this bounded pilot, never truncated.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3


def inventory(home: Path) -> tuple[list[dict], dict]:
    records = []
    roots = {"codex": home / ".codex/sessions", "claude": home / ".claude/projects",
             "opencode": home / ".local/share/opencode/opencode.db"}
    for kind in ("codex", "claude"):
        for path in sorted(roots[kind].rglob("*.jsonl")):
            stat = path.stat()
            records.append({"kind": kind, "source_id": str(path.resolve()),
                            "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    if roots["opencode"].is_file():
        with closing(sqlite3.connect(roots["opencode"].resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            connection.execute("PRAGMA query_only=ON")
            connection.execute("BEGIN")
            query = """
                WITH m AS (SELECT session_id, count(*) AS n, sum(length(CAST(data AS BLOB))) AS bytes
                           FROM message GROUP BY session_id),
                     p AS (SELECT session_id, count(*) AS n, sum(length(CAST(data AS BLOB))) AS bytes
                           FROM part GROUP BY session_id)
                SELECT s.id, coalesce(m.bytes,0)+coalesce(p.bytes,0), coalesce(m.n,0), coalesce(p.n,0)
                FROM session s LEFT JOIN m ON m.session_id=s.id LEFT JOIN p ON p.session_id=s.id
                ORDER BY s.id
            """
            for source_id, size, messages, parts in connection.execute(query):
                records.append({"kind": "opencode", "source_id": source_id, "bytes": size,
                                "messages": messages, "parts": parts})
    return records, {kind: str(path.resolve()) for kind, path in roots.items()}


def select(records: list[dict], *, per_stratum: int = 2, max_bytes: int = 8 * 1024 * 1024,
           seed: str = "magpie-format-pilot-v1") -> dict[str, list[str]]:
    if min(per_stratum, max_bytes) < 1:
        raise ValueError("Selection limits must be positive")
    strata = defaultdict(list)
    for record in records:
        if record["bytes"] > max_bytes:
            continue
        size = record["bytes"]
        band = 0 if size <= 1024 * 1024 else 1 if size <= 8 * 1024 * 1024 else 2
        strata[record["kind"], band].append(record)
    selected = defaultdict(list)
    for (kind, _), rows in sorted(strata.items()):
        ranked = sorted(rows, key=lambda row: (hashlib.sha256(
            (seed + "\0" + row["kind"] + "\0" + row["source_id"]).encode()).hexdigest(), row["source_id"]))
        selected[kind].extend(row["source_id"] for row in ranked[:per_stratum])
    return {kind: sorted(ids) for kind, ids in selected.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for inventory and selection artifacts")
    parser.add_argument("--home", type=Path, default=Path.home())
    parser.add_argument("--per-stratum", type=int, default=2)
    parser.add_argument("--max-bytes", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--seed", default="magpie-format-pilot-v1")
    args = parser.parse_args()
    # Explicit fresh snapshots avoid silently replacing the identities used by
    # an earlier pilot. Source databases and logs are never modified.
    if args.output.exists():
        parser.error("output already exists; choose a new inventory directory")
    records, roots = inventory(args.home)
    selected = select(records, per_stratum=args.per_stratum, max_bytes=args.max_bytes, seed=args.seed)
    counts = Counter(record["kind"] for record in records)
    excluded = Counter(record["kind"] for record in records if record["bytes"] > args.max_bytes)
    report = {"roots": roots, "records": records, "counts": dict(counts),
              "source_bytes": {kind: sum(r["bytes"] for r in records if r["kind"] == kind) for kind in counts},
              "selected_counts": {kind: len(ids) for kind, ids in selected.items()},
              "excluded_above_pilot_byte_limit": dict(excluded),
              "selection": {"method": "hash-ranked-within-source-and-byte-size-band", "seed": args.seed,
                            "per_stratum": args.per_stratum, "max_bytes": args.max_bytes},
              "limits": ["Format testing only; no semantic quality or task-cohort claim.",
                         "Whole-episode adapters still materialize one episode in memory.",
                         "Above-limit episodes remain in the inventory and source logs; no truncation."]}
    args.output.mkdir(parents=True)
    (args.output / "inventory.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    for kind, ids in selected.items():
        (args.output / (kind + ".ids.json")).write_text(json.dumps(ids, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("counts", "source_bytes", "selected_counts", "excluded_above_pilot_byte_limit")}, indent=2))


if __name__ == "__main__":
    main()
