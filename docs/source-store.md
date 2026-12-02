# Indexed source snapshots

`stratum.data.source_store` captures Codex or Claude JSONL without loading whole
sessions. Original bytes are copied once into a fresh snapshot directory;
SQLite stores line offsets, hashes, small metadata and explicit tool-call/result
locators. The existing whole-session normalizer remains available for bounded,
complete captures. Partial evidence lookup is a separate inspection interface.

This is the scalable evidence-access layer, not semantic selection, reconstructed
actor prompts, or a training exporter. It currently supports Codex and Claude
files; OpenCode still uses its existing read-only SQLite adapter.

## Operation

```bash
# Inputs are explicit files; no implicit recursive corpus run or size filtering.
python3 -m stratum.data.source_store build codex /tmp/codex.store \
  /path/to/session.jsonl --parse-bytes 1048576

# Independently hash the complete captured source, including unindexed records.
python3 -m stratum.data.source_store verify /tmp/codex.store --source-id 1

# Exact original records around a known source-native call ID and its indexed
# observations. A request over budget fails; it does not truncate evidence.
python3 -m stratum.data.source_store inspect /tmp/codex.store --source-id 1 \
  --call-id SOURCE_CALL_ID --context-records 8 --max-bytes 2097152 \
  --output /tmp/call.evidence.json

# Complete small sources can bridge to the normalizer and existing tokenizer.
# Large sources fail this command's byte or record budget before payload reads.
python3 -m stratum.data.source_store normalize /tmp/codex.store --source-id 1 \
  --max-bytes 8388608 --output /tmp/session.normalized.jsonl
```

Build and export require fresh output paths. Captures publish their directory
after successful construction; a detected change to a source during capture
refuses publication. Individual evidence/normalized exports publish completed
files with an atomic no-replacement operation. No source logs are modified.
Index lookup opens SQLite read-only and checks its checksum on opening. Each
retrieved record is checked against its byte checksum. `verify` separately
checks the entire snapshot; bounded lookups do not reread gigabytes each time.

The manifest records per-source byte count, full SHA-256, physical line and
nonblank record counts, parse statuses, and indexed tool-call/result counts.
Source IDs are deterministic integers assigned by sorted original path within
one store. Use the captured source hash plus original path as a cross-store
identity, not the local integer alone.

`read_records(source_id, start, stop, max_bytes=...)` reads half-open nonblank
record ordinals. Locators retain physical line, byte offset, byte length and
checksum. JSON pointers in interaction rows address the decoded source line,
not the projected message list. Blank lines and original newline conventions
remain in the complete snapshot. Invalid bytes also remain exact there.

## Bounds and interpretation

Capture retains a configurable JSON parse prefix plus fixed-size I/O chunks;
an oversized record is never assembled in memory just to skip it. All bytes
are still captured and hashed. Oversized/invalid/non-object records have
explicit parse statuses. Supported metadata extraction covers Codex response
function/custom calls and outputs, and Claude content-block tool uses/results.
Valid unknown schemas remain captured but this index does not promise to find
all possible embedded actions. `indexed` describes supported metadata parsing,
not a certificate of full projection or semantic coverage.

Read budgets apply to total original bytes in a requested view. A separate
4,096-record ceiling bounds metadata for tiny records. Repeated lookups cache
unindexed-status counts for at most 16 sources, avoiding a full-session scan
per decision. Decoded Python objects can occupy more memory than their encoded
bytes; these limits are not an exact process-RSS ceiling.

Evidence packets always declare `context_completeness: partial`,
`purpose: evidence_inspection`, and `training_ready: false`. Nearby storage
records can include sibling actions or observations; they must not be used as
the actor's historical prompt. Matching IDs establish only a candidate link
in storage order. Duplicate calls/results, backwards order or unparsed records
keep `link_status` unresolved. Even `unique_indexed_storage_order` proves no
causal relationship or runtime equivalence.

Complete normalization exports preserve original storage identity, snapshot
hash and capture completeness in provenance. The normalizer and tokenizer still
apply their existing fidelity checks. Partial packets have no route through
the normalization command; splitting a giant session does not automatically
create valid independent training trajectories.

## Real-source validation — 2026-11-04

Artifacts: ignored `out/data-path-2026-11-04/large-codex.store` and
`large-claude.store`. These snapshots contain private logs. Do not publish their
payloads or commit them to Git.

| Measurement | Codex | Claude |
| --- | ---: | ---: |
| Captured bytes | 2,932,984,263 | 238,450,370 |
| Source records | 283,306 | 42,497 |
| Indexed tool calls | 41,760 | 7,126 |
| Indexed tool results | 41,796 | 7,125 |
| Oversized metadata records (>1 MiB) | 454 | 1 |
| Invalid JSON records | 1 | 0 |
| Capture elapsed seconds | 57.26 | 6.66 |
| Process peak RSS before capture (KiB) | 297,608 | 298,060 |
| Process peak RSS after capture (KiB) | 313,388 | 308,216 |

RSS includes the package's Python/PyTorch imports. The before/after peak
differences are observations for these runs, not a general memory guarantee.
Both captures ran concurrently, so timing is not an isolated throughput benchmark.

Full snapshot checksums were independently verified. Across 100 evenly spaced
indexed calls per source, all 200 bounded evidence requests succeeded: 600 source
records / 1,916,809 bytes for Codex and 600 / 2,903,121 bytes for Claude. Every
retrieved record's checksum was checked. This measures retrieval across the log,
not semantic sampling quality. All links remained unresolved because oversized
records prevent an exhaustive ID-uniqueness claim. No evidence was silently
marked complete to improve the success count.

A complete small Codex capture also reconstructed the same source record,
messages, episode, decision windows, structural evidence and normalization audit
as the direct adapter. Provenance additionally identifies the exact snapshot.

Tests cover chunk-boundary UTF-8/newlines, missing final newline, malformed and
non-object records, oversized lines, budget checks before payload I/O, duplicate
and backwards IDs, source isolation, corruption, changing sources, retained
Claude parent data, complete normalization after original deletion, bounded
metadata caching and traced allocation on an oversized synthetic record.

## Next consumer

Semantic evaluation should request evidence from this store with explicit
context requirements, retain source pointers in judgments, and abstain when
those requirements cannot be satisfied. Before training export, larger decision
views still need branch/concurrency resolution, actor-context reconstruction,
model-length policy, task grouping, deduplication and held-out splits. Parsing
metadata from oversized records also needs a bounded strategy; their bytes are
safe, but their actions are not yet exhaustively indexed.
