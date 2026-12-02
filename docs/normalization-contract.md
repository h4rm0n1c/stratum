# Magpie normalization boundary

**Current checkpoint — 2026-11-04:** normalization v4 canonicalizes decoded JSON
objects before projection so saved envelopes reconstruct deterministically;
source strings remain exact. Episode v2 uses compact conservative OpenCode
visibility selectors. Selected local source identities can be supplied with
`--source-ids ids.json`; missing requested identities fail publication. Outputs
inside a source directory are refused. See [data-path progress](data-path-progress-2026-11-04.md)
for tested tokenization, real pilot results, and remaining architectural gaps.
The dated checkpoints below describe earlier states.

**Implementation checkpoint — 2026-10-19:** normalization v3 now keeps source
calls/results together and stores target translations as unvalidated proposals.
It adds source-pointer episodes, decision windows, ordered structural evidence,
and an atomic review-pack preparation/validation command. The old runner's
keyword scoring and quota extraction are retired. Read the current
[episode review contract](episode-review-contract.md) for operation, source
coverage, and limits; the v2 verification history below remains historical.

**Architecture review — 2026-10-19:** read
[intent versus implementation](intent-versus-implementation-2026-10-19.md)
before extending this boundary. Translated calls must not be paired with
source-runtime results whose formatting or environment is not equivalent.
Translation proposals now retain explicit unresolved obligations; neither
`normalized` status nor matching counts establishes interaction fidelity.

Resumed 2026-10-18. This implements the first normalization milestone from
`/home/harri/magpie-failure-triples/IMPLEMENTATION_GAP.md`. Semantic extraction,
RL composition, and REAP calibration selection remain separate unfinished stages.

**Follow-up — 2026-10-19:** top-level visible Codex reasoning and custom tool
namespaces now survive projection. This continuation also preserves mixed tool
results and tool-result whitespace, retains thinking-only blocks, and adds
source/projected action and result counts. Rendering refuses several previously
silent losses. Much of the Codex response-item and custom/MCP support predated
this resumed implementation; these changes extend that work.

This remains an implemented first pass, not a completed fidelity milestone.
Keeping raw evidence alone does not establish correctness of chat or rendered
training output. Target runtime/schema validation and real tokenizer coverage
remain open.

## Record contract

`stratum.data.normalization.normalize_record()` calls `extract_magpie_example()`
once and returns a versioned envelope:

- `source_record`: the complete decoded input, including fields the chat projection
  cannot represent. This is the authoritative evidence; `messages` is a projection.
- `provenance`: source kind, stable storage identity, group identity, original-record
  SHA-256, and adapter-specific paths/line ranges or database identity.
- `messages`, `tools`, `text`, `processor`: the existing Magpie interface, extended
  to preserve developer roles, tool errors, empty results, and visible reasoning.
- `normalization`: code fingerprint, status, issues, and translation decisions with
  original tool names and arguments, plus `projection_counts` for source/projected
  calls and results. Count mismatches require review. Decode failures retain their raw line.

Statuses are `normalized`, `needs_translation`, or `needs_review`. **None means
training-ready.** Every envelope explicitly has `training_ready: false`. Native
tool names are retained, but their runtime schemas are not certified. Unknown
roles, broken call/result links, known unsupported content, and unavailable
reasoning projections are surfaced for review. The issue inventory is not an
exhaustive validator of every possible source format.

Layer 1 maps supported argument shapes only. Whole-file reads, simple shell
commands, image paths, complete compatible todo lists, explicitly identified
Python code, and existing target patch grammar have guarded translations.
Ranges, timeouts, replacement semantics, todo metadata, search dialects, browser
actions, and other contextual operations remain in the source vocabulary.
Original arguments always remain available in the source and translation audit.
Translated calls with source schemas require downstream schema reconciliation;
the normalizer does not falsely rename a schema whose parameters still differ.

Chat-template rendering now rejects tool-dropping fallback by default. A caller
must explicitly opt into the legacy lossy behavior with
`allow_lossy_tool_fallback=True`. Visible `reasoning_content` must survive the
native template's text rendering before its tokens are accepted. The manual Qwen
fallback preserves reasoning and result whitespace, rejects unknown roles and
orphan/out-of-order tool results whose identity its format cannot represent, and
refuses the special no-user-query fallback when tool schemas would be omitted.
Mixed or annotated tool-result blocks are serialized together as JSON rather
than retaining only their plain text. Raw evidence remains authoritative; this
does not make unsupported multimodal content usable by a text-only model.

## Storage adapters and operation

```bash
# A small, explicit inspection run; the default has no record cap.
python3 -m stratum.data.normalization_sources codex \
  "$HOME/.codex/sessions" /tmp/codex-normalized.jsonl --limit 2

python3 -m stratum.data.normalization_sources opencode \
  "$HOME/.local/share/opencode/opencode.db" /tmp/opencode-normalized.jsonl --limit 3
```

Kinds: `codex`, `claude`, `opencode`, `pool`, `jsonl`, `hf_dataset`.
`claude_segments` remains a compatibility alias, now reading complete sessions.
The Magpie project's `pipeline/normalize_source.py` delegates to this module;
`run_pipeline.py normalize` uses versioned caches and all discovered Claude
projects. Full normalization was **not** launched during this milestone.

Local adapters process all discovered records without minimum-size, agent-name,
token-count, first-N-files, reasoning-length, or result-length quality filters.
OpenCode uses a read-only SQLite connection and a consistent read transaction.
Hugging Face uses `datasets.load_dataset(streaming=True)` with the requested
configuration, split, and revision; it requires the optional `datasets` package.
Its adapter was verified with a mocked stream, not a remote corpus download.

Each output has a `.jsonl.manifest.json` sidecar with counts, issues, deferred
translations, source state, and output checksum. Temporary files and atomic
replacement prevent a failed build from publishing partial JSONL. Cache reuse
requires matching code, adapter, request, source state, and output checksum.
Unpinned HF revisions are never reused. Source mutation during a run invalidates
cache reuse. Local source state uses path/size/mtime (including SQLite WAL), not
a full source-content scan. A deliberately preserved size/mtime can evade that
check; per-record hashes still identify the actual captured evidence.

Extraction preflight refuses stale and legacy JSONL, rather than mixing old
lossy outputs with these envelopes. Obsolete outputs in `work/normalized` must
be moved aside or regenerated before extraction. This preflight does not make
the prototype extraction agent semantically correct.

## Verification and remaining work

The focused normalization tests cover guarded translation, source preservation,
malformed records, full observations/reasoning, read-only database access,
pinned HF streaming, cache invalidation, and failed-build recovery.

Verification on 2026-10-19: the focused Magpie suites pass 171 tests.
`python3 -m pytest tests -q` reports 465 passed, 23 skipped, and the existing
`test_qwen_style_tuple_gate_output_uses_logits_tensor` failure in `test_moe.py`.
That router failure was present before this milestone. Source-to-projection
checks cover nine input forms, malformed structures, deterministic JSON key
ordering, and rendering failure cases. Template tests use stubs and a byte
tokenizer; no real Hugging Face tokenizer was available in this environment.
Hardware smoke scripts outside `tests/` require dependencies absent from the
system Python environment (`transformers`, `bitsandbytes`); they were not
validated here. Python compilation and `git diff --check` pass. Pipeline
preflight was previously exercised with both a legacy artifact (rejected) and a
current one (accepted), with the agent call replaced by a local stub so no
extraction/inference was launched.

Live local smoke artifacts are under
`/home/harri/magpie-failure-triples/work/normalization-v2-smoke/`:

- Three OpenCode sessions: 185 calls and 185 results; 112 messages contain
  reasoning; 10 calls deferred for contextual translation.
- One Claude session: two calls and two results; both translations deferred.
- One Codex session with tool traffic: one call and one result; previously
  missing visible reasoning now survives, with no review issues in this session.

A further compatibility probe checked ten Codex and ten Claude files, selected
at evenly spaced sorted paths among files up to 1 MB. All 234 Codex and 129
Claude calls/results matched their projected counts; no records failed to
normalize. Eight Codex sessions still require review, with 153 opaque-reasoning
markers and 61 unavailable reasoning projections. Claude had no review issues;
seven sessions need contextual tool translation. The aggregate report is
`work/normalization-v2-smoke/coverage-report.json` in the Magpie project.

These are bounded plumbing checks, not corpus coverage or quality estimates.
Matching counts do not prove argument, ordering, or runtime equivalence for an
entire corpus. The sample excludes large sessions. Generic user/assistant text
still passes through legacy whitespace trimming in some formats; unsupported
content, opaque reasoning, and target-specific tool error/status rendering need
further fidelity work.
Adapters stream the corpus but materialize one complete local session at a time;
very large sessions still require memory proportional to that session and its
projections. Safe chunking and lineage across chunks remain to be designed.

Next: build a corpus inventory and measure source-specific coverage, then add
Layer 2 contextual translation with target runtime/schema validation. Connect
actual ordered actions and observations to semantic evaluation; replace the
prototype keyword-derived fluency score and 30–50-example extraction prompt.
Only then perform semantic deduplication, provenance-aware train/eval grouping,
best/ordinary/worst selection, paired failure distillation, RL composition, and
separate activation-diversity selection for REAP/heal.
