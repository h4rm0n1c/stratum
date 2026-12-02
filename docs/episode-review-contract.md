# Source-backed decision review — 2026-10-19

This replaces the first unsafe part of the prototype semantic extraction path.
It is a preparation and review contract, not a completed semantic judge, RL
dataset, or REAP calibration policy.

## Implemented

Normalization v4 preserves source-native calls and observations together. A
candidate target call is stored separately in `translation_proposals`, with
unmet runtime-schema, environment, action-effect, and observation-equivalence
obligations. The legacy standalone Magpie renderer still has its old translation
behavior; use the versioned normalizer for this boundary.

An episode indexes captured events by source JSON pointer, exact payload,
storage position, content-dependent episode/event identity, and original call
identity. Calls and results link only when the source call ID is unambiguous and
the call precedes the result. Duplicate IDs/results and unsupported structures
require review. Changing captured content invalidates annotation identities.

Supported indexing: list-valued generic `messages`/`conversation`, Responses
items, decoded Codex response events, Claude message events, and OpenCode
message parts. Encoded message strings, OTEL spans, ShareGPT markup, and other
legacy projection formats do **not** yet have source-pointer episode indexing.
They remain preserved and explicitly require review. Claude parent chains are
flagged pending branch/context resolution. No adapter proves full context or
environment completeness.

Each captured tool decision has action references, linked observation
references, missing-result references, and half-open event ranges:

- For generic sources, `actor_context_event_range = [0, first_action_position]`
  excludes that action and later evidence. Calls in one assistant message share
  a boundary. For OpenCode this field is deliberately `null`.
- Use `iter_actor_context(episode, window)` to evaluate the compact
  `actor_context_selection`. OpenCode excludes every result from the current
  assistant message and admits earlier results only when valid timestamps show
  completion before the current decision boundary. Unknown timing excludes the
  observation. Missing or invalid timing is surfaced as an episode issue.
- `evaluator_evidence_event_range = [first_action_position, event_count]`
  exposes actions and later consequences to the evaluator.

OpenCode stores input and output together; its action event points specifically
to the input, avoiding embedding the future result in the action payload.
Storage order does not establish causal order or concurrency across separate
source entries. The whole event catalog is **evaluator material**; it must not
be fed wholesale as actor context. These ranges are not a training exporter.

Structural evidence measures recognized operations and records event references.
It recognizes a restricted set of file operations and simple shell reads/pytest
commands, otherwise returning `unknown`. Read-before-mutation evidence requires
an observed non-error read with the same explicit lexical path and working
directory. Only the most recent such read since a recognized mutation is kept.
A later check is a candidate, never proof of relevance or success. Unchanged
calls after explicit errors compare arguments as well as names and exclude
intervening user instructions. None of these measurements is a quality score;
unknown actions can change state and captured outputs can omit failure signals.

Compact selectors and one event catalog per episode avoid copying a complete
session for every decision. Structural evidence uses the same visibility check.
A complete session still has to fit in memory. Timestamp filtering is a
conservative restriction, not proof of full context or causal fidelity.

## Use

From the Stratum checkout:

```bash
python3 -m stratum.data.episode_review prepare normalized.jsonl review.jsonl --limit 3
python3 -m stratum.data.episode_review validate normalized.jsonl review.jsonl
```

Preparation streams normalized records and publishes atomically. There is no
default cap; `--limit` is an explicit bounded-prefix inspection option. Validation
accepts a nonempty bounded prefix and reports episode and annotation counts;
this does not establish corpus coverage. Source evidence and boundaries are
immutable. Validation rebuilds episode evidence from the retained source and
checks the normalization version/fingerprint and source hash.

Re-running preparation preserves validated annotations on an unchanged existing
prefix and can extend it. Changed/reordered sources or shortening an existing
output are refused without replacing that output; use a new path for a changed
source snapshot. Preparation must not erase completed semantic judgments.

One review row contains one episode and its decision windows. Initially each
window has `annotation: null`. A reviewer can replace only that field:

```json
{
  "quality": "uncertain",
  "rationale": "The source does not show the task or whether this command completed.",
  "evidence_event_ids": [],
  "reviewer": {"id": "reviewer-or-model", "method": "human-or-prompt-identity", "version": "rubric-version"},
  "correction": null
}
```

Quality choices are `excellent`, `ordinary`, `poor`, `uncertain`. Non-uncertain
judgments require captured event references; every judgment needs rationale and
reviewer identity. Judge task alignment, what information was available when
the action was chosen, use of observations, appropriateness of verification,
and avoidable waste. Abstain when missing context changes the conclusion. A
short action can be excellent; long reasoning or an error response does not
establish good or bad behavior. `ordinary` is a reviewer judgment here, **not**
an estimated population average or percentile.

A correction may contain only `status: "proposed"` and nonempty `text`.
Verified corrections require execution evidence and a contract that is not
implemented. Structural validation checks annotation form and references; it
cannot establish that rationale is true, references are relevant, or a quality
label is calibrated. `training_ready` remains false and the pack remains pending
approval regardless of how many annotations it contains.

In the sibling Magpie project, `run_pipeline.py prepare` uses current source
manifests to build `work/review/*.jsonl`; `validate` checks those review contracts.
`extract` now fails explicitly instead of launching the quota-based old agent.
`all` means normalize → prepare → validate, without inference or training export.
Legacy `work/agent_output` and `work/final/scored.jsonl` artifacts are untouched
research artifacts; the new path neither validates nor consumes them. Legacy
fluency MCP/library functions still exist; they are not used by the new runner.

## Evidence and remaining implementation

The bounded live smoke run under the sibling project's
`work/normalization-v3-smoke/` contains six sessions: three OpenCode, one Claude,
one Codex with tools, and one text-only Codex. It indexes 188 tool decisions,
retains 175 unvalidated translation proposals, and flags five Claude parent-chain
positions. Review packs pass source/annotation-contract checks with **zero
semantic annotations**. This sample does not estimate corpus quality or coverage.

Verification: 201 focused tests pass, including 30 new episode/review cases.
The full `tests/` run reports 495 passed, 23 skipped, and the previously observed
`test_qwen_style_tuple_gate_output_uses_logits_tensor` failure in `test_moe.py`.
Runner preparation/validation also passes against the bounded live artifacts
with current source manifests, without inference or scored exports. Compilation
and `git diff --check` pass. Both knowledge graphs were refreshed by local AST
extraction, with no API cost. Full results: `/tmp/stratum-episode-full-tests-final.txt`.

Next required work: inventory the current corpus and source-indexing gaps;
resolve branches/concurrency/context; establish independently reviewed semantic
examples and judge agreement/abstention evaluations; implement a judge worker
using this evidence; select comparable task/difficulty cohorts including ordinary
behavior; validate target interactions and corrections; enforce paired exports,
lineage-aware splits and semantic overlap checks. RL environments/rewards and
REAP activation-diversity selection remain separate unfinished work.
