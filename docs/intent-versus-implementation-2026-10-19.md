# Intent versus implementation — 2026-10-19

**Follow-up implementation:** the counterexamples below describe the audited
prototype. The resumed work now separates source interactions from translation
proposals, indexes source-backed episodes/decisions, and replaces the runner's
keyword validator with review-contract checks. See
[the current implementation contract](episode-review-contract.md). This closes
part of the evidence-boundary gap; it does not establish semantic judge quality,
training readiness, RL, or a pruning/healing loop.

This review compares the user's intended learning system with inspected code,
not with function names or passing parser tests. It supersedes earlier readiness
wording where it conflicts. No training, extraction inference, source mutation,
or production code change was performed during this review.

## Verdict

Stratum contains substantial training machinery. Magpie contains a useful design,
valuable source material, an improving archival/inspection boundary, and an old
extraction prototype. There is no demonstrated end-to-end system that turns this
corpus into trustworthy semantic selections and improves held-out behavior.

The recent normalization fixes were necessary fidelity repairs. They do not
validate the architecture downstream, and part of the new translation boundary
still confuses a plausible target action with a validated translated interaction.
Continuing to patch the old extractor/scorer/compositor would preserve mechanisms
that conflict with the intended system.

## Intent and actual state

| Intended capability | Inspected implementation | Decision |
|---|---|---|
| Preserve what the agent knew, did, observed and corrected | Complete decoded source records retained; useful message projection; hashes, manifests and count audits | Keep storage/audit work; add an explicit episode/event contract and projection lineage |
| Translate behavior faithfully across runtimes | Guarded argument mappings and explicit deferrals; no implemented contextual translation stage or executable target validation | Separate translation proposals from validated target interactions |
| Assess decisions from context and consequences | Single-agent prompt asks for 30–50 examples; no measured judge agreement, evidence-grounding accuracy or calibrated selection | Replace orchestration and establish reviewed examples before scaling |
| Use structure as evidence | Fixed weighted score from tool names and reasoning length; validator substitutes keywords in generated text for actual actions | Replace scorer; preserve ordered evidence with arguments, results, targets and uncertainty |
| Select excellent, ordinary and poor behavior | Good/failure branches only; no representative ordinary cohort or comparable difficulty/task strata | Add explicit sampling and semantic annotation policies; abstain when outcomes are unknown |
| Produce faithful good behavior and paired failure corrections | 117 exploratory records; modes exist, enforced pairing and correctness checks do not | Quarantine old outputs as research artifacts; require linked evidence and validated targets |
| Compose a trustworthy train/eval set | Row-ID deduplication and random splitting stub, not a production stage | Replace with lineage grouping, semantic overlap checks, mode balancing and constructed evaluations |
| Learn through RL | Inspected training path is supervised token loss; no rollout/environment/reward training path found in `stratum/` or `scripts/` | Define an RL task contract and algorithm separately from SFT/preference exports |
| Preserve useful experts and then heal | Calibration builder and REAP observe/plan front half exist; preserved smoke is tiny; no established completed pruning/healing comparison | Keep instrumentation; repair sampling and validate masks before surgery/healing |

Evidence locations: `stratum/data/normalization.py`, `tool_translation.py`,
`magpie.py`, `failure_triple_tools.py`; `scripts/train.py`,
`magpie_dataset.py`, `reap_observe.py`; sibling Magpie `run_pipeline.py`,
`failure_mcp_server.py`, `dataset_agent.md`, `PLAN.md`, and
`IMPLEMENTATION_GAP.md`. The July status matrix is historical: its ingestion and
normalization entries predate the resumed work. Its downstream objections remain
reproducible in current code.

## Reproduced counterexamples

### Translation is not yet an interaction-preserving transformation

A synthetic complete call/result pair passed to `normalize_record()`:

```text
source call: Read(file_path="a.py")
source result: "1\tprint(1)\n2\tprint(2)"
projected call: exec_command(cmd="cat -- a.py")
projected result: unchanged source result
status: normalized
issues: []
```

The translation audit says observation formatting must be reconciled downstream,
but that prerequisite is prose, not an enforced unresolved state. A normal `cat`
invocation does not add those line numbers. The Python-code mapping likewise
acknowledges sandbox equivalence as unvalidated while returning `translated`.
All envelopes remain `training_ready: false`; this prevents claiming readiness
but does not establish a sound translation contract. Call/result count equality
cannot detect either semantic mismatch.

Keep source actions/results as the canonical interaction. Store target proposals
separately, with machine-readable unmet obligations: runtime/tool schema,
environment, action effects, observation transformation and downstream context.
Only validated proposals become executable training views. If fidelity cannot
be established, retain source-native behavior or a clearly labeled abstract
view; do not invent a successful target execution.

### The current score measures representation and verbosity

Direct `fluency_profile()` probes, reasoning length fixed at 500 characters:

| Input | Score | Reported blind retry rate |
|---|---:|---:|
| `read, edit, test` | 0.547 | 0.333 |
| `edit, test, read` | 0.547 | 0.333 |
| `exec_command, exec_command, exec_command` | 0.093 | 1.000 |

The first two cannot establish the same read-before-write behavior. The third
can describe the same operations through shell commands, but the score cannot
inspect their arguments. Three different commands are treated as repeated-tool
activity. Increasing only the reasoning length from 500 to 3,000 raises the
first score from 0.547 to 0.713 without adding outcome evidence.

The runner goes further: `step_validate()` builds a sequence from the presence
of tool keywords in generated text, losing actual action order and repetitions.
It then thresholds this score at 0.5. This is unsuitable as semantic quality
evaluation. More elaborate weights would not repair its missing evidence.

### Existing output does not demonstrate the target contract

Recounted `work/agent_output/extracted.jsonl`: 117 rows, 83 `sft_good`,
34 `critique_fix`; zero top-level `fluency_hints`, `action_category`, `pair_id`,
or nonempty `tools`. Missing `pair_id` alone does not prove every pair absent;
the point is that the pipeline does not enforce a stable linked-pair contract.
The earlier provenance audit found incomplete pairing and an invalid correction
target. Syntactically readable JSON is insufficient evidence of usable learning
targets.

## Intent needs tightening too

The user's current objective is stronger than several historical documents.
The documents are not one consistent specification:

- `PLAN.md` alternates between executable Codex calls and abstract action prose.
  These must be separate exports with separate evaluation and masking rules.
- Later notes reject universal fluency weights; `dataset_agent.md` still states
  30/25/25/20 weights and promises annotations not supplied by the pipeline.
  Merely loading that prompt would propagate the contradiction.
- Structural fluency is a hypothesis about useful evidence, not demonstrated
  universal quality. Task difficulty, tool affordances and outcome matter.
  Short correct solutions need no visible reasoning or varied tools; repeated
  use of one tool can be appropriate. Long reasoning is not proof of correctness.
- The best/ordinary/worst objective requires comparable task/difficulty strata.
  Ordinary should mean representative behavior, not uncertain outcomes or the
  midpoint of an arbitrary score. Preserve uncertainty as its own category.
- A critique and direct correction are useful intended views, but changing an
  action invalidates assumptions about its original result and continuation.
  Unexecuted corrections must remain marked as synthesized/unverified. Do not
  fabricate the environment response needed to make the correction look real.
- Logs are evidence and task seeds. Online RL additionally needs resettable
  state, execution interfaces, observations, limits and a reward/verifier.
  Preference optimization is another possible route, with different data needs.
- Novel activation is not automatically useful expert preservation. REAP needs
  deployment coverage, rare useful skills, anchor tasks and held-out behavioral
  checks. Healing cannot be assumed to recover removed capabilities.

## Architectural boundary to implement

```text
immutable source evidence
  -> indexed source-native episodes/events with causal and branch lineage
  -> decision windows + ordered evidence + explicit unknowns
  -> evidence-linked semantic annotations and translation proposals
  -> validated, purpose-specific exports
       SFT / critique-fix / preference / runnable RL tasks / REAP calibration
  -> frozen held-out evaluation and measured training/pruning comparisons
```

An event needs its source location, order/time, role, parent/branch, original
schema/call/result and projection mapping. A decision window separates context
available to the actor from later evidence available only to the evaluator.
Unknown environment state remains unknown. Stable session grouping is useful,
but is not task/repository/branch-family leakage prevention by itself.

Current `source_record` and projection fields can support migration; no need to
discard their preservation work. The existing `MagpieExample` chat interface
remains a rendering view. It should not carry the whole semantic ontology or
become the only representation judged downstream.

## What to do next

1. Specify one versioned episode/decision/annotation/export contract and reconcile
   the contradictory prompts against it. Treat old scoring, selection and random
   trap splitting as deprecated prototype behavior.
2. Build a small reviewed set across sources, task types, difficulty, good/ordinary/
   poor behavior and recovery. Include adversarial counterexamples above. Review
   evidence locations, actor context, outcomes, uncertainty and correction claims.
3. Implement one complete slice through that contract. Require event-to-target
   lineage, honest translation status, appropriate loss masks, linked corrections
   where justified, grouped splits and actual target-tokenizer validation.
4. Compare extraction against reviewed examples. Measure unsupported labels,
   missed evidence, disagreement and abstention. Do not scale a judge merely
   because it emits valid JSON. Freeze held-out tasks before tuning selection.
5. Run a bounded SFT experiment through Stratum with base-model comparison on the
   same held-out behavior harness. Establish whether selection improves behavior;
   parser test counts and declining training loss cannot answer that question.
6. Then scale source processing and selection. Add explicit RL environments and
   verifiers when ready. For REAP, stratify before limiting observations, compare
   expert-rank stability and evaluate candidate masks; compare base, pruned and
   pruned-healed models separately.

The REAP builder currently concatenates source shards in registry order and the
observer accepts the first N eligible rows. Consequently a diverse manifest does
not imply diverse observed activations. The previously inspected first 4,096
preflight rows covered only two of seven buckets. Fix selection before using
those observations as a capability-preservation map.

The next milestone is a trustworthy, reviewed learning experiment through the
whole path. A larger normalized corpus alone would not satisfy the intent.
