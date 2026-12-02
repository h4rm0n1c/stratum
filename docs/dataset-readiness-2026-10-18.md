# Dataset preparation: evidence and next implementation boundary

Assessment date: 2026-10-18. Source stores were inspected read-only. No training,
extraction job, paid inference, or source-database mutation was performed.

## Assessment

The intended Magpie architecture is substantial and worth keeping. The production
pipeline is unfinished. Existing normalization/tokenization and SFT infrastructure
are useful foundations; semantic extraction, composition, and RL integration are
not complete. A completion percentage would obscure the missing dependencies.

The July design already rejects keyword-based quality classification, universal
fluency weights, tool renaming as a substitute for behavioral translation,
critique-only failure records, and random holdouts presented as behavioral traps.
These are settled requirements, not new proposals.

Read these first:

- `/home/harri/magpie-failure-triples/PLAN.md`
- `/home/harri/magpie-failure-triples/dataset_agent.md`
- `/home/harri/magpie-failure-triples/IMPLEMENTATION_GAP.md`
- `/home/harri/magpie-failure-triples/EXTRACTION_SUMMARY.md`
- `/home/harri/stratum/stratum/data/magpie.py`

## Live source inventory

Counts taken during this assessment; live files can change during counting.
Distinct JSONL files were counted by filesystem device/inode to avoid counting
the same file twice through a link. This is not content deduplication.

| Store | Observed extent | Meaning |
|---|---:|---|
| `~/.codex/sessions` | 322 JSONL files; 1,380,704 newline records; about 7.87 GB | Event records, not independent conversations or training examples |
| `~/.claude/projects` | 88 readable JSONL files; 438,080 newline records; about 1.53 GB | Includes trajectory/bookkeeping records; one broken file link was skipped |
| `~/.local/share/opencode/opencode.db` | about 16.4 GB main database file | Includes more than conversation text; size is not usable text yield |
| OpenCode `session` | 1,741 rows | Includes session hierarchy and metadata |
| OpenCode `message` | 67,806 rows | Messages, not necessarily independent examples |
| OpenCode `part` | 284,241 rows | Message parts; do not add to message count as distinct samples |
| OpenCode `event` | 309,234 rows | Event log; may duplicate conversation state |
| OpenCode `session_message` | 57 rows | Additional schema to inspect for coverage; do not assume all live data migrated here |

OpenCode also has `session_input` (zero rows at inspection). Its legacy message
and part tables remain populated. The current extractor reads those legacy
tables. Schema coverage needs fixtures and explicit version handling.

For OpenCode, 45 sessions, 6,439 messages and 26,515 parts have `time_created`
on/after 2026-07-18 UTC. JSONL file modification time is not an event timestamp:
the number of lines inside recently modified files must not be reported as
the number of newly created events. A true all-source quarterly inventory still
needs event timestamps and duplicate handling.

This establishes million-record raw scale. It does not establish a million
unique tasks, preference pairs, or verified RL episodes.

## Implementation state

| Stage | Current evidence | Readiness |
|---|---|---|
| Core normalization | `stratum/data/magpie.py` handles multiple source and tool-event shapes, with substantial local regression coverage | Useful implementation; preserve local changes |
| Unified source ingestion | Wrapper constructs source-specific messages, can bypass the normalizer, enumerates four Claude project directories, and caps Codex/OpenCode at 100 sessions | Partial |
| Incremental processing | Existing normalized files over 100 bytes are accepted as cached without checking changed source content | Missing dependable freshness/invalidation |
| Scale | Wrapper accumulates rows in memory; HF path reads full parquet files into pandas before selecting 200 rows per file, at most three files | Prototype |
| Reproducible external sources | HF revision argument exists but is not passed into listing/download calls | Incomplete |
| Safe tool translation | Deterministic mapping exists; July audit identifies missing mappings | Partial |
| Context-dependent translation | Unknown tools pass through; no implemented contextual translation phase matching the design | Missing |
| Semantic quality extraction | Small agent-driven demonstration; detailed extraction contract is not loaded into runtime prompt | Prototype |
| Structural evidence | Validator infers tool activity from text keywords and applies fixed weights/thresholds | Contradicts intended design |
| Failure-to-good pairing | 117 extracted records: 83 `sft_good`, 34 `critique_fix`; July provenance audit found only 16 of 21 failure groups had both modes | Incomplete; not training-certified |
| Composition and evaluation | Row-ID deduplication/random split stub, not called by production pipeline | Missing intended semantic deduplication, grouped splits, balancing, deliberate traps |
| Stratum supervised training | Pre-tokenized `input_ids`, `attention_mask`, `labels`; supervised loss path | Implemented foundation |
| Preference / RL training | No DPO/PPO/GRPO objective, reward-model trainer, or policy rollout path found in current scripts/package/tests | Not implemented |

The normalized cache currently has 21,662 records. Of these, 19,647 are the Fable
pool, 100 Codex, 100 OpenCode, 15 Claude segments, and 1,800 other-source records.
It is not a representation of the current live corpus.

The July gap audit's missing-tests statement concerns pipeline integration and
the intended translation/extraction/compositor behavior. It should not be read as
claiming that the separate Magpie normalization module has no tests.

## Recommended canonical object

Keep a provenance-preserving episode/event representation as the durable source
of truth. Derive training views from it rather than flattening everything into
one final assistant answer.

An episode needs source identity and content hash, session/task/branch lineage,
event times and ordering, original tool schemas/calls/results, normalized actions,
user corrections, observable outcome evidence, and available repository/environment
identity. Preserve original events alongside translated behavior.

A selected decision window needs:

1. The task and exact context available before the action.
2. The observed action and its result, including failed calls.
3. Semantic annotations with evidence locations, task difficulty, uncertainty,
   judge/model/prompt versions, and any reconstructed or synthesized content marked.
4. A corrected continuation where justified, linked to the failure window.
5. A verifier specification and environment snapshot when execution is possible.

The judge may use later evidence to evaluate an earlier choice. The actor's
training context must not accidentally receive that future evidence.

Tool translation must preserve behavior and preconditions. A different name alone
does not make tools equivalent. Do not fabricate successful tool results, missing
reasoning, or verified fixes. Distilled good examples require their own fidelity
checks: fluent prose claiming work was done is insufficient evidence of completion.

## Selecting excellent, ordinary and poor behavior

Select within comparable task/action/difficulty groups. Keep multiple semantic
dimensions and evidence confidence rather than inventing one universal score.
Useful dimensions include correctness, grounding, instruction fidelity, tool
appropriateness, verification, recovery, and unnecessary work.

- Excellent: supported success and behavior worth imitating.
- Ordinary: representative, reasonably understood baseline behavior. Uncertain
  outcomes are not automatically average quality.
- Poor: evidenced mistakes, blind retries, unsupported completion, missed
  corrections, or other meaningful failures. Preserve the relevant context.
- Uncertain: separate review/abstention category rather than forced ranking.

Maintain coverage for rare tasks and recoveries. Easy-task success must not
automatically outrank informative partial progress on a difficult task. Treat
style and verbosity separately from correctness.

Derive distinct training views:

| View | Construction |
|---|---|
| SFT | Faithful good trajectories and validated direct corrections; mask context/tool outputs appropriately |
| Critique-and-fix | Evidence-backed analysis plus corrected behavior, linked to direct good counterpart |
| Preference | Better/worse alternatives for the same decision context; unrelated good/bad tasks are not a valid pair |
| Verifier | Task, trajectory, evidence and outcome labels, including difficult negatives |
| RL task | Resettable starting state, task, tool/environment contract, verifier/reward and execution limits |

Logs can supply demonstrations, candidate task seeds, negatives and verifier
training material. They do not automatically supply a runnable environment or
reliable reward. Any offline RL route needs an explicitly selected algorithm and
its required data; ordinary preference optimization does not require recreating
the environment, but still requires comparable alternatives.

## Next implementation sequence

1. Create versioned source manifests and streaming readers with stable identities,
   event timestamps and checkpointed progress. Cover every current source directory
   and supported database schema. Preserve source stores read-only.
2. Make all readers use the canonical Magpie boundary; add shape fixtures and
   explicit quarantine for malformed/unsupported events. Version caches by source
   content and transformation versions. Do not merely remove prototype limits.
3. Complete safe translation, explicit unresolved behavioral actions, contextual
   translation and raw sequence-sensitive evidence. Judge behavior semantically.
4. Build a small, manually reviewed calibration corpus across sources, difficulty,
   successful/ordinary/poor behavior, and recovery. Measure annotation agreement,
   evidence fidelity, abstention and actual downstream utility.
5. Enforce linked failure/correction output, provenance and schema invariants.
   Group task/session/repository lineage before assigning splits; detect semantic
   duplicates across groups. Hold out later time periods and construct behavioral
   traps. Freeze the evaluation suite before optimizing selection against it.
6. Complete one end-to-end slice: source events -> reviewed examples -> SFT through
   Stratum -> held-out behavior evaluation. Compare base and trained model under
   the same harness. Then increase extraction scale.
7. Build replayable tasks and executable verifiers where possible, then implement
   the selected preference/RL training path. Keep verifiable task outcomes as the
   anchor; a semantic judge alone is vulnerable to persuasive false completion.

Millions of source events justify strong selection. They do not justify running
millions through an uncalibrated judge before the extraction contract works.

## Relevant external work checked

PewDiePie's first-party Odysseus training discussion describes a Qwen 3.5 9B
specialist, SFT first, successful native tool traces, synthetic expansion, and
strong filtering. June updates mention roughly 300 useful personal samples,
64k prompt seeds, 1.8k heavily filtered examples and a first training run. These
are diary snapshots, not the final Ajax dataset or a reproducible training recipe.

Source: https://github.com/odysseus-dev/odysseus/discussions/2724

His current Ajax page calls it an Odysseus-oriented Qwen 3.5 9B fine-tune and says
it will release when ready. No public weights or full recipe were established
from that page during this assessment.

Source: https://data.pewdiepie.com/

There is also an earlier coding-model video, distinct from Ajax:
https://www.youtube.com/watch?v=aV4j5pXLP-I . Its description references
Qwen2.5-Coder-32B, Axolotl, vLLM, The Stack v2, OSS-Instruct, TACO and APPS.
The description alone does not establish the exact recipe or validate its
headline comparison against ChatGPT.

SWE-Gym provides a useful concrete example of the missing RL task substrate:
real task instances with repository state, runnable environments and unit tests,
alongside agent trajectories and trained verifiers. The lesson here is the
task/environment/verifier structure, not a promise to reproduce its scores.

Sources: https://arxiv.org/abs/2412.21139 and https://github.com/SWE-Gym/SWE-Gym

## Follow-up: REAP preservation and healing

The semantic-extraction prototype above is distinct from the older, more
developed Magpie frontier calibration builder in `scripts/magpie_dataset.py`.
Its purpose is to expose desired behaviors during forward-only expert saliency
collection, before deciding which experts to remove. The preservation dataset
and the supervised healing dataset share possible sources but need different
selection and rendering rules.

The documented calibration mix covers software-agent trajectories, benchmark
agent traces, long-context workplace/calendar tasks, tool calls, broad
code/math/science reasoning, trusted raw local traces, and exceptional Fable/
Voxtalk/SCSI work. Builds contain remote trace sources and local material; no
completed bespoke synthetic novelty-generation stage was established.

Concrete surviving artifacts:

- `out/magpie-preflight-256/`: 15,814 tokenized windows, 1,547,486,297-byte
  labels file present. Remote scans were capped at 256 raw rows per source;
  windows are not independent task counts.
- `out/magpie-frontier-calib-v2-local/`: 5,097 rows, 848,500,115-byte labels
  file present.
- `out/magpie-frontier-calib-v1-obs8192/`: manifest reports 22,058 rows, but
  the labels file is absent from that directory.
- `out/ornith35b-reap-observe-smoke-512/`: saved observation of one sequence /
  354 tokens; mechanically generated keep-197-of-256 plan over 40 layers,
  retaining top-k 8. This establishes plumbing, not a defensible pruning map.

Probe, routed-expert activation observation, CPU accumulation, clipped-norm
diagnostics, router telemetry and inspectable planning exist. Checkpoint surgery,
candidate-plan behavioral/KL/loss evaluation, and a completed post-pruning
healing experiment were not established in this audit. The earlier LFM/Fable
supervised run demonstrates training machinery, not successful Ornith healing.

Newly verified sampling hazard: the builder appends shards in source-registry
order (`scripts/magpie_dataset.py`, merge loop), while the observer reads the
first N eligible rows (`scripts/reap_observe.py`, `PretokJsonlDataset`) and uses
`shuffle=False`. On the surviving preflight labels, the first 4,096 rows contain
3,723 agentic-software windows and 373 benchmark-agent windows, with zero rows
from the other five buckets. Shuffling the DataLoader after prefix selection
would not repair coverage. Construct a deterministic stratified/interleaved
observation subset before limiting, and report actual per-bucket token budgets.

Next preservation experiment: rebuild with current sources; retain complete
context/tool interactions; select semantic coverage and rare useful behaviors;
observe stratified buckets; compare activation coverage and expert-rank stability
across seeds/budgets; test candidate masks on held-out tasks before surgery.
Activation novelty/norm alone is not evidence of useful capability. Include
ordinary deployment behavior and broad anchors alongside exceptional traces.

For the proposed higher active-expert target, capture wider router ranks as
documented (16 rather than 8) and validate the changed routing policy itself.
Exact parameter accounting is still needed: the current approximate planner
scales expert count from the model-name parameter total rather than separately
accounting for fixed/shared and routed parameters.

Healing should be evaluated with base, pruned-unhealed and pruned-healed models
under the same held-out harness. That separates pruning damage, recovery and
new specialization. It cannot be assumed to restore capabilities removed by a
poorly chosen pruning map.
