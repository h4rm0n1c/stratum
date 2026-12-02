# Intent versus implementation — 2026-10-24

Fresh source review, temporary-fixture reproductions, saved-artifact inspection,
live read-only OpenCode counts, live GitHub refs, and the full test suite.
No implementation edits, training, inference, source-log writes, or corpus rebuilds.

## Assessment

The evidence-preservation direction is sound. The implementation remains an
archival and review-preparation foundation alongside a substantial supervised
training engine. It does not yet implement the intended semantic selection and
learning loop. Recent work improved the boundary but contains two reproducible
defects of its own. Passing schema checks cannot establish causal fidelity or
semantic usefulness.

The source/document metadata scan of the selected project directories found no
files modified since October 20. Local master and the live GitHub master/HEAD
still resolve to `f0ad0542a6b8c59ed51e981d5f95cf45b2b64cd0` (July).
The resumed implementation remains modified/untracked local work; no PRs were
returned by `gh pr list --state all`. These checks do not imply that source log
databases or every file on the machine have remained unchanged.

## Findings, ordered by consequence

### 1. High: successful review preparation destroys existing annotations

`stratum/data/episode_review.py:101–125` builds fresh records with null
annotations, then replaces an existing output unconditionally. Sibling
`magpie-failure-triples/run_pipeline.py:121–128` invokes it on the same review
filenames; the default `all` includes preparation.

Reproduced in a temporary directory using one existing v3 OpenCode normalized
record. Prepared a review, added a valid `uncertain` annotation with reviewer
identity and rationale, and validated it. After running preparation again:

```text
before: episodes=1, annotations=1, errors=[]
after:  episodes=1, annotations=0, errors=[]
```

Atomic publication prevents partial files, not loss of completed semantic work.
Before annotation begins, preparation needs a deliberate existing-output policy
and explicit identity-aware reconciliation for changed sources. This is a flaw
in the recent review implementation, not merely inherited prototype behavior.

### 2. High: an actor-context range can contain a future parallel observation

`stratum/data/episodes.py:169–192` emits each OpenCode part's call and result
adjacently and makes each part a separate decision group. `decision_windows()`
at line 239 then defines actor context as the storage prefix. Tool start/end
timestamps are present in source but are not used to establish visibility.

Counterexample in one assistant message:

```text
A starts 10, ends 20; B starts 11, ends 21
indexed: A-call, A-result, B-call, B-result
B actor_context_event_range: [0, 2]
episode issues: []
```

B's prefix contains A's result even though it arrived after B started. Among
185 timestamped tool calls in the three saved OpenCode smoke sessions, one call
has an earlier-in-storage result ending 446 ms after its own start. This is a
bounded saved sample, not a prevalence estimate for the live corpus.

The explicit unknown-context and `training_ready=false` safeguards remain
valuable. They prevent an honest consumer from claiming validated actor inputs,
but the range itself cannot be treated as such. An exporter must reconstruct
visibility/concurrency or abstain; merely sorting whole completed parts is
insufficient. Generic assistant-message grouping does not fix this adapter.

### 3. High architectural gap: semantic selection and learning export are absent

The sibling runner's `step_extract()` at line 131 explicitly stops with
"A semantic judge worker and training export remain unimplemented."
Current review validation enforces evidence identity, annotation form and event
references. It does not assess whether the evidence supports a judgment.

Recounted saved v3 smoke packs: six episodes, 188 tool decisions, zero
annotations. Text-only decisions are explicitly outside this indexing contract.
Claude ancestry is flagged rather than resolved. Unknown outcomes, incomplete
context and uncertain quality must remain distinct from ordinary behavior.

There is no demonstrated calibrated best/ordinary/worst selection, comparable
task/difficulty sampling, verified correction pairing, leakage-controlled
training export, or held-out behavioral improvement through this path. The
inspected training path consumes supervised token labels; no implemented RL
environment/reward/online optimization loop was found. An RL dataset needs an
explicit task, state, action and verification contract, not just normalized chat.

### 4. High integration gap: the new normalization boundary is not universal

`scripts/magpie_dataset.py:101` invokes `build_local_source_rows()`; legacy local
and HF builders in `stratum/data/magpie.py` extract and tokenize directly
(including lines 3080–3082 and 3183–3185). They do not pass through the v3
source-native review boundary.

Reproduced with a complete `Read(file_path="a.py")` call and a line-numbered
source observation. Legacy `extract_magpie_example()` changes the call to
`exec_command(cmd="cat -- a.py")` while retaining that observation unchanged.
V3 `normalize_record()` correctly restores `Read` and keeps the target proposal
separate. The standalone renderer's behavior is already disclosed in the
contract, but the calibration path still consumes it. Syntactic tool/template
validation does not discharge runtime or observation-equivalence obligations.

The system needs explicit source-evidence, review and validated target-export
boundaries shared by consumers. Calling both paths "normalization" obscures
their different guarantees.

### 5. Medium: calibration diversity is not enforced at the observation boundary

`scripts/magpie_dataset.py:292–296` concatenates source shards in registry order.
`scripts/reap_observe.py:41–69` takes the first N length-eligible rows, with no
bucket quotas. The DataLoader is also unshuffled, but shuffling after selection
would not repair the selected mix.

Fresh recount of `out/magpie-preflight-256/`:

* First 4,096 stored rows: 3,723 agentic-software and 373 benchmark-agent rows.
* At a 4,096-token cap, scanning the whole file yields only 3,730 eligible rows:
  3,229 local-high-quality, 328 long-context, 150 structured-reasoning,
  14 tool/function, seven benchmark-agent and two agentic-software rows.

The second measurement corrects any assumption that the stored prefix is always
the observer's actual sample. The observer defaults to 8,192 tokens; these
measurements do not assert its default mix. The defect is configuration-dependent
prefix/length bias without an enforced capability sampling policy.

REAP observer, scoring, probe, remap and plan modules exist. There is no newly
demonstrated end-to-end checkpoint surgery and healing comparison. The planner
also scales expert count from a model-name total-size ratio, rather than exact
fixed/shared/routed parameter accounting (`stratum/reap/plan.py:49–72`). Novel
activation-provoking data alone cannot establish that a mask preserves useful
capabilities; compare representative and targeted sets, rank stability, and
base/pruned/pruned-healed behavior.

## What is worth keeping

* Complete source records, provenance hashes, current-cache checks and read-only
  source adapters; streaming between episodes rather than loading the corpus.
* Source-native calls separated from unvalidated translation proposals in v3.
* Source pointers, explicit ambiguity, conservative structural evidence and
  unknown states instead of invented quality scores.
* One event catalog per episode and review integrity checks. They are useful
  preparation mechanisms once resumability and actor visibility are repaired.
* Existing training and REAP instrumentation, subject to model-specific checks.

Incremental processing also needs a policy: changing any captured episode
content changes all episode/event/decision identities. That deliberately avoids
silently reusing stale judgments, but appending live logs currently requires
explicit snapshotting and annotation migration rather than blind regeneration.

Live OpenCode read-only transaction counts: 1,741 sessions, 67,806 messages,
284,241 parts. These are storage units, not independent training examples, and
do not measure all Claude/Codex/other log sources or substantiate a total of
millions of semantically usable decisions.

## Validation and next milestone

`python3 -m pytest tests -q`: **495 passed, 23 skipped, 1 failed**.
Failure: `tests/test_moe.py:93`,
`test_qwen_style_tuple_gate_output_uses_logits_tensor`. The tuple-router fallback
in `stratum/moe.py:104–121` can select the tuple's final indices tensor when it
cannot infer the expert dimension. The fixture exposes a real unsupported
router shape; it does not prove every deployed router is broken.
The annotation and concurrency counterexamples above pass existing contract
checks, illustrating the limits of the current test coverage.

Next milestone: preserve review work on reruns; establish source-specific actor
visibility and branch resolution; then annotate a small stratified reference
set and implement one measured review-to-learning export. Require source-to-target
lineage, honest correction status, loss masks, grouped train/eval separation and
actual tokenizer validation. Compare the resulting model against its base on
held-out behavior before scaling selection. Design RL task/verifier contracts
and REAP preservation experiments explicitly alongside that work.

Do not reactivate the old quota/keyword/verbosity scorer as a shortcut. The
remaining work is a missing semantic and experimental layer, not another round
of parser cleanup.
