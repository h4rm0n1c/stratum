# Data-path progress — 2026-11-04

The source-backed data boundary now has a tested, resumable tokenizer path and
several concrete fidelity fixes. Semantic selection and learning export are
still absent. No model was trained during this milestone.

**Scale follow-up:** an [indexed source snapshot store](source-store.md) now
captures large Codex/Claude logs with bounded working memory and retrieves
source-anchored evidence without loading the session. Tested on a 2.93 GB Codex
log and a 238 MB Claude log, plus 200 distributed call lookups. This removes the
whole-session requirement for evidence access, while whole-session normalization
and training export remain subject to their existing limits. Full unit suite
after this follow-up: 548 passed, 25 skipped.

## Implemented

- Normalization v4 canonicalizes JSON objects before projection. Previously,
  saving an envelope with sorted keys could change serialized tool arguments
  and mixed result blocks when reconstructed. A real pilot exposed the defect;
  the fix preserves strings exactly and makes projection round trips stable.
- Episode v2 groups OpenCode tools by assistant message and uses compact,
  timestamp-constrained context selectors. Concurrent or unknown-timing results
  cannot enter actor context just because storage places them earlier.
  `iter_actor_context` is the consumer interface. Selector storage grows linearly
  with decision count; it does not copy all preceding event IDs per decision.
- Review preparation preserves existing validated annotations, extends an
  unchanged prefix, and refuses changed/reordered or shortened inputs atomically.
- A local inventory and deterministic source/size-stratified pilot selector
  feed explicit identity lists to the normalizer. Selection happens before
  materializing unselected logs. Missing identities and unsafe output paths fail.
- `stratum.data.tokenization` validates current normalization fingerprints,
  reconstructs source projections, renders with the actual HF chat template,
  and optionally uses Gigatoken to encode. Native tool names remain intact;
  target translation proposals are not substituted for source interactions.
  Full token-ID parity is the default. SQLite caching includes tokenizer,
  template, code and library identities; cached IDs have checksums.
- Overlength and unsupported projections are quarantined without truncation.
  Token outputs retain provenance, explicit inspection/calibration purpose and
  `training_ready: false`; labels are all `-100`. The supervised loader refuses
  these artifacts and rows without effective prediction targets.
- REAP calibration selection now balances declared source/bucket strata with
  seeded content-hash ranking, instead of taking the first length-eligible rows.
  Its manifest records quotas, exclusions, selected IDs and input checksum.
  A tuple-router bug that could select integer expert indices as logits was
  fixed and regression tested.

## Local evidence

Artifacts are under ignored `out/data-path-2026-11-04/`. They contain private
source evidence and are not committed. Inventory reads sources without changing
them; counts describe that snapshot, not every corpus on this machine.

| Source | Files or sessions | Captured source bytes | Pilot episodes |
| --- | ---: | ---: | ---: |
| Codex | 326 files | 7,878,629,941 | 4 |
| Claude | 14 files | 1,056,629,593 | 2 |
| OpenCode | 1,741 sessions | 1,768,353,995 | 4 |

The pilot samples by source and byte-size band using stable hashes. It is a
format stress sample, not semantic quality selection. The 8 MiB source limit
excluded 31 Codex files, 6 Claude files and 10 OpenCode sessions from selection;
these remain in the inventory. The largest Codex file was approximately 2.9 GB.
Whole episodes still need to fit in memory, so normalizing the entire corpus
would be premature. No source was truncated to fit the pilot.

The combined ten-episode normalized pilot occupies 58,933,235 bytes. Against
the pinned official Qwen3.5-0.8B tokenizer:

- 3 episodes passed source checks and exact HF/Gigatoken/chat-token parity:
  **226,593 tokens**.
- 4 were rejected for unresolved source projection issues.
- 2 were rejected because template rendering omitted source content.
- 1 was rejected by the template itself.

An unchanged second run reused all three accepted rows from the checked cache
and produced a byte-identical token JSONL. Rejection diagnostics remained the
same; cached tokens do not bypass source validation.

Qwen3.5's template rejects developer roles and strips outer whitespace from
tool results. Neither is silently repaired. Native XML tool-call syntax is
recognized for argument-preservation checks. These checks remain conservative
omission checks, not proof of complete replay or runtime equivalence.

A separate six-episode smoke sample yielded 3 accepted episodes / 55,689 tokens.
Seven warmed encoding trials measured median HF 0.08661 s versus Gigatoken
0.002467 s: **35.10× encoding speedup**, with exact IDs. Rendering, validation,
initialization, cache and output I/O are excluded. This is a small local
measurement, not an end-to-end throughput estimate or long-context benchmark.
The implementation follows [Gigatoken's HF BPE integration](https://github.com/marcelroed/gigatoken).

Validation: `python3 -m pytest tests -q` → **533 passed, 25 skipped**.
Two opt-in offline tests using real Qwen and Gigatoken also passed, including
Unicode/special tokens/native tool arguments and whitespace-loss rejection.
The repository-root pytest invocation also collects manual scripts requiring
optional training packages; it is not the dependency-light unit suite.
No GPU observation, pruning, healing or training run was performed.

## Reproduce

Optional dependencies were installed into an isolated Python 3.13 environment
at `/tmp/stratum-data-2026-11-04-py313` using system PyTorch. Versions tested:
Gigatoken 0.11.0, Transformers 5.22.1, Tokenizers 0.23.3. The repository provides
a `tokenization` optional dependency extra; model/tokenizer loading also needs
the existing Transformers dependency. No global packages were changed.

Tokenizer: `Qwen/Qwen3.5-0.8B`, revision
`2fc06364715b967f1860aea9cf38778875588b17`. Only tokenizer/config files were
downloaded. The local snapshot is beneath
`~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/`.

```bash
python3 -m stratum.data.local_inventory /tmp/new-inventory
python3 -m stratum.data.normalization_sources codex \
  "$HOME/.codex/sessions" /tmp/codex.normalized.jsonl \
  --source-ids /tmp/new-inventory/codex.ids.json

# Use a Python environment with the optional tokenizer dependencies installed.
python -m stratum.data.tokenization /tmp/codex.normalized.jsonl \
  /tmp/codex.tokens.jsonl --tokenizer /path/to/pinned/tokenizer/snapshot \
  --local-files-only --backend gigatoken --cache /tmp/token-cache.sqlite \
  --max-length 262144 --batch-size 2

python -m stratum.data.tokenization_benchmark /tmp/codex.normalized.jsonl \
  /tmp/benchmark.json --tokenizer /path/to/pinned/tokenizer/snapshot \
  --local-files-only --rows 6 --trials 7

STRATUM_TOKENIZER_TEST_PATH=/path/to/pinned/tokenizer/snapshot \
  python -m pytest tests/test_tokenization_integration.py -q
```

The pilot's 262,144-token limit is an inspection setting, not a recommendation
for training or REAP memory use. Output manifests and rejection files accompany
each token JSONL. Consumers must check manifest hashes; publication is atomic
per file, not a transaction across all sidecars. A run producing zero accepted
rows publishes diagnostics and exits with status 2.

## Remaining course correction

1. Extend the new indexed source store into semantically sufficient decision
   materialization. Raw capture and bounded lookup are implemented; exhaustive
   indexing of oversized records, branch resolution and reconstructed actor
   context remain open. Do not truncate sessions or repeatedly copy multi-GB
   JSON objects.
2. Resolve important projection gaps and define explicit target-template policy
   for developer instructions, visible reasoning, whitespace and multimodal
   content. Legacy builders still bypass this new boundary; these guarantees
   do not automatically apply to every old Magpie export.
3. Implement and calibrate evidence-grounded semantic evaluation. Judge outcome,
   efficiency, avoidable errors and uncertainty separately; sample comparable
   tasks/difficulty before selecting best/ordinary/worst. Metadata balancing
   alone is insufficient. No real judge annotations were generated here.
   [Local typed decision models](local-decision-evaluator-2026-11-04.md) are now
   shortlisted for the high-volume pass, with separate tests for numerical
   replay, evidence coverage and semantic accuracy; no backend is integrated yet.
4. Compose leakage-controlled training/calibration splits and capability coverage,
   with exact/semantic deduplication. Resolve branches and context uncertainty;
   establish correction-pair and runtime-equivalence requirements.
5. Add an explicit supervised/preference/RL export contract. SFT needs valid
   target masks; RL needs executable tasks, observations and verifiable rewards.
   Inspection tokens are not either dataset. Then run a small model baseline,
   REAP activation observation/pruning, healing and held-out behavioral checks.

The immediate gain is a measurable data path that exposes failures instead of
quietly training on them. It does not complete the intended semantic learning
loop.
