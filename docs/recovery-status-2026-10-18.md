# Project recovery snapshot — 2026-10-18

Implementation has since resumed in this session: a first normalization pass
is implemented, with fidelity gaps still open. See [normalization-contract.md](normalization-contract.md)
for the current code, verification, and remaining work. The snapshot below is
the investigation baseline before those changes.

This is a read-only investigation summary, apart from this note. No training,
dataset rebuild, code repair, commit, or remote write was performed. Historical
runtime results below are artifact evidence, not a fresh GPU validation.

## Where work stopped

There are two timelines. Stratum's main runtime work reached a substantial
validated baseline in late June / early July. Work then moved into Magpie data
normalization and semantic extraction, with the latest handoff and implementation
audit dated July 10 in `/home/harri/magpie-failure-triples/`.

The most useful restart document is
`/home/harri/magpie-failure-triples/IMPLEMENTATION_GAP.md`. It explicitly
supersedes optimistic status claims in the older handoff. `PLAN.md` captures the
concept; `HANDOFF.md` explains the project layout. Read these together: older
parts of the plan and `dataset_agent.md` still contradict the latest audit,
including fixed fluency weights and tool-translation instructions.

`stratum/CLAUDE.md` is an older runtime handover. Its next-step advice and test
counts have been overtaken by `STRATUM-PORT-TODO.md` and later data work.

## GitHub and local work

Verified using `git ls-remote` and `gh`:

- Remote: https://github.com/h4rm0n1c/stratum
- Local `master`, cached `origin/master`, and live remote `master` all point to
  `f0ad0542a6b8c59ed51e981d5f95cf45b2b64cd0` (July 5).
- No PRs or issues were returned by `gh`.
- A surviving Claude worktree branch ends at an older June 24 commit; it has
  no commits ahead of current master.
- Later local changes include 861 added / 39 removed lines in
  `stratum/data/magpie.py`, 728 added / 10 removed test lines, and anonymization
  flags in `scripts/magpie_dataset.py`.
- Untracked code includes `anonymize.py`, `failure_mcp_server.py`,
  `failure_triple_tools.py`, `export_todoreasoning.py`, and
  `verify_source_shapes.py`. The separate Magpie folder has no top-level `.git`
  directory. Do not assume GitHub preserves this later work.

## Distinct projects and artifacts

| Part | Purpose | Evidence / status |
|---|---|---|
| Stratum | Train one model across heterogeneous GPUs with NF4 streaming, LoRA, host-staged transfers, offload and recompute | Numerous runtime smokes, adapter checkpoints, and one 518-step LFM run |
| Original Fable labels | Earlier distillation / healing training material | `data` points to `/home/harri/qz-roundpipe/data`; merged 48K train and validation labels remain present, approximately 762 MiB and 40 MiB |
| Magpie REAP calibration | Expose behaviors whose MoE experts should be preserved | Builder, registries, manifests, local and mixed-source builds; not the semantic-extraction training set |
| REAP probe / observe / plan | Measure expert importance and produce a pruning proposal | Ornith smoke completed on one sequence / 354 tokens; no finished checkpoint surgery established |
| Imatrix text | Quantization activation calibration | `out/imatrix-calib-v1/` contains a 490,494-byte text corpus and provenance manifest |
| TodoReasoning | Export planning-oriented sessions | `out/todoreasoning-v1/`: 19 train and 2 validation records, each condensed to a four-message shape |
| Magpie semantic extraction | Distill useful task behavior from successful and failed agent trajectories | 21,662 normalized rows; 117 exploratory extracted records; production pipeline incomplete |

Magpie calibration manifests report 22,058 rows for
`out/magpie-frontier-calib-v1-obs8192/`, but its labels file is absent at the
recorded location. `out/magpie-preflight-256/` retains an approximately 1.55 GB
labels file and reports 15,814 rows. Do not infer artifact completeness from a
directory name or manifest alone.

## What the semantic extraction work established

The intended learning unit is a context-grounded decision and its consequences:
what the agent knew, what it did, what the observation showed, and how it verified
or corrected the result. Source formats should converge through one Magpie
normalization boundary.

The latest audit calls for:

1. Deterministic translation only for unambiguous tool shapes; contextual agent
   translation for ambiguous actions, including actions best expressed as dialogue.
2. Raw sequence-sensitive evidence: read-before-write, verification after a
   change, retries with changed arguments, and actual observations. Python supplies
   evidence; semantic judgment remains with the extraction agent.
3. Two linked outputs for every selected failure: a critique with correction,
   and a direct correct response to the task. The latter is intended to avoid
   teaching habitual critique preambles.
4. A compositor that validates, deduplicates, balances, groups related records
   into the same split, and constructs behavioral evaluation probes.

The discovery reports are useful qualitative research, but their source-quality
estimates and correlations have not been established as a calibrated evaluation.
The July 10 audit specifically rejects projecting production yield from the
partial source pass.

## What the prototype actually does

Source inspection confirms the audit's major findings:

- Cached rows with `messages` bypass the intended normalization boundary.
- The extraction orchestration asks one agent for 30–50 examples and does not
  load the full `dataset_agent.md` contract.
- HF ingestion is capped and accepts a revision argument without passing it
  into the inspected listing/download calls.
- `step_validate()` creates a proxy tool sequence from keywords in the output
  text, then thresholds a fixed composite score at 0.5.
- `fluency_profile()` uses fixed weights, aggregate tool-name counts and
  reasoning length. It cannot establish actual read-before-write behavior or
  distinguish identical retries from different commands using the same tool.
- `compositor_merge()` deduplicates by row ID and randomly splits; the pipeline
  does not invoke it as a production stage.

Independently counted `work/agent_output/extracted.jsonl`: 117 records,
83 `sft_good` and 34 `critique_fix`. None has `action_category` or
`fluency_hints`. The July audit found incomplete failure pairing.

One directly inspected record, `DS-0003`, is labeled `critique_fix` but its
assistant response is the undesirable action described by its provenance, not a
critique and correction. This is an actual training-target problem, beyond
missing metadata. Three extracted records also claim source `claude_stratum`,
whose current normalized file is empty; provenance needs reconciliation.

## Runtime evidence and fresh checks

`out/lfm25-fable-muonclip-stage-2048/training.jsonl` contains 518 step records.
The first logged loss is 11.6406; the last is 8.1406. Checkpoint adapters exist
at steps 200 and 400. There is no final-completion evidence in that log.
These training losses span different batches and are not a held-out quality
evaluation. Late QK-Clip telemetry shows strong clipping and deserves inspection
before selecting that run as a stable starting checkpoint.

Short runtime logs demonstrate execution at contexts up to 49,152 tokens.
This establishes earlier execution capability, not current container health or
long-context task quality.

Fresh host verification:

```text
python3 -m pytest -q tests
351 passed, 23 skipped, 1 failed
```

The failure reproduces in isolation:
`tests/test_moe.py::MoePatchTests::test_qwen_style_tuple_gate_output_uses_logits_tensor`.
`_call_router()` falls back to the last tuple element when it cannot infer the
expert dimension; this fixture returns indices last. This warrants a focused
router compatibility fix. GPU-dependent skips mean the host suite does not
recertify the heterogeneous CUDA runtime.

## Assessment and suggested restart

The training infrastructure is substantial, and the extraction design contains
valuable distinctions. The immediate bottleneck is reliable, inspectable data
production and behavioral evaluation.

Preserve the local work first. Then implement the July 10 audit in dependency
order, beginning with canonical normalization and faithful trajectory capture.
Build a small reviewed set before a full rerun: each example should carry its
source span, evidence, intended behavior and linked correction where applicable.
Split by source session / task family to prevent paired or overlapping records
from leaking into evaluation.

Two design issues need particular care: normalization maps reads, searches and
tests into the same execution tool, so tool-name diversity is not action
diversity; and the documents alternate between concrete executable Codex calls
and abstract action descriptions. Define the output modes explicitly so neither
format accidentally becomes a substitute for faithful behavioral extraction.

After the data contract and behavioral probes work on reviewed examples, scale
extraction and run a bounded training comparison. Keep REAP preservation,
semantic SFT and imatrix calibration as distinct experiments with shared
provenance rather than treating all Magpie-named outputs as one dataset.
