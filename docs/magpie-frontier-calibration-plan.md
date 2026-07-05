# Magpie Frontier Calibration Dataset Plan

Magpie is the reproducible calibration dataset for Ornith REAP observe/plan
runs. It is not a healing or instruction-tuning dataset. Its job is to expose
the model to the behaviors whose experts we do not want to prune.

Magpie is also not the llama.cpp imatrix corpus. Imatrix should be exported as
plain deployment-shaped text with a broader language-model calibration mix; see
`docs/imatrix-calibration-corpus.md`.

The baseline is the Cerebras REAP calibration recipe:

```text
theblackcat102/evol-codealpaca-v1:4096
Salesforce/xlam-function-calling-60k:4096
open-r1/Mixture-of-Thoughts[code]:4096
open-r1/Mixture-of-Thoughts[math]:4096
open-r1/Mixture-of-Thoughts[science]:4096
SWE-bench/SWE-smith-trajectories(tool):4096
```

Magpie keeps that shape, but replaces the weak/static parts with newer,
trajectory-shaped and long-context data where practical. The first source
registry is intentionally conservative and reproducible; it is not a claim that
every default source is frontier. Anything old, weakly documented, gated, or
teacher-limited must stay marked as a baseline/fallback until sampled and
inspected.

## Design Goals

- One canonical calibration dataset, not several competing plans.
- Reproducible source list, revision pins, filters, sampling seeds, and output
  manifests.
- Better coverage than the Cerebras baseline for Ornith's agentic coding,
  tool-use, long-context, and reasoning behavior.
- A small curated Fable 5 slice that biases preservation without turning
  pruning calibration into Fable-only specialization.
- Source metadata retained per row so plan reports can still diagnose which
  parts of the mix drive expert preservation.

## Default V1 Observation Mix

Target size for the first real observe run: 24,576 examples, matching the
Cerebras recipe scale. Length filtering should prefer useful long examples, but
the final packed calibration stream must stay compatible with the selected
Stratum `--max-seq-len`.

```text
24% agentic software trajectories
17% benchmark agent/reasoning traces
11% long-context structured reasoning
11% tool/function calling
15% structured code/math/science reasoning anchor
15% local high-quality agent/tool/code traces
 8% curated Fable 5 / Voxtalk exceptional traces
```

Concrete V2 counts:

```text
5769 agentic software trajectories (SWE-Next + ThoughtWorks, reduced share)
4000 benchmark agent/reasoning traces
2500 long-context structured reasoning (penfever frontier agent traces)
2500 tool/function calling
3500 structured reasoning anchor (MoT)
3500 local high-quality fable5 traces
2000 curated Fable 5 / Voxtalk traces
```

The non-round counts sum to 23,769. V2 drops PotatoHD and conda-forge (weakest SWE sources), reduces the agentic SWE share from 37% to 24% for better balance, and distributes the freed budget across reasoning anchor, local fable5, curated Fable 5, long-context, and tool/FC buckets. MoT retained as the best available broad reasoning dataset; no 2026 frontier replacement with comparable adoption exists.

## Typical Observation Composition and Provenance

Observation datasets are not imatrix corpora. They should stay structured,
source-aware, and behavior-targeted because their purpose is to decide which
MoE experts Stratum should preserve during REAP planning.

A useful frontier-style observation dataset should include:

- agentic software trajectories: multi-turn repo work with file reads, edits,
  test runs, command output, failures, retries, and final patches;
- benchmark agent traces: AppWorld/SWE-bench/BrowseComp/tau-style traces that
  exercise planning, browsing, state tracking, and task completion;
- long-context workplace traces: calendar, email, document, repository, or
  workspace tasks where relevant evidence appears far from the final answer;
- tool/function-calling traces: tool schemas, assistant tool calls, tool
  outputs, recoverable errors, retries, and state transitions;
- structured reasoning anchors: code/math/science reasoning examples that keep
  router coverage from collapsing into only agent-tool behavior;
- local high-quality traces: successful Stratum/Fable/Claude/ChatGPT/opencode
  sessions with complete enough context and clear provenance;
- curated frontier slices: small, high-signal examples from the strongest local
  or public frontier-style traces, used to bias expert preservation without
  making the calibration set single-model or single-domain.

The provenance should be explicit per row. For remote data, record dataset id,
config, split, source revision, license metadata, original row id, and any
model/provider tags exposed by the source. For local traces, record stable path,
content hash, adapter, model evidence, trace/session id, and filtering reason.

The public observation sources seen so far fall into these rough families:

- real or donated coding-agent sessions, such as SWE-chat, Trace Commons,
  conda-forge maintenance traces, and local raw Fable/Claude traces;
- benchmark-generated SWE trajectories, such as Open-SWE, SWE-smith,
  SWE-Next, MEnvData, Nemotron OpenCode, and PotatoHD;
- OpenTelemetry or observability traces, such as Exgentic agent traces;
- harness-generated tool/reasoning traces, such as Hermes agent reasoning;
- long-context synthetic/agent workplace traces, such as the penfever
  Qwen3.5/MiniMax workplace and calendar datasets;
- broad reasoning anchors, especially Mixture-of-Thoughts code/math/science.

Frontier equivalence is strongest when rows preserve the interaction shape:
messages, tool calls, tool results, command output, file context, and failure
recovery. Static instruction/completion rows can still be useful as anchors,
but they should not dominate the observation mix because they do not stress the
same experts as real agent runs.

Do not flatten observation rows into plain text at this stage. Flattening is an
imatrix export concern. The observer build should preserve enough structure to
audit which source family caused expert preservation, identify bad rows, and
rerender the same examples later for imatrix or evaluation.

## Source Lineup

### Agentic Software Trajectories

Baseline components replaced or heavily reduced:

```text
theblackcat102/evol-codealpaca-v1
SWE-bench/SWE-smith-trajectories(tool)
```

Default V1 blend:

```text
nvidia/Open-SWE-Traces
SALT-NLP/SWE-chat
nvidia/Nemotron-SFT-OpenCode-v1
ernie-research/MEnvData-SWE-Trajectory
PotatoHD/agent-coding-traces-public
trace-commons/agent-traces
xhochy/conda-forge-agent-traces
```

Reason: static code-instruction rows are less representative of Ornith than
agent trajectories. This bucket is where we preserve coding-agent routing
behavior. SWE-chat, MEnvData, Trace Commons, and conda-forge are the higher
provenance sources; Open-SWE and Nemotron provide breadth and volume. PotatoHD
adds Claude Code/Codex SWE-bench-Pro and R2E-Gym coverage, but it is
mixed-license and must stay observation-only unless license review clears it.

Default split for the 7373-row bucket:

```text
1475 SALT-NLP/SWE-chat[conversations]
     real Claude Code / Codex / other Entire.io sessions; exclude Gemini rows when row metadata permits
1474 ernie-research/MEnvData-SWE-Trajectory
     Claude Sonnet 4.5 through OpenHands
1229 PotatoHD/agent-coding-traces-public
     public Claude Code and Codex traces on SWE-bench-Pro / R2E-Gym; mixed per-item license
 737 trace-commons/agent-traces
     donated real coding-agent sessions with prompts, responses, tool calls, and command output
 368 xhochy/conda-forge-agent-traces
     real conda-forge maintenance agent sessions, BSD-3-Clause
1045 nvidia/Nemotron-SFT-OpenCode-v1[agent_skills_question_tool]
     GPT-OSS-120B prompts/skills, Qwen3-Coder-480B-A35B-Instruct traces
 1045 nvidia/Open-SWE-Traces
      MiniMax-M2.5 and Qwen3.5-122B-A10B through SWE-agent/OpenHands
  737 TIGER-Lab/SWE-Next-SFT-Trajectories
      MIT-licensed 2026 SWE-Next real-world SE trajectories; higher provenance than PotatoHD
  737 thoughtworks/agentic-coding-trajectories
      2026 enterprise-style agentic coding traces with tool calls; mixed license, calibration-only
```

### Benchmark Agent/Reasoning Traces

Default V1 source:

```text
4915 Exgentic/agent-llm-traces-v2
```

Reason: this is a 2026 OpenTelemetry-shaped corpus of chat-only LLM calls from
10,057 agent runs across AppWorld, SWE-bench, BrowseCompPlus, and tau2
Airline/Retail/Telecom. It is a better default observation source than generic
clean web text because it directly exercises planning, tool-use, browsing,
software work, and enterprise-style stateful tasks while stripping away the
eval scaffolding.

### Structured Reasoning Anchor

Baseline component retained only as a reproducible code/math/science anchor:

```text
2458 open-r1/Mixture-of-Thoughts[code/math/science]
```

Reason: this remains a useful broad reasoning anchor and is already known to
work in the REAP calibration context, but it is not frontier. It is reduced from
the original REAP share because newer agent traces now carry more of the
frontier-observation load. `allenai/big-reasoning-traces` is broad and public,
but its current HF card exposes a DeepSeek-only config and no license, so it is
not a default source yet. Public Fable/Claude-labelled distill dumps are
quarantined unless sampled and proven to be high signal.

### Long-Context Structured Reasoning

Pi-squared was removed in V2. Its GPT-OSS-120B and Qwen3.5-35B-A3B teacher
provenance is too weak for frontier REAP calibration, and the data is served
via Google Drive with no pinned HF revision. The penfever agent traces carry
the long-context load with newer Qwen3.5-122B and MiniMax M27 traces.

Default V2 split:

```text
 461 penfever/nemotron-gym-agent-workplace-v2-qwen3.5-122b-131k-opencode-traces
 461 penfever/nemotron-gym-agent-workplace-v2-minimax-m27-131k-traces
 460 penfever/nemotron-gym-agent-calendar-qwen3.5-122b-32k-traces
 460 penfever/nemotron-gym-agent-calendar-minimax-m27-131k-traces
```

Reason: Ornith and Stratum care about long-context behavior. The penfever
sources add recent (2026 June-July) Qwen3.5-122B and MiniMax M27 long-context
agent traces that exercise workplace, calendar, and tool-reasoning patterns.
Cards are sparse; sample inspection is required before any large downstream
training use.

Future V3 candidates: verified long-context agent traces from local Fable 5
sessions, newer HuggingFace agent-trace dumps, or materialized versions of
other 2026 long-context datasets (ProxyCoT, SLIDERS, MARDoc, DocTrace) once
their source code and data availability is confirmed.

### Tool/Function Calling

Baseline component reduced to fallback:

```text
Salesforce/xlam-function-calling-60k
```

Default V1 split:

```text
lambda/hermes-agent-reasoning-traces[kimi]
lambda/hermes-agent-reasoning-traces[glm-5.1]
```

Plain function-call rows are useful syntax ballast, but tool traces with state,
errors, retries, and observations are more valuable for expert routing. Hermes
agent traces are recent, permissively licensed, generated by Kimi-K2.5 and
GLM-5.1-FP8, and closer to the behavior we want REAP to preserve. Keep xLAM
only as a fallback or a small syntax-control slice.

### Local High-Quality Traces

Use local traces only after filtering for:

- clear successful or useful work;
- complete enough context to represent the task;
- no obvious failed-agent loops;
- no low-quality DeepSeek/opencode junk unless deliberately included as a
  negative/stress case, which is not part of Magpie v1.

Candidate sources include local opencode, ChatGPT, and Claude traces from
coding, reverse-engineering documentation, repo navigation, and tool-heavy
workflows.

For REAP observation, source-level context wins over prepared training-window
shape. The old 48k Fable builds were made with label/training criteria:
explicit extracted thinking, dedupe by thinking hash, and fixed-size token
windows. That was appropriate for LFM healing tests, but it is the wrong
authority for deciding which Ornith experts to preserve. The clearest example
is `747_trace.jsonl`: the raw trace has 495 Fable 5 assistant turns, complete
context, and hundreds of tool calls/results, while the old extracted-thinking
pool retained only three `747` rows because most of the trace did not expose a
separate `thinking` field.

Default local high-quality source:

```text
2458 local_raw_fable5_pool
     upstream raw pool lineage: kelexine, glint_cot, glint_raw, raw_uuid, 747
```

### Curated Fable 5 Slice

Use only exceptional Fable 5 traces:

- long-context reasoning;
- strong tool-use or repo-understanding behavior;
- Voxtalk RE-to-documentation traces that are clearly Fable 5;
- high signal-to-noise and not dominated by content-filter churn.

This is intentionally small. Fable 5 should bias preservation; healing can use
much more Fable-heavy data later.

Default curated Fable 5 source:

```text
 984 local_voxtalk_fable5_segments
     verified Fable 5 Voxtalk segments exported through ClaudeTraceScanner
 984 local_scsi_fable5_segments
     verified Fable 5 SCSI Experimenter segments exported through ClaudeTraceScanner
```

Voxtalk and SCSI use the scanner-backed adapter, not the generic raw-session
reader. They require `claude-fable-5` model evidence, include surrounding
context rows, preserve tool calls/results and line-range metadata, and filter
rows where `message.model == "<synthetic>"`. The SCSI source adds dense
reverse-engineering/software traces with Bash, Read, Edit, and Write tool use.

Do not add arbitrary small local sessions just because they look clean. For the
Fable-derived slice, the old 48k work identifies the trusted feeder lineage:
the upstream raw pool sources that fed it, not the final tokenized labels. Raw
complete context is valuable when it recovers source shape around trusted
material or comes from the explicitly approved Voxtalk Fable trace set.

## Row Format

Magpie rows should be JSONL with explicit provenance:

```json
{
  "text": "...",
  "source": "open_swe_traces",
  "bucket": "agentic_software",
  "source_revision": "...",
  "license": "...",
  "sample_seed": 42,
  "quality": "high",
  "original_id": "...",
  "token_count_estimate": 0
}
```

For Stratum training/observe compatibility, the builder may also emit
`*.labels.jsonl`, but the provenance manifest must preserve this metadata.

## Reproducibility Manifest

Every Magpie build must write:

```text
magpie_manifest.json
magpie_sources.json
magpie_filter_report.json
magpie_counts.json
magpie_build_events.jsonl
```

Required manifest fields:

```json
{
  "name": "magpie-frontier-calib-v1",
  "created_at": "ISO-8601",
  "builder_git_commit": "...",
  "sample_seed": 42,
  "target_examples": 24576,
  "target_max_seq_len": 16384,
  "tokenizer": "deepreinforce-ai/Ornith-1.0-35B",
  "sources": [],
  "counts_by_bucket": {},
  "counts_by_source": {},
  "dedupe": {},
  "filters": {},
  "output_files": {}
}
```

Pin every remote source to a Hugging Face revision or git commit. Local traces
must be referenced by stable file path plus content hash, not just by directory.

Pinned default remote sources:

```text
nvidia/Open-SWE-Traces @ 474d016b4a35a0411a7f57183579eab8924e9ea5
SALT-NLP/SWE-chat[conversations] @ f66cca95b14caaa4177f7ed5eaa424608dadcffa
PotatoHD/agent-coding-traces-public @ 8e270e8ffc141625c050556e1642001c2974e68c
trace-commons/agent-traces @ 112ebd4d03ce852b00e935d523107c3d0c9a65bf
xhochy/conda-forge-agent-traces @ d9c640a4200966f98ef2596d9511ff54a83548dc
nvidia/Nemotron-SFT-OpenCode-v1[agent_skills_question_tool] @ 556d5237acff203f3e1a0be49428634c3606cda2
ernie-research/MEnvData-SWE-Trajectory @ 7da0792504710d476297936765e40de3fd387097
Exgentic/agent-llm-traces-v2 @ 4b8ad4ab198438e5a170f9171c19c6a2cf7c1814
open-r1/Mixture-of-Thoughts @ e55fa28006c0d0ec60fb3547520f775dd42d02cd
penfever/nemotron-gym-agent-workplace-v2-qwen3.5-122b-131k-opencode-traces @ a9c4e6f3b422c1e15b7b71c5b7c41f31a550c9c0
penfever/nemotron-gym-agent-workplace-v2-minimax-m27-131k-traces @ 455ca742ead2620429c4f23fefe4e19b4e5c9940
penfever/nemotron-gym-agent-calendar-qwen3.5-122b-32k-traces @ 480310386d8f22f6c22c18699a933e98d5645157
penfever/nemotron-gym-agent-calendar-minimax-m27-131k-traces @ f654032fc1026bfe602127f98c5cdbe78f2ec789
lambda/hermes-agent-reasoning-traces[kimi,glm-5.1] @ b92885e4f0161d4b2536512710e004d4892cac6e
```

`SALT-NLP/SWE-chat` is gated-auto on Hugging Face, so the builder may require
an authenticated HF token. That is acceptable as long as the manifest records
the exact revision. `Salesforce/xlam-function-calling-60k` remains a fallback,
not part of the preferred default registry.

## 2026 Source Audit Notes

The current high-value candidates from SearXNG/HF inspection are:

```text
SALT-NLP/SWE-chat
  sha f66cca95b14caaa4177f7ed5eaa424608dadcffa
  modified 2026-04-29, gated-auto, odc-by
  configs: conversations, sessions, session_logs, checkpoints, commits, repositories

Exgentic/agent-llm-traces-v2
  sha 4b8ad4ab198438e5a170f9171c19c6a2cf7c1814
  modified 2026-07-01, ungated
  10,057 chat-only LLM-call traces across AppWorld, SWE-bench, BrowseCompPlus, tau2

PotatoHD/agent-coding-traces-public
  sha 8e270e8ffc141625c050556e1642001c2974e68c
  modified 2026-06-22, ungated, license: other / mixed per-item
  Claude Code and Codex traces on SWE-bench-Pro / R2E-Gym

trace-commons/agent-traces
  sha 112ebd4d03ce852b00e935d523107c3d0c9a65bf
  modified 2026-06-18, ungated, cc-by-4.0
  donated real coding-agent sessions with tool calls and command output

xhochy/conda-forge-agent-traces
  sha d9c640a4200966f98ef2596d9511ff54a83548dc
  modified 2026-07-01, ungated, bsd-3-clause
  small real conda-forge maintenance traces

nvidia/Nemotron-SFT-OpenCode-v1
  sha 556d5237acff203f3e1a0be49428634c3606cda2
  modified 2026-03-23, ungated, cc-by-4.0
  splits include bash/tool/question/agent-skills variants

lambda/hermes-agent-reasoning-traces
  sha b92885e4f0161d4b2536512710e004d4892cac6e
  modified 2026-04-17, ungated, apache-2.0
  configs: kimi, glm-5.1

ernie-research/MEnvData-SWE-Trajectory
  sha 7da0792504710d476297936765e40de3fd387097
  modified 2026-02-03, ungated, apache-2.0
  small multi-language SWE trajectories, OpenHands/Claude tagged

penfever Qwen3.5/MiniMax agent traces
  qwen3.5-122b workplace 131k sha a9c4e6f3b422c1e15b7b71c5b7c41f31a550c9c0
  qwen3.5-122b calendar 32k sha 480310386d8f22f6c22c18699a933e98d5645157
  minimax-m27 workplace 131k sha 455ca742ead2620429c4f23fefe4e19b4e5c9940
  minimax-m27 calendar 131k sha f654032fc1026bfe602127f98c5cdbe78f2ec789
  modified 2026-06 to 2026-07, ungated, sparse cards; sample before training use
```

Candidate but not default:

```text
allenai/big-reasoning-traces
  sha 5cc07ee9e71a1a642aeb130438452d7e63c5cc5e
  modified 2025-06-30, ungated, license missing in HF metadata
  DeepSeek configs only; useful for audit, not accepted as frontier default

AIGym/long-context-reasoning-v1
  sha e27005d48952e415eb002fb1b0446547228c97e1
  modified 2025-07-17, ungated, license missing in HF metadata, low adoption
  inspect only if we cannot materialize a stronger long-context source
```

## Filtering Rules

- Deduplicate exact text and near-duplicates within each bucket.
- Drop empty, malformed, or template-only rows.
- Drop rows whose useful content is mostly logs of failed retries with no
  successful reasoning signal.
- Drop Claude rows where `message.model == "<synthetic>"`.
- Preserve tool-call transcripts when they carry state transitions; do not
  flatten them into generic prose if the original structure is recoverable.
- Cap any single source so it cannot dominate its bucket.
- Prefer examples that exercise long-context retrieval, tool observations,
  repo navigation, multi-step debugging, or structured reasoning.

## Stratum Use

Write the default source registry:

```bash
python3 scripts/magpie_dataset.py \
  --out-dir out/magpie-frontier-calib-v1 \
  write-default-sources
```

Build the local-only slice for inspection:

```bash
python3 scripts/magpie_dataset.py \
  --out-dir out/magpie-frontier-calib-v1-local \
  --max-seq-len 16384 \
  build-local
```

By default the builder processes selected sources as independent shards in
parallel, then merges those shards into the final labels file in registry order.
Set `--source-workers 1` only when debugging serial behavior, or set
`MAGPIE_SOURCE_WORKERS` / `--source-workers N` to cap concurrency.

Build the full registry, including streaming Hugging Face datasets:

```bash
scripts/run-unified.sh python scripts/magpie_dataset.py \
  --out-dir /workspace/out/magpie-frontier-calib-v1 \
  --max-seq-len 16384 \
  build
```

The final labels file is assembled from per-source JSONL shards under
`sources/`. `--max-seq-len` is the emitted token-window size, not a truncation
cap; longer examples are preserved as overlapping windows with source sequence
metadata.

For a bounded remote smoke test:

```bash
scripts/run-unified.sh python scripts/magpie_dataset.py \
  --out-dir /workspace/out/magpie-frontier-calib-v1-smoke \
  --max-seq-len 4096 \
  build --limit-bucket benchmark_agent_reasoning --max-scan-rows-per-source 128
```

For a fast pre-tokenized Fable/local smoke path:

```bash
python3 scripts/magpie_dataset.py \
  --out-dir out/magpie-frontier-calib-v1-fable-smoke \
  --max-seq-len 16384 \
  build-local --no-tokenize-text --limit-bucket curated_fable5
```

First real observe target:

```bash
scripts/run-unified.sh python scripts/reap_observe.py \
  --model ornith-1.0-35b \
  --hf-model deepreinforce-ai/Ornith-1.0-35B \
  --data /workspace/data/magpie-frontier-calib-v1.labels.jsonl \
  --data-manifest /workspace/data/magpie-frontier-calib-v1/magpie_manifest.json \
  --tensor-split 10 32 \
  --device-ids 0 1 \
  --max-seq-len 8192 \
  --batch-size 1 \
  --num-samples 4096 \
  --router-topk-capture 16 \
  --reap-token-chunk-size 256 \
  --reap-norm-clip-multiplier 8 \
  --nf4-cache-dir /workspace/cache/nf4-frozen \
  --out /workspace/out/ornith35b-reap-observe-magpie-v1
```

If memory allows, repeat at 16k before surgery. The dataset itself should be
usable at 16k+ even if the first observe run is 8k.

## Acceptance Criteria

- The dataset can be rebuilt from pinned sources with one command.
- Build output includes counts, hashes, and filter summaries.
- Source/bucket proportions match the documented plan within one example.
- At least 95% of rows tokenize below the intended calibration max length, or
  the manifest explains truncation/packing.
- Local Fable/local traces are individually traceable back to their source files.
- The REAP observe run records the Magpie manifest path in its output manifest.

## Open Implementation Tasks

- Materialize the pi-squared Google Drive JSONL source and pin its local file
  hash in `magpie_sources.json`.
- Add a report that shows router/expert preservation pressure by bucket.
- Run the authenticated full remote build and record the final manifest hash.
