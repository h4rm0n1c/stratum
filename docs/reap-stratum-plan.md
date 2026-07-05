# Stratum REAP Planning

This is the local shape for REAP-style MoE pruning in Stratum.

## Alignment

- Cerebras REAP scores experts with router-weighted expert activation norm.
- The Qwen3.5 Modal variant is mostly an orchestration/model-compatibility fork, not a different pruning algorithm.
- Goodfire VPD/parameter-decomposition work is not an implementation dependency, but it is a useful warning: low average use does not prove a component is disposable. Narrow capabilities can be sparse and still important.

## Local Constraints

- Do not assume full model residency. Ornith/Qwen3.5-scale observe runs must use Stratum's staged/layer workflow, NF4 runtime/cache where useful, and CPU summaries.
- Observation may use NF4 runtime weights. Authoritative surgery must later rewrite BF16/16-bit checkpoint tensors.
- Avoid upstream REAP's large all-expert activation layout. The Stratum observer recomputes only routed experts and chunks routed tokens.

## Ornith Baseline

`deepreinforce-ai/Ornith-1.0-35B` is a Qwen3.5-MoE text stack under
`model.language_model`, not the older Qwen3-MoE layout.

Observed config/accounting:

```text
model_type: qwen3_5_moe
text_model_type: qwen3_5_moe_text
num_hidden_layers: 40
num_experts: 256
num_experts_per_tok: 8
hidden_size: 2048
moe_intermediate_size: 512
shared_expert_intermediate_size: 512
total text params: ~34.66B
routed expert params: ~32.21B
active routed experts at top-k 8: ~1.01B
active text path including embed/lm_head: ~3.45B
```

In Qwen model-name terms, that makes Ornith effectively a 35B-A3B-class model
with top-k 8 routing. A 27B-A4B-ish target is therefore not just "drop experts";
it likely means pruning to roughly 195 experts per layer while raising
`num_experts_per_tok` to about 12. That target must be validated by dry-run
parameter accounting before real surgery.

## Current Observe Signal

For each MoE layer and expert, Stratum records canonical REAP fields:

```text
expert_frequency
ean_sum
weighted_ean_sum
weighted_expert_frequency_sum
reap = weighted_ean_sum / expert_frequency
```

It also records router telemetry:

```text
probability mass
top1/top-k counts
rank histogram
entropy
top1 margin
```

For Ornith A3B to A4B-ish planning, capture must be wider than the current
top-k. Use `router_topk_capture=16` for real calibration so ranks 9-12 are
observed before any plan raises `num_experts_per_tok`.

## Robust Signal

The observer also records clipped REAP fields:

```text
clipped_weighted_ean_sum
clipped_reap = clipped_weighted_ean_sum / expert_frequency
spike_dependency = weighted_ean_sum / clipped_weighted_ean_sum
```

The clipping is only for scoring diagnostics. It does not mutate the model or router. Its purpose is to stop one-off expert-output norm spikes from dominating a pruning decision.

## Planner

The first planner is deliberately inspectable. Per layer, it scores each expert with:

```text
score =
  normalized_clipped_reap
  + usage_weight * normalized_frequency
  + backup_weight * normalized_rank_backup_count
  - spike_weight * max(0, spike_dependency - 1)
```

Then it keeps the top scoring experts in that layer and emits:

```text
keep_experts
drop_experts
router_remap
score_rank
```

This is not a learned policy, clustering pass, or model edit. It is an auditable bridge from observe to dry-run surgery.

## Next Stages

Before real surgery, add:

- the Magpie frontier calibration dataset described in
  `docs/magpie-frontier-calibration-plan.md` (V2: pi-squared dropped,
  PotatoHD/conda-forge dropped, penfever + SWE-Next + ThoughtWorks added,
  balanced 24/17/11/11/15/15/8% split);
- a separate plain-text imatrix corpus/export path described in
  `docs/imatrix-calibration-corpus.md`;
- source-aware observation metadata for Magpie rows;
- ablation/KL/loss validation for candidate plans;
- dry-run tensor surgery manifest;
- real BF16 surgery only after dry-run validates.

## Current Status

The front half is implemented and smoke-tested:

- `scripts/reap_probe.py` probes config, tensor names, MoE module names, and
  adapter compatibility.
- `scripts/reap_observe.py` runs no-backward calibration through Stratum with
  NF4 frozen-weight streaming and records router plus REAP-style expert stats.
- `scripts/reap_plan.py` emits an inspectable keep/drop/remap plan and markdown
  report.
- `ornith-1.0-35b` / `qwen3.5-moe` adapters support the Qwen3.5-MoE text stack.
- Sharded checkpoint streaming can reconstruct Qwen-style fused expert tensors
  from per-expert HF tensors.

Smoke output is intentionally not a real pruning signal:

```text
observe smoke: 1 sequence, 354 tokens, max_seq_len 512, router_topk_capture 8
plan smoke:    mechanically valid 197/256 expert plan, top-k 8
```

That proves the plumbing runs. It is not enough data to choose experts for a
release checkpoint.
