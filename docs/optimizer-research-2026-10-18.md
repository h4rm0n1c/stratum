# Optimizer research — 2026-10-18

Research and code comparison only. No optimizer changes or training runs.

## Primary sources

- [Qwen3.8-Next architecture report, §3](https://arxiv.org/html/2608.30320#S3), August 31, 2026.
- [Approximate Muon with low-rank adapters](https://arxiv.org/html/2608.14492v1), August 14, 2026.
- [The Polar Express](https://arxiv.org/abs/2505.16932), May 2025.
- [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982), February 2025.
- [When Does Muon Actually Win?](https://arxiv.org/abs/2610.21555), October 15, 2026. The abstract was available; the HTML full text failed to load during this review.

## What Qwen contributes

The report describes parameter-role assignment, rather than alternating AdamW/Muon steps. It uses Nesterov momentum, eight Polar Express iterations, and semantic splitting of fused operators. Routers and elongated low-rank residual projections use AdamW; n-gram tables use Adam without weight decay. Stability reflects architectural changes too, so its lack of QK clipping does not justify removing Stratum's safeguards.

## Current Stratum implementation

Confirmed directly in `stratum/muon.py`, `stratum/optim.py`, and `scripts/train.py`:

- `MuonAdamW` already combines matrix Muon updates with scalar/vector AdamW fallback.
- Selection defaults to tensor rank, with explicit exceptions for Q/K or fused-QKV parameters when `muon_qk_mode=adamw`.
- Momentum is an exponential average, orthogonalized directly; there is no Nesterov lookahead in the current update.
- Orthogonalization uses five iterations by default and repeats the same polynomial coefficients `(3.4445, -4.7750, 2.0315)`.
- Shape scaling is already `0.2 * sqrt(max(rows, cols))`.
- Higher-rank weights are treated as batches of matrices over their last two dimensions. That separates stacked experts, but does not split semantic suboperators concatenated within one matrix.
- The training entry point installs PEFT LoRA adapters. The optimizer handles their trainable factors independently; it has no paired-factor/composite-adapter update.
- CPU optimizer offload is supported, so GPU optimizer-kernel techniques cannot be assumed to accelerate the default offloaded path.

## The most relevant new research

The low-rank-adapter paper distinguishes per-factor Muon from optimizing the effective adapter update. It proposes sMuon, using a linearized objective and a matmul-only implementation, and compares AdamW, per-factor Muon, LoRA-Muon, Riemannion, and sMuon. Results depend on model and benchmark; its strongest SFT showing is on a Muon-pretrained base. This is evidence for an experiment, not a universal replacement recommendation.

The mathematical issue is visible without adopting any particular optimizer. For an adapter `D = B @ A`, changes to both factors imply:

```text
D_new - D = dB @ A + B @ dA + dB @ dA
```

Orthogonal factor updates therefore do not guarantee an orthogonal effective weight update. For Stratum, measuring only the individual factor updates can obscure the geometry actually applied to the model.

## Recommended experiment

1. Freeze a reviewed dataset, grouped held-out split, base checkpoint, adapter rank, token order, and effective batch size.
2. Compare AdamW, existing per-factor MuonClip, and an adapter-aware candidate. Allocate a comparable small learning-rate search to each; equal numerical learning rates are not necessarily fair.
3. Keep the same applicable QK safeguards across arms initially. Study clipping separately afterward.
4. Measure held-out loss, task behavior, elapsed time, optimizer time including exposed offload/transfer costs, memory, QK maxima, and clipping frequency/severity. Compare both equal-token and equal-time budgets.
5. Inspect effective adapter-update norms and spectra on a small fixed layer sample. Separate rank effects from optimizer effects.
6. Test Nesterov and orthogonalization changes individually after establishing the baseline; changing all optimizer choices together would obscure causality.

The October small-model benchmark reports better token efficiency for Muon but worse language-model wall-clock results with its reference implementation. It does not establish what happens on this hardware; it reinforces measuring end-to-end time rather than assuming fewer tokens means faster training.

Before implementing sMuon, review zero-initialized factor handling, numerical regularization, momentum transport, factor pairing across CPU copies, checkpoint/resume semantics, PEFT scaling, and fused-module layouts. These are implementation questions, not validated capabilities of Stratum today.
