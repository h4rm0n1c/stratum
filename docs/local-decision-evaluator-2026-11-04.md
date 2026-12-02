# Local typed decision evaluators — 2026-11-04

## Direction

Use a replaceable local decision model as a candidate for the high-volume
semantic evaluation stage. These systems return probabilities over declared
answers without generating a prose verdict. This is a meaningful alternative
to a generative judge, but neither correctness nor numerical replay follows
automatically from that interface.

This is a research/design note. No candidate has been installed, benchmarked on
our hardware, calibrated on our trajectories, or integrated into dataset export.

## Candidates and source findings

| Candidate | Relevant capability | Constraint to verify |
| --- | --- | --- |
| [Laya](https://github.com/NandhaKishorM/laya) | Non-autoregressive typed choice, score and yes/no decisions; small encoder-style baseline. | Its multilingual path defaults to a 1,024-token limit despite supporting up to 8,192. Explicit model selection, token budgeting and omission checks are necessary. No bitwise replay contract established here. |
| [Perplexity Decider Flash v1.2](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2) | Apache-2.0 Qwen3.5-4B decision model distilled from larger decision models; option probabilities and logits. | Custom runtime. Grouped questions attend to one another, so grouping can change judgments; start with one criterion per request. Weight access, device compatibility, memory and replay need local verification. |
| [djev](https://github.com/prakashkagitha/djev) | Jev-compatible typed decisions with explicit replay testing, inference fingerprinting and batch/cache determinism work. | Reported tests use H100 NVL and a patched SGLang stack with a 9B model. Results do not establish support or replay on our 3080/V100. Treat its engineering and tests as a reference, not a drop-in deployment promise. |
| [local-jev](https://github.com/amithgc/local-jev) | Local compatibility layer using next-token option probabilities or NLI; useful adapter baseline. | A wrapper over an instruction model is distinct from a decision-trained checkpoint. README describes shortening long states; unacceptable as silent behavior in our evidence path. |

Latency and accuracy claims in these sources are author measurements, not our
measurements. Training with a proper scoring rule does not establish calibration
on coding trajectories.

## Proposed evaluation boundary

1. Build a source-anchored evidence view from the indexed source store. Include
   the task, available actor context, action and observed consequences, with
   explicit gaps and stable record identifiers. Nearby raw records alone do
   not establish complete context or causality.
2. Ask separate typed questions for observed outcome, avoidable mistakes,
   efficiency and recovery. Each rubric must permit insufficient evidence;
   an unknown outcome must not become a failed outcome. Record the probability
   vector, not just its maximum or a single aggregate quality score.
3. Where evidence attribution is required, ask the model to select from
   supplied source identifiers, then validate those selections. A valid source
   identifier proves location, not that the evidence supports the judgment.
4. Pin weights, tokenizer, rubric/template, option order, evidence content,
   context policy and runtime/device configuration. Hash the request and
   fingerprint the backend. Cache verified results against both identities.
5. Compare best/ordinary/worst within comparable task and difficulty cohorts.
   Preserve uncertainty and separate quality dimensions. Sampling labels
   must not silently become RL rewards or supervised targets.

Evidence is retrospective for judging outcomes; subsequent outcomes must remain
excluded from the actor prompt used to train the original decision. Keep those
two views separate.

## Acceptance experiment before corpus-wide scoring

- Use source-disjoint held-out coding trajectories with checked judgments and
  executable outcome checks where possible. Deliberately include missing
  context, parallel tools, failures followed by recovery and long evidence.
- Measure wall-clock latency, throughput, memory and coverage by input length
  on available hardware. Include extraction, tokenization and I/O as well as
  model-only time. Refuse oversized inputs or retrieve additional evidence;
  do not silently clip them.
- Compare probability vectors and verdicts over repeated requests, process
  restarts, cold/warm prefix caches and different batch compositions. Report
  exact replay separately from tolerance-based numerical agreement. A cache
  hit alone is not a replay test.
- Permute option order, vary benign wording and compare single-question versus
  grouped requests. These measure semantic stability, distinct from replay.
- Measure false acceptance, false rejection, abstention, calibration and
  selective precision. Audit confidently accepted cases as well as uncertain
  ones. Freeze criteria and thresholds before evaluating the held-out set.

[Rao and Callison-Burch's rubric-judge comparison](https://arxiv.org/abs/2609.29769)
reports correlated errors between decision models and generative judges,
including confident errors. An LLM agreeing with the local evaluator therefore
cannot serve as independent validation. Our acceptance experiment must establish
performance on our own evidence and tasks.

Start with Laya as the small-model baseline and Decider Flash as the larger
decision-trained candidate; borrow djev's replay requirements without committing
the project to its serving stack. Keep adapters behind one typed result contract
so model replacement does not require rebuilding normalization or selection.
