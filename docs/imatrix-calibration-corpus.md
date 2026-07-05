# Imatrix Calibration Corpus Notes

This note records what Stratum should mean by an imatrix corpus. It is separate
from the Magpie REAP observer dataset.

## Verified Reference Corpus

The ubergarm calibration file used as a reference is a flat text corpus:

```text
https://gist.githubusercontent.com/ubergarm/edfeb3ff9c6ec8b49e88cdf627b0711a/raw/ba5b01b6960a86874592f5913e283746ff734483/ubergarm-imatrix-calibration-corpus-v02.txt
```

Local inspection on 2026-07-05 showed:

```text
1,699,017 bytes
16,896 lines
plain .txt
sha256: 6fd2187f10ab1b742cf85eaf35cf9fa20863a557f68451d6535195774cf1fd0a
```

It is not JSONL, not chat messages, and not an observer labels file. It is a
raw token stream made from broad language-model calibration material.

The visible provenance classes match a Pile-style mixture:

- GitHub/source-code files
- StackOverflow-style Q/A
- PubMed and PubMed Central scientific text
- USPTO patent text
- Wikipedia-style multilingual encyclopedia text
- scraped web/news/blog/product pages
- technical documentation
- math/OEIS-style snippets

The tail block is TinyStories-style synthetic short stories separated by
`<|endoftext|>`.

This is consistent with the public dataset cards:

- The Pile: 825 GiB, 22 component language-modeling datasets, including
  GitHub, StackExchange, PubMed, PubMed Central, USPTO, Wikipedia, and web
  crawl components.
- TinyStories: GPT-3.5/GPT-4 generated short stories distributed as text
  files.

The important lesson is not the exact source identity of every paragraph. The
important lesson is the corpus shape: broad pretraining/eval-like text
flattened for activation-importance collection.

### Novaciano Calibration Variant

The Train-With-Erotiquant3 file checked on 2026-07-05:

```text
https://huggingface.co/spaces/Novaciano/Train-With-Erotiquant3/raw/1ed03c8d5eb4f359942ee3a8c209a68bcee5cdb4/calibration_data_v5_rc.txt
```

Local inspection showed:

```text
437,065 bytes
4,801 lines
plain .txt
sha256: 2a0118c633250aad448cfc2d103e10a731af6974dab1738ca19261fce3587b80
```

This file is exactly the first 437,065 bytes of the ubergarm v02 corpus. It is
therefore a truncated prefix, not an independently curated remix. It has no
`<|endoftext|>` separators and does not include the large TinyStories-style tail
from ubergarm v02, although a few early "Once upon a time" passages still occur
inside the prefix.

### Cerebras REAP Calibration Mix

Cerebras REAP is a useful calibration reference, but it is not a llama.cpp
imatrix text corpus. The public `CerebrasResearch/reap` repository documents a
structured REAP observer calibration mix for agentic reasoner checkpoints:

```text
theblackcat102/evol-codealpaca-v1:4096
Salesforce/xlam-function-calling-60k:4096
open-r1/Mixture-of-Thoughts[code]:4096
open-r1/Mixture-of-Thoughts[math]:4096
open-r1/Mixture-of-Thoughts[science]:4096
SWE-bench/SWE-smith-trajectories(tool):4096
```

That is 24,576 samples at maximum sequence length 16,384 tokens. In the REAP
code, those sources are loaded as Hugging Face datasets, converted to chat
messages, and passed through the model tokenizer chat template. xLAM carries
tool definitions and assistant tool calls. SWE-smith carries multi-turn
trajectory messages plus a fixed editor/bash/submit tool set.

For Stratum, this means Cerebras informs the Magpie observer mix and the
agent/tool slice of an imatrix export. It does not replace the broader flat-text
language-model corpus needed for imatrix quantization.

## Typical Composition and Provenance

The small public imatrix text corpora checked so far are best understood as
deployment-shaped activation calibration text, not training sets and not
preference datasets. Their useful property is breadth: they expose the
quantizer to many token regimes the model may see after deployment.

A typical corpus should include:

- source code and generated source documentation: C/C++, Python, shell, SQL,
  Java/C# docs, Doxygen/Javadoc HTML, package docs, build rules, config files;
- technical Q/A and explanations: StackOverflow/StackExchange-like questions,
  answers, math proofs, code explanations, concise instruction-following
  examples;
- scientific and academic prose: PubMed/PMC-style articles, abstracts,
  methods sections, citations, equations, arXiv-style technical writing;
- encyclopedia and reference prose: Wikipedia-style articles, multilingual
  reference text, organization/product/place descriptions;
- web/news/blog text: scraped pages, product/service pages, press/news prose,
  transcripts, public-interest articles;
- patents and formal documents: USPTO-like technical/legal language and long
  structured claims or descriptions;
- math and symbolic snippets: OEIS entries, formulas, theorem/proof fragments,
  tables, numeric sequences;
- public-domain literature and narrative prose: book excerpts, short stories,
  dialogue, and simple synthetic stories;
- model-facing deployment text: rendered chat transcripts, tool call/result
  text, logs, markdown, long prompts, and agent/code traces.

Rough provenance in the checked reference files appears to come from
Pile-like pretraining sources plus TinyStories-style synthetic narrative text.
The observed source families include GitHub/source code, StackExchange,
PubMed/PubMed Central, USPTO, Wikipedia-like text, scraped web pages,
technical documentation, OEIS/math snippets, public-domain literature, and
small LLM prompt/response examples.

The exact identity of every paragraph is less important than preserving the
distributional roles:

- code-heavy text covers identifiers, punctuation, indentation, comments, and
  generated API docs;
- prose-heavy text covers natural language frequency, paragraph structure, and
  long-range dependencies;
- science/patent/reference text covers dense terminology, citations, symbols,
  and formal structure;
- Q/A and chat text covers conversational formatting, short prompts, answers,
  and assistant-style completions;
- tool/log/agent text covers the tokens Stratum specifically wants to preserve
  after quantization.

Do not treat a truncated prefix as a new recipe. The Novaciano file is useful
as a small smoke corpus, but because it is only the beginning of ubergarm v02 it
over-represents the early source-code/documentation chunks and omits the large
TinyStories tail. It is not evidence that imatrix corpora should remove
children's stories wholesale.

## Public Frontier Equivalent

As of the 2026-07-05 inspection, there is no clear public "frontier imatrix"
equivalent in the same sense as frontier agent-trace observation datasets.
Public Hugging Face search results for imatrix/calibration corpora show useful
community artifacts, but they mostly fall into these categories:

- small flat text or parquet corpora for llama.cpp imatrix generation;
- wiki-derived or language-specific imatrix inputs;
- processed Bartowski-style calibration data with chunking/semantic splitting;
- model-specific `.imatrix` storage repositories;
- synthetic or instruction-heavy calibration sets selected for local
  quantization experiments.

Representative public references include:

```text
eaddario/imatrix-calibration
froggeric/imatrix
lemon07r/bartowski-imatrix-v5-semantic
ikawrakow/imatrix-from-wiki-train
TFMC/imatrix-dataset-for-japanese-llm
DataSoul/chinese-imatrix-data-and.dat
liodon-ai/imatrix-calibration-corpus
```

These are useful references for format and practice, but none of the inspected
results should be treated as a ready-made frontier deployment corpus for
Stratum. The closest public frontier-equivalent material is currently on the
observation side: recent agent traces, tool-call traces, long-context
workplace/calendar traces, and coding-agent sessions. Those can feed a
Stratum-specific imatrix export only after rendering to plain deployment text
and mixing with broad language-model calibration material.

## Observer Dataset vs Imatrix Corpus

The Magpie observer dataset answers:

```text
Which MoE experts matter for the behaviors we want REAP to preserve?
```

It should retain source metadata, row provenance, normalized chat/tool
structure, and labels for Stratum's observe/plan reports.

The imatrix corpus answers:

```text
Which activation magnitudes matter when quantizing this model?
```

It should be a plain rendered text stream. It should not contain observer-only
metadata, JSON schemas, loss masks, labels, or per-row provenance fields.

## Stratum Direction

Do not feed Magpie labels JSONL directly to llama.cpp imatrix. Build a separate
export artifact.

The Stratum imatrix exporter should:

- render accepted normalized samples into plain text;
- include a broad Pile-like base slice, not only agent trajectories;
- include Stratum-specific preservation slices for code, tool use, SWE traces,
  logs, markdown, long context, and local high-quality agent traces;
- allow small curated rare-domain slices when they cover token regimes missing
  from the base corpus, such as legacy systems code, unusual resource formats,
  or architecture-specific documentation;
- keep tool calls/results as literal rendered text when they represent real
  deployment tokens;
- separate unrelated samples with hard text boundaries such as `===========`
  and, where appropriate for the tokenizer/model, EOS marker text;
- avoid observer metadata, labels, manifests, and JSONL wrappers in the final
  `.txt` input.

For MoE models, validate the corpus by running imatrix and checking for missing
or partial tensor/expert data. The target is coverage and stable activation
importance, not a magic row count.

## Practical Mix Rule

Use Magpie as one input to imatrix, not as the whole imatrix corpus.

A reasonable Stratum imatrix corpus should combine:

- broad language-model text similar in spirit to The Pile/TinyStories reference
  corpus;
- Magpie-derived agent/tool/code examples rendered as plain text;
- a capped rare-domain slice for underrepresented token regimes;
- long-context and documentation examples that resemble expected deployment
  prompts;
- local high-value traces only after removing observer-only structure.

The observer dataset can stay targeted and provenance-heavy. The imatrix corpus
should stay broad and deployment-text-shaped so quantization does not overfit
activation importance to only the REAP observation distribution.

## Candidate Rare-Domain Slice: macvox68

`h4rm0n1c/macvox68` is a plausible rare-domain augmentation for Stratum's
imatrix export because it covers code and documentation patterns that the
checked public imatrix corpora appear unlikely to represent well: Classic Mac
OS application code, 68k-era APIs, Rez resources, Speech Manager notes,
OpenTransport/networking notes, UI/dialog resource work, and `.vox` parser
logic.

Inspection on 2026-07-05 checked GitHub `master` at:

```text
bf999215bc970fc36388f278a24dcb81429578db
```

The repository is small:

```text
848 KiB checkout
67 tracked files
22 .md
18 .c
14 .h
 2 .r
 2 .py
 6 .png
 1 .pdf
```

The eligible direct text slice is about 225 KiB / 6,348 lines if limited to
C/H/Rez/Markdown/CMake/README/AGENTS text:

```text
134,701 bytes C/H/Rez
 90,411 bytes Markdown/CMake/readme/agent notes
225,112 bytes total eligible text
```

Use this as a capped augmentation, not as a replacement for broad calibration
text. A practical first pass is to append only the text/code files, exclude
binary PNG/PDF assets, preserve file boundaries, and cap the slice to roughly
5-15% of a small smoke corpus or 1-3% of a larger final imatrix corpus unless
validation shows the target deployment genuinely needs more classic-Mac
coverage.

Recommended rendering:

```text
===========
SOURCE: h4rm0n1c/macvox68@bf999215bc970fc36388f278a24dcb81429578db
PATH: main_window.c

...file text...
```

The goal is rare-token and rare-format coverage: Toolbox-era C idioms, resource
descriptions, old Mac UI terminology, parser tables, and porting notes. The
goal is not to make quantization specialize in macvox68 itself.
