# Context LM and causal LM: pinned native contracts

Context LM edits an agent’s working context. Contrastive LM embeds states and
actions. The causal Qwen interface specifies text generation. Each needs its own execution
evidence. [R5.1](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/24) remains open. The small typed-decision
baseline accepted under R5.2 establishes neither trained Context LM behavior
nor successful causal generation.

The 2026-10-22 inspection covered source and metadata only. It loaded no
weights, tokenizer vocabulary, dataset examples, packages or device state.
The Context LM recheck and the [causal tokenizer failure](#where-the-causal-attempt-stopped)
are separate observations.

## Official release metadata recheck — 2026-10-26

[Issue #189](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/189)
rechecked the public source/release metadata without model execution. The
[current-commit response](https://api.github.com/repos/facebookresearch/context-language-models/commits?per_page=1)
still returned `483198229ab7b90c0eed4651306ab3b3505aaf50` (2026-10-14), matching
the original pin below. The inspected
[release response](https://api.github.com/repos/facebookresearch/context-language-models/releases?per_page=5)
was empty. Neither a GitHub source pin nor an empty releases list establishes
whether model weights exist elsewhere.

The exact pinned [README](https://github.com/facebookresearch/context-language-models/blob/483198229ab7b90c0eed4651306ab3b3505aaf50/README.md)
and [RL instructions](https://github.com/facebookresearch/context-language-models/blob/483198229ab7b90c0eed4651306ab3b3505aaf50/clm/clm_rl/README.md)
still did not identify a released trained RL model handle. The advertised
zero-shot harness and community integration packages are code/interfaces; the
linked ContextBench artifact is a dataset. The named Qwen3.5-9B base and external
training instructions do not supply an immutable trained Context LM checkpoint.
No weight/tokenizer revision or applicable trained-weight terms can be pinned
from this bounded evidence. They remain **unresolved external prerequisites**,
not permission to substitute random/unofficial weights or label a causal base
as the trained RL result. Existing source and data terms remain separate.

Five bounded direct requests returned 32,347 raw bytes, all HTTP 200. Request time
was 2.568708 s over an 18.547254 s network phase. One ancillary official web view verified the
public repository; its transport bytes were not metered. Three unused requests
were not repurposed into speculative model searches. No weights/vocabulary/
dataset examples/upstream imports/model/RNG/device work or installs. This is a
dated bounded finding, not a global absence claim or legal interpretation.
[Project receipt](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/189#issuecomment-6411630210). The protocol and captured metadata are local to `artifacts/runs/contextlm-release-metadata-20261026/RESULTS.md`.

## Pinned records

| Entry | Exact inspected revision | Meaning |
| --- | --- | --- |
| Context LM | [`facebookresearch/context-language-models@483198229ab7b90c0eed4651306ab3b3505aaf50`](https://github.com/facebookresearch/context-language-models/tree/483198229ab7b90c0eed4651306ab3b3505aaf50), commit date 2026-10-14 | Agent harness/source pin, not a trained checkpoint. |
| Context paper | [arXiv 2609.37725v1](https://arxiv.org/html/2609.37725v1), 2026-09-29 | Context-editing mechanism and reported research methods; no local reproduction. |
| Causal reference | [`Qwen/Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc`](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) | Official post-trained causal model with a vision encoder; separate from an Open-Jev scalar task head or Context LM RL checkpoint. |

The Qwen revision was independently returned by the official model metadata API,
not inferred from a moving main branch. Its card identifies the upstream base as
`Qwen/Qwen3.5-2B-Base`; the inspected artifact is the post-trained `-2B` release.
Do not equate these names or substitute the base for a released decision head.

## Context LM native interface

The [harness documentation](https://github.com/facebookresearch/context-language-models/blob/483198229ab7b90c0eed4651306ab3b3505aaf50/clm/clm_harness/README.md)
and [agent source](https://github.com/facebookresearch/context-language-models/blob/483198229ab7b90c0eed4651306ab3b3505aaf50/clm/clm_harness/clm_agent/harness.py)
implement a Harbor agent using LiteLLM chat messages and tool replies. The model
can issue a `bash` call with a `command` argument. This is an external-action
interface, not an allowed-candidate probability vector, embedding pooler or
classification head. Merely parsing this contract does not authorize commands.

The [context environment](https://github.com/facebookresearch/context-language-models/blob/483198229ab7b90c0eed4651306ab3b3505aaf50/clm/clm_harness/context_env/env.py)
mirrors editable conversation turns in `/tmp/.live_ctx/LIVE_CTX_MAIN.txt` before a
command. Default protection retains the first two original messages (system and
task). After an edit, the harness parses the file, checks the edit/budget policy,
and replaces the live message list. Fit/shrink policies, context/output reserves,
rollback attempts and LM-call limits remain part of the upstream execution cost.
They are not equivalent to a single stateless prediction.

The [transcript parser](https://github.com/facebookresearch/context-language-models/blob/483198229ab7b90c0eed4651306ab3b3505aaf50/clm/clm_harness/context_utils/context_string.py)
uses `[[CTX_TURN ... role=...]]` boundaries. It reattaches the protected prefix,
keeps assistant body text as assistant, converts other edited body roles to user,
drops empty text and merges adjacent compatible roles. It does not reconstruct
native tool-call structure from the edited transcript. A local codec must preserve
this distinction rather than claim arbitrary lossless message round trips.

The [token accounting source](https://github.com/facebookresearch/context-language-models/blob/483198229ab7b90c0eed4651306ab3b3505aaf50/clm/clm_harness/utils/tokens.py)
uses tiktoken (`o200k_base` by default, then `cl100k_base`) and can fall back to a
character estimate. It includes reasoning/content/tool names and arguments.
Those are accounting methods, not proof of exact Qwen tokenizer counts. The
harness can calibrate its gate against server usage; actual usage is unobserved
here. Optional tokenizer-aware FLOPs paths exist but were not executed or fully
qualified in this inspection.

### Objective, release and terms

The [RL description](https://github.com/facebookresearch/context-language-models/blob/483198229ab7b90c0eed4651306ab3b3505aaf50/clm/clm_rl/README.md)
uses Qwen3.5-9B with task-reward GRPO plus a success-gated efficiency term on
context-edit tokens. It documents OpenResearcher `rl` training, 3,040 prompts and
one epoch. Training infrastructure is external (ProRL-Agent-Server/Slime); the
repository supplies patches and describes additional metadata that those patches
do not produce. This is neither a contrastive sentence objective nor next-token
classification of the project's allowed IDs.

No trained Context LM checkpoint ID/revision was identified in the inspected
README/source; the observed GitHub releases response is empty. This is a bounded
finding, not proof that no checkpoint exists anywhere. A released RL weight pin,
its tokenizer and applicable model terms remain unresolved prerequisites for
claims about that trained model. Zero-shot harness use of a separately pinned
causal model is a different condition.

[Code LICENSE](https://github.com/facebookresearch/context-language-models/blob/483198229ab7b90c0eed4651306ab3b3505aaf50/LICENSE)
is CC BY-NC 4.0; its [NOTICE](https://github.com/facebookresearch/context-language-models/blob/483198229ab7b90c0eed4651306ab3b3505aaf50/NOTICE)
also identifies dependency/template attributions. The paper has its own CC BY 4.0
notice. Neither becomes project MIT. [ContextBench metadata](https://huggingface.co/datasets/context-language-model/ContextBench/tree/52bd961207ae9a0a79631c6fb65b162af9272983)
declares Apache-2.0 and test splits; only metadata was read, with no TRAIN
relabeling or benchmark access. Dataset/component rights require their own review.

## Causal control: loader, tokens and output

The [pinned config](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json)
identifies `Qwen3_5ForConditionalGeneration`, with a 24-layer hybrid text decoder,
248,320 vocabulary entries, tied embeddings and a vision encoder. Its [card](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/README.md)
describes causal pre/post-training and text-only chat use. It recommends compatible
recent Transformers/vLLM/SGLang serving; its moving-latest install suggestion is
not an exact local dependency pin. The initial inspection installed and tested no
framework.

The [tokenizer configuration](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/tokenizer_config.json)
identifies Qwen2Tokenizer and special-token/chat settings; the [chat template](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/chat_template.jinja)
handles role/tool/multimodal formatting and thinking configuration. Metadata and
the template were read; full tokenizer JSON, merges and vocabulary were not.
Any future protocol must pin compatible code and all tokenizer assets and
record the thinking, chat template and generation policy.

Native outputs are generated tokens/text (and model-specific token logits), not
project candidate probabilities. A task prompt, label-token mapping, sequence
scoring/termination policy and calibration contract would need separate validation;
no class softmax or raw candidate logits may be invented from a text reply.
The [generated-ID contract](../causal-generated-decisions.md) checks request,
model, candidate ID, termination and usage fields on software fixtures. These
checks leave template and provider behavior, model execution, actual weights
and physical costs unverified.
[The model LICENSE](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/LICENSE)
is Apache-2.0; that does not license unrelated Context LM code or benchmark data.

## Where the causal attempt stopped

The [text bridge](../../src/adapters/causal_choice.py) preserves candidate order.
It checks the prompt prefix and token bounds and recognizes only an explicit
final end-of-sequence (EOS) token as a stop. [The offline decoder](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/190)
accepts valid IDs on fixtures without assigning candidate probabilities.

In [the single native attempt](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/191#issuecomment-6416898677),
nine cached files passed identity checks. The pinned runtime versions matched
and the tokenizer loaded once. The protocol expected its EOS ID to equal
248044, the value in the model text configuration. That assertion failed.
The process exited with code 1 before model loading. It ran zero forward
passes and generated zero tokens. The spent protocol permits no retry or
substitute model.

| Recorded field | Token | ID |
|---|---|---|
| Tokenizer configuration, EOS | `<\|im_end\|>` | 248046 |
| Tokenizer configuration, padding | `<\|endoftext\|>` | 248044 |
| Model text configuration, EOS | — | 248044 |
| Tokenizer EOS at runtime | — | **Unrecorded** |

The files contain metadata. The process never exported the tokenizer’s
runtime EOS value, so it cannot be recovered from this receipt. The failure leaves
the [termination policy](../causal-generated-decisions.md#tests-and-extension-boundary)
unresolved. All 39 software checks passed on each of Windows and Linux.
The failed attempt produced no selection, hardware-fit measurement or accuracy
result. The original local report is `artifacts/runs/causal-native-selection-20261026/RESULTS.md`.

## Hardware and remaining qualification

Official safetensors metadata totals 2,274,069,824 parameters. A simple two-byte
weight-only estimate is 4,548,139,648 bytes; runtime/vision buffers, cache, loading
copies and output memory are additional. Against the stage's observed RTX3080
10,240 MiB / 68,399,599,616-byte RAM, small text-only inference is a candidate,
not a demonstrated fit. The advertised 262,144-token limit is not a claim that
this context fits that GPU. BF16 inference, kernel support and framework
compatibility with a loaded model remain untested on the local hardware.
The Context LM paper's 9B RL model or 27B serving examples exceed 10 GiB in
unquantized two-byte weights alone (rough estimates); no offload/quantization or
paid endpoint is authorized by this record.

The initial metadata inspection left two local records, the request ledger at
`artifacts/runs/native-decision-contracts-20261022/context/fetch-ledger.json`
and the summary at `artifacts/runs/native-decision-contracts-20261022/context/contract-summary.json`.
Exactly 20 bounded metadata requests returned 761,485 raw payload bytes; largest
457,400 bytes, all within 20-second/512-KiB response and 1-MiB total limits. Web
snippets/transport overhead were not metered. One local regex inspection emitted
invalid-escape SyntaxWarnings but completed. No request failed or retried. That
inspection downloaded no weights or vocabulary and performed no upstream imports,
model calls, RNG or device work. The later tokenizer attempt is recorded above.
