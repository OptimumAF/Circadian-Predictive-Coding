# Open-Jev — selected native reference

The initial 2026-10-22 source review covered metadata only. The later
[CPU smoke check](#what-ran-locally) loaded the selected release and evaluated
one query twice. The second request reversed the candidate order. It is one
labeled case. The upstream benchmark figures remain the authors’ results.
Contrastive LM, Context LM and causal Qwen have separate entries.

## Exact selected identities

| Item | Identity |
|---|---|
| Inspected source | [`bd4118882f733574a3250a4b65fe4d884130c08b`](https://github.com/Zefan-Cai/Open-Jev/tree/bd4118882f733574a3250a4b65fe4d884130c08b) |
| Released adapter/head | [`ZefanCai/Open-Jev-2B@0c7aa498b1627be8da4acf34c863ff0ee0a92785`](https://huggingface.co/ZefanCai/Open-Jev-2B/tree/0c7aa498b1627be8da4acf34c863ff0ee0a92785) |
| Required base/tokenizer | [`Qwen/Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc`](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) |
| Upstream deployment recipe source | `80ca8e81d08992cb2a4cbb6a0caa1355ad3e5aee`; separate from inspected source |
| Package-declared training source | `99e881108c6cacadafd364088505e84975ca43fc`; not a locally reproduced training run |

[Pinned package model configuration](https://huggingface.co/ZefanCai/Open-Jev-2B/blob/0c7aa498b1627be8da4acf34c863ff0ee0a92785/package/checkpoint/model.json)
requires base revision above, max_length4096/rank8. The package omits base weights.
Loader `jev.serving.load_predictor(checkpoint=...)` loads native adapter/head and
saved temperature1.518796342858676; generic text-generation PEFT loading is not
equivalent. [Loader source](https://github.com/Zefan-Cai/Open-Jev/blob/bd4118882f733574a3250a4b65fe4d884130c08b/jev/serving.py).

## Native semantics

`POST /v1/systemone` accepts state/questions. Choice criteria map ID→description;
both names and descriptions enter independently scored candidate prompts.
Requests may also contain native Noul/Score, which our first bridge does not
implement. Choice replies provide choice/probabilities/confidence; raw logits
are absent. First supplied candidate wins exact ties. Confidence is a
chance-relative margin, `(max(p)-1/K)/(1-1/K)`, singleton1, not correctness probability.
The local bridge preserves request order/probabilities and raw body; it does not
softmax or recalibrate replies. [Request/response source](https://github.com/Zefan-Cai/Open-Jev/blob/bd4118882f733574a3250a4b65fe4d884130c08b/jev/api.py),
[confidence source](https://github.com/Zefan-Cai/Open-Jev/blob/bd4118882f733574a3250a4b65fe4d884130c08b/jev/metrics.py).

Native tokenizer uses the exact base revision, right padding, user chat template,
generation prompt and thinking disabled; last nonpadding token supplies the
scalar head. Overlength input refuses instead of truncating. LoRA/scalar training
uses declared NLL plus Brier weighting; calibration is separate. Preserve these
semantics for future adapters. [Model source](https://github.com/Zefan-Cai/Open-Jev/blob/bd4118882f733574a3250a4b65fe4d884130c08b/jev/model.py),
[training provenance](https://huggingface.co/ZefanCai/Open-Jev-2B/blob/0c7aa498b1627be8da4acf34c863ff0ee0a92785/package/provenance.json).

## What ran locally

The [recorded CPU smoke](../../RESEARCH_ROADMAP.md#previous--real-native-choice-smoke-accepted-2026-10-22-utc)
used the [pinned Python loader](../../scripts/run_open_jev_native_smoke.py)
offline with a 256-token limit per candidate, batch size one and caching
disabled. The setup verified 17 files against the recorded Git and LFS identities.
The first dependency plan would have replaced Torch and CUDA. The run used
a separate CPU overlay with the existing Torch installation instead.

One float32 model load served the support query in both orders. Across four
candidate forwards the scorer processed 232 input tokens and generated none.
Reversing the order preserved every probability. Both requests selected
**password**. The wrapper took 23.41 seconds. Peak process RSS was about
12.94 GiB. Prediction left the Torch RNG unchanged. Initialization changed it and the number of
uninstrumented draws is unknown.

The [six-case comparison](../../RESEARCH_ROADMAP.md#previous--six-case-native-baseline-accepted-r52-complete-2026-10-22-utc)
put Open-Jev and the linear control at 4/6 each, with the lexical control at 3/6.
The candidates contained the target in four cases. The two missing targets
caused infinite negative log-likelihood for all three methods. This small
development comparison leaves calibration, broader competence and retention
unresolved. The later
[workflow](../../RESEARCH_ROADMAP.md#previous--native-multi-step-workflow-measured-2026-10-22-utc)
improved from zero to one success in three cases and still had zero recoveries.

## Terms, resources and remaining gates

The project records MIT for source and Apache-2.0 separately for the package
and base weights. The declared training used 80,816 rows. The redistributable
split omits 1,700 Wikispeedia records whose redistribution permission remains
unresolved. No dataset rows were fetched or adopted.
[Model card](https://huggingface.co/ZefanCai/Open-Jev-2B/blob/0c7aa498b1627be8da4acf34c863ff0ee0a92785/README.md),
[notices](https://github.com/Zefan-Cai/Open-Jev/blob/bd4118882f733574a3250a4b65fe4d884130c08b/THIRD_PARTY_NOTICES.md).

The observed host had an RTX 3080 with 10 GiB of GPU memory and
68,399,599,616 bytes of RAM. Upstream reports
a 6.917 GiB allocator peak on specific H200 workloads and a CPU deployment. Neither
establishes local fit, latency, dtype parity or clean environment compatibility.
Two-billion-scale BF16 is a plausible local candidate; run no automatic fallback
or quantization. Inference extras require Transformers 5.10.2/PEFT 0.19.1/Accelerate
1.13.0 and Torch >= 2.8. [Pinned deployment guide](https://github.com/Zefan-Cai/Open-Jev/blob/bd4118882f733574a3250a4b65fe4d884130c08b/docs/deployment.md),
[dependency source](https://github.com/Zefan-Cai/Open-Jev/blob/bd4118882f733574a3250a4b65fe4d884130c08b/pyproject.toml).

The CPU used float32 in place of BF16. The CPU check covers one
Python path in an existing environment. GPU fit, clean installation, HTTP
serving and the byte identity of every materialized tensor remain unverified.
The tokenizer and order controls cover only the fixed cases. The native codec
cannot authenticate a running checkpoint or match an echoed nonce.
The upstream response supplies none. The [initial source-read limit failure](../../RESEARCH_ROADMAP.md#previous--native-contracts-and-choice-codec-accepted-2026-10-22-utc)
is still recorded separately.

The original reports are local to the evidence store at
`artifacts/runs/native-decision-contracts-20261022/RESULTS.md` and
`artifacts/runs/open-jev-native-smoke-20261022/RESULTS.md`. The [Choice bridge guide](../native-choice-bridge.md#bounded-native-checkpoint-smoke)
describes the procedure. The original allowance is spent.
