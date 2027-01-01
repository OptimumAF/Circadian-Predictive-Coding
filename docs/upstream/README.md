# Native model contract records

The four entries below use different decision interfaces. The table separates
the original source inspection from later execution. The lexical and learned
linear controls remain separate points of comparison.

| Family | Interface | What the project verified | What remains open |
|---|---|---|---|
| [Open-Jev](open-jev.md) | Independent candidate scalar readout with saved calibration, typed Choice/Noul/Score | The CPU scorer chose **password** in both candidate orders for a single query. It tied the linear control on the [six-case baseline](open-jev.md#what-ran-locally). | Calibration, broader task performance and parity with the released serving path. |
| [Contrastive LM](contrastive-lm.md) | Separate state and action embeddings with contrastive heads | One [CPU comparison](../clm-frozen-encoder.md) matched the plain-text TRAIN token recipe, last nonpadding token pooling and reference scores. Both readouts chose **refund** for a password request. | Serving parity, calibration and training-data provenance. Full BF16 encoder weights exceed the observed 10 GiB of GPU memory. |
| [Context LM](context-and-causal.md) | Context-file editing agent harness | The [dated release check](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/189#issuecomment-6411630210) identified harness code and instructions. | A trained RL checkpoint revision, its tokenizer and applicable weight terms remain unresolved. |
| [Causal Qwen](context-and-causal.md#causal-control-loader-tokens-and-output) | Generated token IDs and model-specific logits | The decoder passed fixture checks. The [single native attempt](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/191#issuecomment-6416898677) reached tokenizer loading, then stopped before model loading. | The failed attempt did not log the runtime end-of-sequence ID. No generated selection or hardware fit was established. |

[R5.1](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/24) remains open. Its R5.1-E entry covers the single
Contrastive LM CPU case. [#766](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/766) later verified reference
source identity in software without repeating that request. R5.2 covers a
small typed-decision baseline. These results leave broader model quality
and permissions for redistribution unresolved. Source, model and
dataset terms are recorded separately in the individual guides.

The [initial contract inspection](../../RESEARCH_ROADMAP.md#previous--native-contracts-and-choice-codec-accepted-2026-10-22-utc)
loaded no model weights, tokenizer vocabulary, dataset examples or upstream
Python. One response exceeded its limit by a byte. The body was discarded
and the resource gate remains failed. The codec verifies response structure.
It cannot authenticate a loaded checkpoint or a provider’s reported work.

In the later [Open-Jev workflow](../../RESEARCH_ROADMAP.md#previous--native-multi-step-workflow-measured-2026-10-22-utc),
one of three tasks succeeded after training. The workflow refused a revoked
commit but failed to recover a stale parcel. The [Context LM metadata recheck](context-and-causal.md#official-release-metadata-recheck--2026-10-26)
was a separate investigation. Harness packages, ContextBench data and Qwen
base weights leave the trained RL checkpoint unidentified.

The original local reports remain at `artifacts/runs/native-decision-contracts-20261022/RESULTS.md`
and `artifacts/runs/native-ticket-workflow-20261022/RESULTS.md`. They are outside the tracked checkout.
