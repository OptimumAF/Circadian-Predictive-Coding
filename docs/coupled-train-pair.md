# Publish two binary TRAIN updates from guarded traces

The [paired call](../src/core/coupled_train_pair.py) uses the accepted latents
and parameter gradients from each relaxation directly. Following a corrected
trace with `train_epoch` would pay for a second relaxation from a fresh start.

## Before the call

Use this interface only when both updates, their order and the transfer of
information from earlier labels are already authorized. Hold one exact
ordinary `CoupledPredictiveCodingNetwork` and both batches exclusively through
the synchronous call. Exclude subclasses, concurrent calls, restores,
topology changes and writes through aliases. Keep both batches in the same
permitted TRAIN stream with the same hidden-unit identities. The role
string and matching shapes cannot verify provenance or causal order.

Supply each batch as a plain tuple of finite float64 matrices. Use one
target column with values in `[0, 1]`. Row counts may differ. Check both
batches beforehand because a second input error can follow the first
publication. Declare both positive finite rates, one
`CoupledInferencePolicy` and a shared per-trace cap with
`policy.min_steps <= cap <= 64` in advance. The latent rate controls
relaxation. The parameter rate controls the weight update.

```python
from src.core.coupled_train_pair import TrainPair

pair = TrainPair()
try:
    pair.run(
        model, (first_x, first_y), (second_x, second_y),
        role="train", learning_rate=parameter_rate, max_steps=cap,
        inference_learning_rate=latent_rate, policy=policy,
    )
finally:
    receipt = pair.receipt
```

## Follow the two publications

1. A private [iteration trace](coupled-iteration-trace.md) starts with the
   ordinary feedforward prediction. It fits the [per-unit offsets](coupled-train-correction.md)
   from the accepted displacement before changing any parameters.
2. The learner prepares the first candidate at the accepted latents.
   The second step requires a usable fit and successful first publication.
3. A fresh trace uses the updated weights for the second feedforward pass.
   It adds the offsets once before scoring step zero. It retains the same
   guards and cannot fit another offset.

Either step stops on fallback, missing accepted work or a failed candidate.
Ordinary `train_epoch` can publish a returned fallback. The pair refuses it
even after an accepted prefix. The first publication stands when the
second step fails. Replaying the pair
would train the first batch again against different parameters.

## Read partial work

The first call spends the pair even on admission refusal. A second call
raises `ValueError`. Original errors propagate. Inspect the read-only
receipt on failure. `started` marks a claimed pair. `complete` requires
two publications. Follow `updates` in order.

- Check `trace_attempted`, `trace_returned` and `diagnostics`. A fit can fail
  after the loop produced diagnostics. Compare `energy_evaluations` with
  `energy_returns` and retain `gradient_norm_evaluations` and
  `energy_comparisons`. Step zero counts as an energy evaluation before
  any proposal. A `None` count means the work is unknown.
- Read `correction_work` as a reservation for fit or application. Charge
  rows times the sum of hidden widths even if arithmetic later fails.
  Application can fail after this charge but before any loop report.
- Distinguish `prepare_attempted`, `prepare_returned`, `publish_attempted`
  and `published`. Check the last flag for confirmed publication.

Charge each forward pass reached, all attempts and guards, and the
[offset work](coupled-train-correction.md#account-for-attempts-and-failures).
Preparation also pays for parameter subtraction and finite checks. When
these pass, the [learner](../src/core/coupled_predictive_coding.py) evaluates
candidate energy at the same latents outside the trace counts. This check
performs no further relaxation.

The pair retains frozen scalar summaries and geometry. Keep these and the
updated model inside the authorized TRAIN scope. A propagated exception can
retain batches and offsets through its traceback. Dispose of tracebacks
inside that scope and avoid exporting frames.

Any future [P7.3](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/31) comparison needs
separate authority, a matched uncorrected control, all overhead and failures
charged, and independent scoring. Publication alone establishes no gain in
accuracy, generalization or speed.
