# Learn a starting offset from a preceding TRAIN trace

The [binary iteration trace](coupled-iteration-trace.md) can fit one offset
per hidden unit from a prior relaxation. On a later call the offset moves
the starting point before the first energy evaluation. The ordinary path
still starts from the model's target-free feedforward pass.

For two authorized parameter updates, use the [paired TRAIN call](coupled-train-pair.md)
to publish directly from each trace. Calling `train_epoch` after a trace
runs inference again and discards the trace's gradients.

This option belongs to a prospectively authorized pair of ordinary TRAIN
calls. The caller must keep both batches in the same permitted training
stream, in causal order, with the same hidden-unit identities. Equal shapes
alone cannot verify those conditions. The role string grants no access.
An offset carries information from earlier TRAIN targets, even for a batch
of one. Keep the source trace private to that training scope and discard
it when that scope ends.

## Use two fresh traces

The following fragment shows the interface for an already authorized pair.
The two argument tuples each contain parameters, features, binary targets
and per-layer precisions. Declare the policy and cost limits in advance.

```python
from src.core.coupled_iteration_trace import TrainIterationTrace

fit = TrainIterationTrace()
prior = fit.run(
    *previous_train, role="train", max_steps=cap, learning_rate=rate,
    policy=policy, fit_correction=True,
)
if prior.diagnostics.used_fallback or fit.correction_work is None:
    raise ValueError("no accepted correction for this pair")

current = TrainIterationTrace()
result = current.run(
    *next_train, role="train", max_steps=cap, learning_rate=rate,
    policy=policy, initializer_from=fit,
)
```

For each unit, subtract its original feedforward activation from its final
accepted latent for each row. The mean of those differences is the constant
that minimizes the sum of squared reconstruction errors for that unit.
The [offset helper](../src/core/coupled_train_correction.py) stores these
values as detached tuples of floats. Mutating the first call's arrays after
return cannot change the offsets. A successful cap exit with accepted work
can supply a fit even when the convergence threshold was missed.

On application, each original layer receives its own offset across all rows.
The batch length may change. The hidden depth and widths must agree. Later
layers start from their own original predictions, so each shift enters once.
The current targets first participate in the ordinary energy evaluation.
The [guarded loop](../src/core/coupled_inference.py) still owns every proposal,
minimum, cap, convergence decision and safety refusal. The option leaves
the learner, parameter update, prediction and checkpoint interfaces alone.

## Account for attempts and failures

Fitting and applying in the same trace is invalid. An application trace
cannot supply another fit. A fallback returns the existing guarded result
and publishes no offset. A missing or failed fit raises before a new forward
pass. Matrix and layer checks reject malformed geometry before offset
arithmetic. Arithmetic overflow raises. An error after the fit call's loop
can leave a complete loop report with no usable offset. A failure before
entering the loop leaves the report empty. Keep the original exception and
all incurred work.

The observer's separate `correction_work` reserves an operation, row count,
ordered widths and `elements` equal to rows times the sum of widths. This
reservation precedes arithmetic and survives a later failure. It is an
upper charge for a partial attempt. Validation and the original forward
pass also cost work when a shape refusal precedes the reservation.

For a complete fit with B rows and H total hidden units, charge BH
subtractions, H reductions over B rows, H means, temporary arrays and H
retained scalar offsets. Applying to N rows adds NH scalar additions plus
conversion, validation and allocation. Include the preceding relaxation,
both forward passes, every attempted proposal, guards and observation
overhead. The scalar reports count the original kernel calls separately.
The [phase work formula](coupled-bounded-inference.md) prices the original
initialization only. A matching phase result alone cannot establish equal
cost after enabling this option.

## What would falsify the implementation

A scripted first update with known accepted displacements must give their
column means at the next call's step zero. Holding the prior fit and current
features fixed while changing just the current labels must preserve that
initial point. Zero offsets must reproduce the original stopping diagnostics
under the same scripted returns. A rejected prior attempt must confer no fit.
These are software conditions. Accuracy, elapsed cost, retained quality and
generalization still require a separately frozen comparison under
[P7.3](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/31).
