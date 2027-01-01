# Backward cuts with a delayed reward

[Issue #852](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/852)
adds one budgeted CPU assertion to the [window contract](recurrent-reward-windows.md).
The [literal fixture](../tests/test_reward_graph_cuts.py) exercises the existing
[recurrent forward pass](../src/adapters/torch_recurrent_learner.py) and
[whole-episode loss](../src/adapters/torch_recurrent_reward.py).

## What a cut changes

A scalar input of 1 followed by four zeros drives one tanh unit starting at zero.
The input weight is 0.5, the recurrent weight is 0.75 and the bias is 0.125.
The logits are half the activation and its negative. All actions select class
zero. Only the last row has reward +1. At discount 0.5 this gives each of the
five log probabilities the same weight of 1/16 in the negative sum.

The test compares two copies of those literal parameters. One carries the
entire graph. The other carries the exact numeric hidden state and detaches
it before zero-based rows 2 and 4. Both use one complete episode objective.
The window verifier checks the two declarations against the observed states.
Its final update flag marks where a single update would be legal. The test
only requests derivatives with `autograd.grad`.

There are two different ways that the last reward can matter to the first
input. It contributes to the coefficient on the **first score**, which
retains its local derivative under either plan. The **last score** can also
depend on the first input through the recurrent state. The test isolates this
second route by differentiating the last weighted score separately.

## Independent check

For each row t, let h be the activation after that input and p its sigmoid.
The derivative of the weighted negative log probability with respect to h
is `(p - 1) / 16`. To inspect the last score alone, use zero for the first
four direct derivatives. Starting from the end, add the derivative carried
from the future, then multiply by `1 - h²`. Call this value d.

- The input derivative is `0.5 d`. The input and recurrent weight derivatives
  accumulate `input × d` and `previous activation × d`. The hidden bias
  accumulates d.
- Pass `0.75 d` to the preceding row unless this row starts a detached window.
  The same previous activation still multiplies d in the local recurrent weight
  derivative. Zeroing the forward state would change this term.
- The output weights accumulate the opposite signed class derivatives times
  h. The output biases accumulate the same signed class derivatives directly.

The scalar calculation uses Python math, separately from the CPU float32 graph.
The existing reward implementation must also reproduce the intact loss and
both input and parameter derivatives. Numeric checks use absolute tolerance
2e-6 and relative tolerance 2e-5. Equality of forward values between schedules
and exact zeros in the cut tail's earlier four input derivatives are stricter.
The predeclared nonzero controls use magnitude above 1e-5.

## Scope and execution

The case is marked `prospective_native`. Routine pytest excludes it. The
[declared protocol](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/852#issuecomment-8276963444)
and [pinned command](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/852#issuecomment-8276995298)
govern its single allowed attempt. A test report covers only the isolated
CPU fixture at those pins. The [first admission request](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/852#issuecomment-8277177990)
expired in the host queue before pytest launched. Native qualification remains
open at handoff. No parameters are updated. A learning comparison
would require a separate protocol covering behavior provenance, data access,
initial conditions, backward cost, optimizer clocks and task-level retention.
The [prior retention loss](reports/recurrent-context-stream-20261025.md) and
[failed replay export](reports/balanced-recurrent-replay-20261025.md) stand.
