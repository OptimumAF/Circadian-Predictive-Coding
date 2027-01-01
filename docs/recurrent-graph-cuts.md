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
expired in the host queue before pytest launched. The
[second admission request](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/852#issuecomment-8277822575)
used the same fixture and guard, allowing more queue time. That child ran once
and passed. The allowance is spent.

## Result on the five-row packet

At revision `7558420e`, both schedules and the original implementation gave
loss **0.1513646543**. The cuts preserved all forward values. They reduced
reachable state and score pairs from 15 to 7 while retaining the four
cross-cut reward contributions. For the last score alone the first input
derivative changed from −0.00107271 to exactly zero. All four earlier
derivatives vanished after the cuts. The last stayed at −0.01013406.
For the whole objective the first input still contributed (−0.01254523
with cuts). The recurrent weight derivative changed from −0.06436852 to
−0.04313330. The output head derivatives matched.

Windows Python 3.14.7 with Torch 2.14.0+cpu ran float32 on one Torch thread
under an 8 GiB DevGuard reservation. Eleven forward calls covered 15 rows,
with five gradient calls and zero optimizer steps. Pytest reported one pass
in 1.98 s. The child exited 0 in 2.660415 s against 45 s, with a peak working
set of 230,940,672 bytes. The guard and log retained 4,867 bytes against
4 MiB. Peak temporary storage was not sampled. The 3,360-byte log has SHA-256
`fa57992a2e8ab7170943f7a836fc3eacfe455f56ac2133d1e20d1ddd904ef863`.

No parameters were updated. A learning comparison
would require a separate protocol covering behavior provenance, data access,
initial conditions, backward cost, optimizer clocks and task-level retention.
The [prior retention loss](reports/recurrent-context-stream-20261025.md) and
[failed replay export](reports/balanced-recurrent-replay-20261025.md) stand.
