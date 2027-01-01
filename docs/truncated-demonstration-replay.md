# One retained demonstration with bounded recurrent credit

[Issue #965](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/965)
adds an [opt-in replay operation](../src/adapters/torch_recurrent_demo_replay.py)
for [R9.4](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28).
It fits the recorded action at every input in one complete TRAIN demonstration.
The scores see all preceding observations in that episode. An explicit span
limits how far each score can differentiate through the recurrent state.

## What crosses the replay boundary

The caller selects one previously released TRAIN demonstration. Keep its
original identity, context, geometry and independent complete TRAIN witness.
Pass the retained float64 row and zero dummy target from the existing
[episode codec](../src/core/demonstration_episode.py) before conversion into
anonymous training arrays. The call shape for a separately admitted owner is

```python
from src.adapters.torch_recurrent_demo_replay import train_truncated_replay_episode

diagnostic = train_truncated_replay_episode(
    candidate,
    encoded,
    dummy,
    schema,
    expected=original_train_episode,
    expected_episode_id=selected_id,
    expected_context=selected_context,
    unroll=declared_span,
    replay_budget=original_replay_session,
)
```

Use an exclusively owned, exact [native recurrent learner](../src/adapters/torch_recurrent_learner.py).
A fork can serve as the candidate. An outer caller still owns consolidation
and its receipt. Pass the existing [replay budget session](../src/app/toy_execution_budget.py)
with a finite example ceiling. Reserve the additional cost of keeping an
independent witness, two codec checks, states, copies and diagnostics up front.

The codec reconstructs the role as `train`. Merely decoding a valid row would
accept a relabeled source or a different packet with the same ID. The adapter
revalidates the original record, requires its TRAIN role, exact native text
ID and context, and compares every decoded transition with the witness.
Geometry includes row count, observation width and action count. Only after
these checks can it inspect learner geometry. Inputs and the learner must
remain exclusively owned and quiescent throughout the call. Equality checks
can catch drift but cannot prove that the caller had release authority or
that its witness was independently retained.

There is no implicit registration. [StreamRehearsal](../src/app/stream_rehearsal.py)
already charges selected examples before generic batch dispatch. Calling this
operation there after that charge would debit the rows twice. A future explicit
stream integration would need to pass the typed selection while authority
is still present, keep one debit and retain its event and failure ledger.
The [existing complete-episode route](recurrent-episode-replay.md) keeps its
original controller, learner and full-horizon mean loss.

## Credit, objective and state

Choose a native integer span from 1 to 16 and one episode of T rows within
the bound policy. Each call initializes one all-zero CPU hidden vector.
For a covering span, use the existing full-episode forward. Otherwise the
[window routine](../src/adapters/torch_recurrent_truncated_reward.py)
carries the prior last numeric hidden vector into each consecutive window
and detaches it at entry. Never carry the last vector to the next episode,
including an immediate replay of the same ID. The learner retains parameters,
gradients, SGD momentum and clocks across successful updates.

Compute one categorical cross-entropy mean on the ordered T logits and T
demonstrated integer actions. A three-step packet with span two has windows
of two and one rows. Each row contributes one third, including the last row.
Averaging window means would give that last action half the weight. The
recorded rewards and next observations participate in witness checks only.
The [on-policy reward update](truncated-reward-adapter.md) still requires
the complete matching behavior snapshot. Replay authority here extends
only to the supplied supervised TRAIN labels.

For every successful call there are T charged replay rows, `ceil(T / unroll)`
forward windows and one fewer internal cuts. Count one gradient clear, one
loss, one backward call, one staged SGD step, one validated publication,
one additional completed native update and T additional training examples.
The diagnostic ID is `torch_recurrent_demo_replay_truncated_ce_mean_v1` even
for a covering span. It identifies the definition and the finite pre-update
mean. Preserve span, packet identity and counters externally with the charge.

## Check the scalar prediction for one demonstration

The [three-row reference](../tests/truncated_demo_oracle.py) in
[issue #1130](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/1130)
uses the [reward fixture](../tests/truncated_reward_oracle.py) for its seven
starting parameters, prior velocity, inputs (1/2, −1/4, 3/4) and actions
(0, 1, 0). Here each demonstrated action has weight **1/3**. Do not copy
the reward objective or its discount.

The scalar `demo_oracle(span)` accepts only the built-in integers 1, 2 and 3.
Start with `h = 0`. For each input `x`, set `h = tanh(wi*x + wr*h + bh)`
and score both actions from that state. Compare the three post-row states,
both probabilities per row and the pre-update mean negative log probability
of the recorded actions. These values and all four output gradients should
agree across spans. Only the credit path changes.

| Span | Window lengths | Rows starting with detached history (zero-based) |
| --- | --- | --- |
| 1 | 1, 1, 1 | 1 and 2 |
| 2 | 2, 1 | 2 |
| 3 | 3 | None |

The reverse pass drops the gradient coming from a later window. The local
recurrent-weight derivative still uses the previous hidden value. In the
[independent difference check](../tests/test_truncated_demo_derivatives.py),
hold each incoming boundary value at its unperturbed value for **both**
signs of a single-cell perturbation of size `2**-17`. Recomputing that state
from a changed prefix would restore the credit path the cut removed.
The absolute tolerances are `1e-9` for derivatives and `1e-14` for hidden
states and loss, with zero relative tolerance.

Read `gradients`, `velocity` and updated `parameters` in order
`wi, wr, bh, wo0, wo1, bo0, bo1`. For each cell, add half the prior velocity
to the gradient and subtract one eighth of that new velocity from the
starting parameter. The [reduction checks](../tests/test_truncated_demo_reduction.py)
distinguish the three-row mean from dropping the tail or averaging window
means equally.

The proposed 12 cases allow six valid reference calls across the two modules.
Each call visits three rows forward and three in reverse. The derivative
check adds 45 independent three-row passes, three to record boundary values
and 42 for the 21 central differences. Eight invalid spans must stop before
arithmetic.

The scalar comparison grants no native execution. It cannot establish
adapter parity, publication, memory savings or learning. The
[failed exit check](truncated-reward-momentum.md) remains spent.

## Refusal and cost

An invalid selection, span or learner geometry cannot consume a replay row.
An exhausted allowance uses the original session's stop path. The operation
checks the existing wall and memory boundary, then charges all T rows once
before the first native snapshot. A charge stays spent through every later
failure. Budget admission and debit exceptions propagate directly. Inspect the
original session and progress record for any partial charge and stop.

The optimizer and tensors are staged on independent storage. Check the
cumulative paid examples and remaining allowance immediately after debit and
again after the final budget check. The latter alone clamps overspend to zero.
After validating the candidate, check the budget boundary, revalidate the input,
and compare a second snapshot with the complete original learned state.
Check time, memory and the debit again to include that work. Require the
same payload owner and policy. Only then replace the live payload in one
assignment. A concurrent external write is an ownership violation. Refusal
preserves its evidence rather than restoring over another writer.

After a returned debit, an ordinary staging or recheck error raises
`TrainingUpdateFailed` with the original cause and an owned `.work` prefix.
The record separates attempts from returns for snapshot, restore, forward,
loss, backward, step, capture and owner recheck. A completed physical step
can coexist with `published=False`. The forward stage covers the complete
window helper. Planned window and cut counts bound the work. If it raises,
the precise interior prefix is unknown. No charge is refundable, and no
exception authorizes another attempt. The helper retains the scored graphs
until the single backward pass, so the cut count cannot establish a memory
saving or equal runtime.

## Evidence boundary

The separate inert controls in `tests/test_truncated_demo_replay.py` use
invented wires and scripted ports. They target admission, sequence order,
mean reduction and failure accounting. Any invocation needs its own explicit
admission. The adapter establishes a proposed software interface only.
[The lost paired export](reports/balanced-recurrent-replay-20261025.md),
[old-context loss](reports/recurrent-context-stream-20261025.md) and all
prior attempts stand. Numerical agreement, old-task retention, delayed-cue
or delayed-reward acquisition, slow-memory integration, measured comparison
and scientific qualification still need separate evidence.
