# One recurrent reward update with a shorter gradient horizon

The [detached-window adapter](../src/adapters/torch_recurrent_truncated_reward.py)
gives [R9.4](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28) an explicit
truncated backpropagation through time (TBPTT) control. It keeps the numeric
hidden state across cuts, attributes delayed rewards to the original scores
and stages one update per episode. The existing
[full reward method](recurrent-reward-learning.md) still trains through the
whole episode. Its dispatch, snapshot format and optimizer settings stay
intact. No runner selects the new function automatically.

For retained TRAIN labels, see [demonstration replay](truncated-demonstration-replay.md).
It fits the recorded actions by mean cross-entropy and charges replay rows.
The reward update here weights on-policy action scores by discounted returns.
The two paths share a window routine. A retained demonstration grants no
authority to replay a stale reward packet.

## Opt in on one owned packet

For a caller that already has admission, an exclusively owned candidate,
an on-policy TRAIN packet and its complete pre-collection snapshot, the
call shape is

```python
from src.adapters.torch_recurrent_truncated_reward import train_truncated_reward_episode

diagnostic = train_truncated_reward_episode(
    candidate, packet, behavior_state, unroll=2, discount=0.5
)
```

The example illustrates arguments only. Choose the span and discount
before work. Supply `unroll` as an exact Python integer from 1 through 16.
Booleans, floats and omitted spans are invalid. A span at least as long
as the episode takes the original whole-episode loss path. A span of one
cuts every link between consecutive hidden states. The caller must record
the requested span, actual window lengths, discount, packet identity and
policy version separately. Even an uncut opt-in call has a distinct
diagnostic definition so it cannot silently enter baseline accounting.

| Behavior law | Diagnostic definition |
| --- | --- |
| Raw | `torch_recurrent_truncated_reward_logprob_sum_v1` |
| Conditioned on declared support | `torch_recurrent_legal_truncated_reward_logprob_sum_v1` |

Use an exact [native learner](../src/adapters/torch_recurrent_learner.py).
The adapter owns and revalidates a complete [raw packet](../src/core/policy_gradient_episode.py)
or its [legal wrapper](../src/core/legal_policy_gradient.py). It checks the
TRAIN role, policy dimensions, episode bound and discount before staging.
The behavior snapshot must match the live policy, parameter tensors,
gradients, SGD options and momentum, update count and training-row count.
The caller owns admission, consent, causal release, source provenance,
physical legality and all external budgets. Passing the numerical checks
cannot prove any of these. Serialize owner access through the whole call.
A concurrent restore or another writer violates this ownership contract.

## Which paths change

Let T be the number of rows and k the requested span. Split the score
indices into consecutive slices of at most k. Zero the initial state once.
For a later slice, pass the preceding slice’s final hidden value through
`detach()`. The [same forward function](../src/adapters/torch_recurrent_learner.py)
reads each row once with the same staged parameters. Nothing writes to the
shared storage of the carried state. The final short slice contributes all
its own scores. The next episode starts from zero.

Concatenate the attached score rows in order. Compute the coefficients
once with the original whole-episode `policy_gradient_weights`. At step t,
the coefficient is the sum of `discount**j * reward[j]` over all j from t
through T−1, using the existing discounted-return arithmetic. A boundary
cuts the derivative of later scores through the earlier hidden state.
An early action can still receive a weight from a later reward. For
example, the [five-row declaration](recurrent-reward-windows.md) at
discount 1/2 and span two has lengths 2, 2, 1. The final unit reward
contributes 1/16 to every score. The cuts precede rows 2 and 4. They do
not end the episode or renew its discount.

Why this implementation: the [original loss](../src/adapters/torch_recurrent_reward.py)
owns its full zero-reset forward pass. Scoring each slice through it would
erase memory. The truncated path instead applies the same behavior tests
and objective to the concatenated logits. Keep these checks synchronized
when the baseline changes.

1. Check finite logits and probabilities against the recorded raw behavior
   law at absolute tolerance 1e−6 and zero relative tolerance.
2. With legal support, also check the publicly conditioned distribution,
   positive selected probability and finite native masked softmax against
   the recorded conditional law. The packet requires zero mass outside
   support. A disagreement after masking refuses the update.
3. Sum the negative weighted selected log probabilities. Preserve the
   original ending without bootstrapping. There is no window mean, baseline
   or intermediate parameter change. Validate the finite diagnostic, clear
   staged gradients once, backpropagate once and step staged SGD once.
4. Validate the resulting full snapshot before replacing the learner’s
   payload. On success charge one completed update and T training examples.
   A zero loss can still move parameters through momentum. No live change
   is published if an earlier operation raises, even after a staged step.

## What to charge and what remains open

There are `ceil(T / k)` forward windows and one fewer hidden cuts.
The [accounting control](recurrent-reward-windows.md) counts potential
state-to-score pairs as the sum of `n(n + 1) / 2` for window lengths n.
In the five-row example the count falls from 15 to 7. It measures graph
reachability. It does not measure backward operations, latency, memory
or energy. This implementation keeps all score graphs until one backward.
Its retained activations can still grow with T, capped at 16 rows.
Include the concatenation, masks, parameter copies, snapshot validation,
optimizer and gradient storage in any resource plan.

The diagnostic reports the loss. It provides no work log. A future runner
must charge before dispatch, distinguish attempted from returned rows,
forward and backward calls, detachments, captures, staged steps and actual
publications, and retain failed or unobserved prefixes. Withholding a live
commit does not refund paid work. Never reset clocks or authorize a retry
from the diagnostic. Reserve bounded failure reporting and cleanup before
starting.

The [prior CPU derivative check](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/28b0e72e/docs/recurrent-graph-cuts.md#result-on-the-five-row-packet)
covered a literal no-update graph. It spent its single allowance.
The inert controls in `tests/test_truncated_reward_adapter.py` check call order
and refusal paths on invented ports. They cannot establish numerical
equivalence, derivative correctness or optimizer continuation. A fresh,
separately approved numerical check must compare full-span identity and
actual truncated gradients, momentum, parameters, clocks and late refusal
against independent expectations before a task comparison.

A paired first update can use independent owners of one exact original
state only with explicit TRAIN authority for each charge. Once policies
or clocks diverge, each arm needs its own current on-policy collection.
The [rehearsal contract](recurrent-episode-replay.md) for demonstrations
does not license stale reward replay. Equal update counts and score rows
do not establish equal sampling, learning or computation.

The [old-context loss](reports/recurrent-context-stream-20261025.md),
[lost replay export](reports/balanced-recurrent-replay-20261025.md),
[spent joint reward comparison](reports/joint-recurrent-reward-native-20261031.md)
and [first-direction result](partition-cue-readout.md) stand. This control
adds no eligibility rule, slow memory, training authorization, evidence of
delayed learning or retention, or measured comparison. The broader R9.4
criteria remain open.
