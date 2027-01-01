# Delayed reward across recurrent credit windows

[Issue #837](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/837)
covers one software control for [R9.4](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28).
A backward cut should shorten the gradient horizon while preserving forward
memory and the original reward attributed to each action. The
[verifier](../src/core/recurrent_reward_windows.py) accepts two declarations
for the same complete TRAIN episode and returns immutable accounting.

## Reference and control

The [recurrent reward update](../src/adapters/torch_recurrent_reward.py)
starts from zero, checks the behavior law, scores the complete sequence and
performs one update. The [forward recurrence](../src/adapters/torch_recurrent_learner.py)
uses a tanh state. The [existing objective](recurrent-reward-learning.md)
sums the negative weighted action log probabilities across the whole episode.

Pass two `CreditPlan` values to `verify_recurrent_reward_windows` together
with the expected `release_id`, `hidden_width` (1–32) and `unroll` (1–16).
Each plan carries its own packet, discount, sum reduction and ordered tuple of
`CreditWindow` declarations.

- Both arms independently revalidate the [raw trajectory](../src/core/policy_gradient_episode.py)
  or [legally conditioned trajectory](../src/core/legal_policy_gradient.py).
  Require the same type, episode ID, context, actions, observations, rewards,
  behavior probabilities, ending, class count, discount and any raw probabilities
  and legal supports. A release ID is a caller-supplied cross-check.
- The reference has a single window covering all 1–16 score rows. The other
  starts at step zero and takes consecutive windows of the specified length,
  including a shorter final window when needed. An unroll at least as long
  as the episode gives the single-window identity control.
- Start every independent episode with `zero` and the all-zero vector.
  At each interior window entry declare `detach` and carry the exact previous
  numeric state, even if it happens to be zero. Each row declares a finite
  post-input state of native floats in [-1, 1]. The two arms must agree at
  every row, including rows inside windows.
- Compute `policy_gradient_weights` over the complete packet. Each coefficient
  must equal its original Python float result, including the outer discount.
  Preserve the recorded terminal, truncated or illegal-action ending under the
  original packet rules. No extra bootstrap value enters the comparison.
  Declare one update after the final row and sum every score exactly once.

## A reward beyond two cuts

The [scripted example](../tests/test_recurrent_reward_windows.py) uses five
rows with rewards (0, 0, 0, 0, 1) and discount 1/2. The final reward contributes
`(1/2)^4 = 1/16` to all five score coefficients. Ending the returns at each
cut would erase the first four coefficients. Restarting the outer discount in
the final window would give the last score a weight of 1.

| Declared quantity | Full | Unroll 2 |
| --- | --- | --- |
| Rows per window | 5 | 2, 2, 1 |
| Zero resets / scored rows / updates | 1 / 5 / 1 | 1 / 5 / 1 |
| Cuts before zero-based steps | None | 2, 4 |
| Potential state-to-score pairs | 15 | 7 |
| Earlier scores paired with nonzero rewards in later windows | 0 | 4 |

A window of length n permits `n(n+1)/2` pairs from post-input states to
same-window scores at or after that input. Count each earlier score and
later nonzero reward in different windows once when discount is positive,
even if several cuts intervene. This structural count ignores cancellation
and floating-point underflow. The coefficients still use the original
arithmetic. These counts expose different backward horizons despite equal
row and update counts.

## Evidence limits

The declarations cannot attest to on-policy provenance, physical legality,
parameter identity, actual hidden states, graph detachment, gradients or
optimizer execution. The result carries summary counts and coefficients.
It confers no replay rights. A native comparison would still need independent
source and behavior checks, graph and optimizer verification, and measured
backward work. The [episode replay controls](recurrent-episode-replay.md)
govern selection and reuse separately.

The [key/door reward case](reports/recurrent-rl-key-door-20261016.md)
recorded zero training reward. The [stream report](reports/recurrent-context-stream-20261025.md)
records B-red falling from 9/9 to 8/9 despite improving mean fit, and the
[replay comparison](reports/balanced-recurrent-replay-20261025.md) spent
320 updates and 2,880 rows before losing the detailed export. Those receipts
stand. Delayed-cue and delayed-reward acquisition, old-task retention and
a measured truncated-backpropagation comparison remain open.
