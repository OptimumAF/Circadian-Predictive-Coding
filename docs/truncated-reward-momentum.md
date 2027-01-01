# One recurrent update with stored momentum

**The single Windows attempt failed its exit checks.** At `64da39d5`,
the [supervised run](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/946#issuecomment-8278582023)
recorded a passing setup, call and teardown. The worker reported four
paid steps, three publications and one late refusal. The supervisor
encountered Windows error 5, marked the console capture incomplete and
could not establish the interpreter's exit code. It exited with code 125.
The attempt is spent. The printed assertions cannot qualify the update.

## Original proposal

[Issue #932](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/932)
proposes a [CPU software check](../tests/test_truncated_reward_momentum.py).
This draft grants **zero executions**, including collection. The prior
[five-row derivative check](recurrent-graph-cuts.md) spent its allowance
without an optimizer. Here the question is whether the
[opt-in adapter](truncated-reward-adapter.md) updates every cell correctly
when the gradient horizon changes.

## Literal fixture

Use one invented three-transition train packet. Inputs are 1/2, −1/4, 3/4,
followed by terminal observation zero. Actions are 0, 1, 0. Only the last
transition pays 1/2. Discount 1/2 gives every selected log probability an
absolute weight of 1/8. Minimize the negative weighted sum. Both actions
are available at every row. The hidden state starts at zero.

Each arm gets a fresh one-input, one-hidden, two-output CPU float32 learner,
seed 28, episode limit three. Overwrite its cold state with a literal
checkpoint at one update and three examples. In order of input weight,
recurrent weight, hidden bias, two output weights and two output biases, use

- parameters (1/2, 1/2, 1/8, 1/2, −1/2, 1/32, −1/32)
- old gradients (1, −2, 3, 4, −4, 5, −5) divided by 32
- momentum buffers equal to that integer vector divided by 64.

The [scalar oracle](../tests/truncated_reward_oracle.py) uses tanh and
binary logit differences. The intact pass supplies behavior probabilities.
Both passes compute all three scores. Before zero-based row two the cut
pass resets only the hidden sensitivities. Why this matters — the previous
hidden value still multiplies the recurrent weight in the local derivative.
Clear the old gradients. For each cell the new velocity is the derivative
plus half the old buffer. Subtract one eighth of this velocity from the
original parameter.

## Fixed order and decision

| Arm | Entry | Forward lengths | Required result |
| --- | --- | --- | --- |
| legacy | Original reward method | 3 | Publish intact update |
| cover | Opt-in span 3 | 3 | Match legacy exactly with opt-in diagnostic ID |
| cut | Opt-in span 2 | 2, 1 | Publish detached update |
| fault | Opt-in span 2 | 2, 1 | Refuse after real staged validation returns |

Require bitwise equal float32 logits across arms. Check zero initial hidden
input, exact numerical carry and no autograd history on the incoming tail.
Each native behavior check must accept the oracle distribution at the
existing absolute tolerance of 1e−6. The three returned losses must agree
bitwise. Compare each successful loss and every staged gradient, velocity
and updated parameter to the appropriate scalar prediction. Require finite
values and `math.isclose(abs_tol=2e-6, rel_tol=2e-5)`, which uses the larger
of the two tolerance terms. The recurrent weight gradient must change by
more than 1e−5 in both implementations. Require agreement within tolerance
for the four output gradients.

Compare version, policy, optimizer options and order, clocks and every
float32 cell for exact checkpoint matches. Require the restored snapshot
and the behavior argument after the call to match the input checkpoint.
Success must publish the validated state at two updates and six examples.
The injected exception fires after the fourth optimizer step and successful
staged capture, before assignment to the live learner. Require that stage
to match the published cut result exactly and the original payload object
and complete live snapshot to survive at one update and three examples.

## Work ceilings

One prospective attempt covers the entire node. Success requires exactly
these counts. A failure spends its attempted prefix including the failed
call. Each arm has its own allowance.

| Work | Whole node |
| --- | ---: |
| Scalar calls, intact then detached | 2 |
| Literal packet, distinct rows | 1, 3 |
| Learner constructors and local generators | 4 each |
| Normal draws, normal cells, cold zero blocks | 12, 16, 8 |
| Explicit checkpoint tensor blocks and cells | 60, 84 |
| Public restores, internal restores, SGD constructors | 4, 8, 12 |
| External reads and internal live reads | 12, 4 |
| Real captures and complete snapshot validations | 24, 32 |
| Requests, coefficient vectors, behavior checks | 4 each |
| Full losses, windowed helpers, joined losses | 2 each |
| Forward calls, score rows, interior carry cuts | 6, 12, 2 |
| Gradient clears, backward calls, physical SGD steps | 4 each |
| Published updates and late refusals | 3, 1 |

Each owner pays for a cold capture, four reads (cold, restored, adapter
live and terminal), and a staged capture. Each capture validates once.
Public restore and behavior admission add two validations per owner.
Cold construction and the two restores each create one optimizer.
The ledger reserves three random blocks and two zero blocks per
constructor before entry using the pinned source and geometry. It prints
cumulative counts before entering each observed operation. Optimizer and
backward observers wrap only staged instances. Preserve partial evidence
on the first discrepancy, exception, skip, missing record or cap breach.

## Admission boundary

The sole candidate is
`tests/test_truncated_reward_momentum.py::test_single_update_momentum`
under the existing `prospective_native` marker. Ordinary selection excludes
it. Before any invocation, require affirmative lead authorization and a
new prospective freeze on one clean integrated commit. Pin exact bytes
of the node, oracle, conftest, marker settings, owner, both reward modules,
packet helpers, dependencies, CPU environment and watchdog. Verify the
original learner and full reward against #852 and the cut adapter against
#923. Use default pytest sibling imports. The child-only admission flag
guards against accidental use. Authority must come from the external record.

Require one synchronous DevGuard admission of 8 GiB, a fresh exclusive
retained destination on D: and a separately reviewed watchdog. Allow one
CPU child interpreter with one-thread settings, 45 seconds of child wall
time, 768 MiB sampled child working set and 4 MiB retained evidence.
Sampling may miss transient peaks. Require exactly one selected and passed
node, active assertions, unbuffered counters, final receipt and clean
host and child exits. Any drift, missing dependency, interruption or
failure ends the attempt without retry.

A pass would show agreement for one raw-action update and one late fault.
The cut windows retain score graphs until the single backward pass.
Memory savings, timing parity, learning, retention, legal-action outcomes
and scientific eligibility all require additional evidence under
[R9.4](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28).
