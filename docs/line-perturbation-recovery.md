# Can a controller recover from one reversed action?

The [paired line check](../src/core/line_perturbation_recovery.py) starts at
the center of [LineNavigation](../src/core/line_navigation.py). A clean run
and an interrupted run receive the same one-shot direction cue followed by
four or six quiet ticks. At the first decision both directions are legal.
The interrupted run executes the opposite of the preferred action once.
All subsequent motion comes from ordinary simulator steps and its legal-action
rule. The controller sees the **actual displacement** after the reversal.

## Compare two invented policies

Each invocation takes a no-argument factory. Each new callable receives one
triple per tick and returns a native integer, 0 for left or 1 for right. The
first triple is `(0.0, ±1.0, 0.0)`. The next four or six are all zero. Only
the last of those quiet commands is applied. Later triples contain normalized
position, zero and the change in normalized position. The private endpoint,
branch label, action override and score stay with the evaluator.

```python
from src.core.line_perturbation_recovery import compare_line_recovery


def remember():
    direction = 0

    def act(observation):
        nonlocal direction
        if observation[1]:
            direction = int(observation[1] > 0)
        return direction

    return act


def memoryless():
    return lambda observation: int(observation[0] >= 0)


paired = compare_line_recovery(remember)
control = compare_line_recovery(memoryless)
for candidate, baseline in zip(paired, control, strict=True):
    print(candidate.goal, candidate.delay, candidate.outcome, baseline.outcome)
```

The memoryless rule walks away from center and breaks ties to the right.
Its left-goal clean episode fails even though flipping the first action
helps it reach the goal. That accidental rescue illustrates why a disturbed
success alone cannot demonstrate recovery.

## Read the gate

Inspect all four endpoint and delay combinations. Each case includes the
consumed public observations, preferred and executed commands, boundary
fallbacks, resulting positions, rewards and terminal flags in both branches.
The first applicable outcome wins.

| Outcome | Condition |
| --- | --- |
| `clean_failure` | Clean episode fails to reach the goal within six actions. |
| `wrong_initial_action` | The initial command points away from the goal, so reversal helps. |
| `action_limit` | The interrupted episode misses the goal within six actions. |
| `late_correction` | The first decision after reversal fails to voluntarily return toward center. |
| `excess_steps` | The interrupted episode takes more than two additional actions. |
| `recovered` | Both reach the endpoint with the initial intent, prompt correction and cost requirements met. |

The two-step allowance is the shortest detour from center. A reversal moves
one cell the wrong way and the agent must travel back across that cell.
The gate measures **extra steps relative to clean behavior**. A slow clean
trajectory can therefore have a smaller difference. Inspect the raw lengths
too. A terminal sixth step counts as success. If either branch fails,
`extra_steps` is absent (`None`).

The verifier resets by requesting fresh independent callables and repeats
the two branches in reverse order. Divergent first intent or visible replay
drift invalidates the comparison. The factory is trusted to supply the same
initial policy without shared state or outside inputs. The check compares
public trajectories and actions, with no private-state inspection. It caps
each four-case matrix at 16 episodes and 96 moves.

For a recurrent controller, the [H8 policy adapter](line-recovery-policy.md)
resets the circuit for each branch and keeps one frozen motor readout.
Its scripted checks cover the interface only. Comparing recovery across
circuits requires a fresh baseline and separate approval.

Run the [synthetic fixtures](../tests/test_line_perturbation_recovery.py) with
`python -B -m pytest -q -p no:cacheprovider tests/test_line_perturbation_recovery.py`.
The [existing sensorimotor comparison](sensorimotor-evidence.md) uses different
starts and fitted heads. Its scores cannot be assigned to this intervention.
The [matched delay control](line-circuit-delay-control.md) addresses transmission
age separately. [R9.8](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28)
still needs circuit comparisons, recurring environments, transfer and replay
at scale. This five-position simulator supplies no whole-organism evidence.
