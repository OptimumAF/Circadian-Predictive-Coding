# Which end of a recurrent connection sets its sign?

In this [functional circuit](sensorimotor-reference.md), a row of the recurrent
matrix lists the effects of one previous state value on all destinations.
[SignCircuit](../src/adapters/line_circuit_signs.py) keeps the original wiring
and changes where its positive and negative signs come from. This gives
[R9.3](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/805)
a matched software control for outgoing sign consistency.

## The three fixed cases

Let `A` be the [structured ring](../src/adapters/line_sensorimotor.py#L97-L124)
with eight self-links of weight 0.72 and eight forward links of weight 0.12.
Source `i` projects to itself and to `(i + 1) mod 8`. Let `S` be diagonal with
entries `(+1, −1, +1, −1, +1, −1, +1, −1)` in zero-based unit order.
The input state multiplies the matrix on the left.

| Placement | Matrix | Self-link from i | Forward link from i |
| --- | --- | ---: | ---: |
| `positive` | A | +0.72 | +0.12 |
| `source` | SA | 0.72 × sᵢ | 0.12 × sᵢ |
| `destination` | AS | 0.72 × sᵢ | −0.12 × sᵢ |

The source case gives each integrator two outgoing links of the same sign.
The destination case gives each integrator one outgoing link of each sign
and makes the two inputs at each destination agree in sign. The diagonal
stays identical between those two cases. All eight forward links flip,
including the link from unit seven to zero. Both signed cases have four links
of each sign at each magnitude. The positive case reproduces the original
structured recurrence with the original sensory and command maps.

The paired comparison holds degree, edge locations, absolute weights, row
and column L1 norms, sensory wiring, command map, update rate and reset fixed.
It also changes incoming sign consistency when outgoing consistency changes.
The two signed matrices are related by the change of coordinates
`S (SA) S = AS`, because `S² = I`. The corresponding isolated recurrent
updates agree under a sign flip of the state coordinates since tanh is odd.
The external input and command maps stay fixed. Consequently, a future task
difference could reflect alignment with those maps. The pair alone cannot
establish a general advantage for one outgoing sign per unit.

## Why activity stays bounded

Each observation is a finite three-scalar tuple. State is a finite float64
vector of length eight in [−1, 1]. Reset returns independent zeros.
The [fixed transition](../src/adapters/line_sensorimotor.py#L119-L124)
computes `h' = tanh(tanh(x) @ sensory + h @ recurrent)` followed by
`command = tanh(h' @ command_map)`. Both outputs stay in [−1, 1]. Even at
the largest finite float64 observation the sensory tanh runs before any
matrix multiplication. Each column's absolute recurrent sum is 0.84 in all
three cases, and each column of the sensory map has absolute sum at most 1.
This bounds the magnitude of each integration input by 1.84.

For two old states with the same observation, each difference at a destination
is at most `(0.72 + 0.12) × max(abs(h₁ − h₂))` before tanh. Its derivative
is at most one in magnitude. The new maximum difference is therefore at most
0.84 times the previous maximum difference in exact arithmetic. The software
checks allow 1e-12 for rounding. This is a bound for a shared input sequence.
Once two controllers choose different actions, their observations can differ
and the bound no longer compares their trajectories.

A positive recurrent coefficient means that increasing the corresponding
source value can only increase or leave unchanged the next destination value
with all other inputs fixed. A negative coefficient reverses that relationship.
The source signal can itself be negative. Only the two recurrent links from
each unit share a sign in the source case. The command pathway still has its
original weights. These are hand-specified numerical choices inspired by
outgoing polarity. They carry no measured cell identities, transmitter labels,
biophysical time constants or observed excitatory/inhibitory populations.

## Use and verify the interface

```python
from src.adapters.line_circuit_signs import SignCircuit

circuit = SignCircuit("source")
prior = circuit.reset()
state, intent = circuit.advance((0.25, -0.75, 0.1), prior)
```

The [shared Circuit interface](../src/adapters/line_sensorimotor.py#L64-L94)
also accepts the five float64 coefficients of a readout via `receipt(weights)`.
The receipt includes the placement, the full signed matrix indexed by source
then destination, and negative edge count. Array storage covers the dense
sensory, recurrent, command and readout payloads. Each read returns detached
lists. The adapter owns its fixed wiring and keeps caller state unchanged.

```powershell
python -B -m pytest -q -p no:cacheprovider tests/test_line_circuit_signs.py
```

The [software controls](../tests/test_line_circuit_signs.py) check the signed
links, one-step component algebra, exact positive reference, bounded updates
and invalid inputs. They use synthetic values and leave the retained task
outcomes intact. The [earlier rate comparison](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/570#issuecomment-7396571076)
found stronger isolated cue contrast for slow cue units without improving
closed-loop success at delays 12 and 16. That observation motivates keeping
cue diagnostics and achieved goals separate in any future protocol.

Behavior under sign constraints still needs its own fixed, authorized
comparison with the same task roles, training budget, motor fitting procedure,
activity checks and adverse-result policy across cases. The original update
rates are preserved here. Adaptive homeostasis, delayed links and the broader
[R9 behavior criteria](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28)
remain open.
