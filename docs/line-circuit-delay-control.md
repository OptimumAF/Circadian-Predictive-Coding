# Which register feeds the next unit?

[MatchedDelayCircuit](../src/adapters/line_circuit_delay_control.py) changes
one input to the [H8 transition](../src/adapters/line_circuit_delay.py).
Both arms carry the same two rows, copy the same history and execute the same
split recurrence. Only the eight forward links can see a different row.

The [original delay control](line-circuit-delay.md) uses 64 bytes of state for
zero extra ticks and 128 for one extra tick. Zero delegates to the dense
structured transition. That comparison changes allocation and floating-point
evaluation order along with the delay. This pair removes those two differences.

## Compare a literal sequence

Use one through eight three-scalar tuples. Both arms reset to zero before
reading the same inputs in the same order. The pair reader validates the entire
sequence before advancing either arm. Each tick returns both 16-value registers
and both four-value commands as detached tuples, in input order.

```python
from src.adapters.line_circuit_delay_control import compare_delay_taps

quiet = (0.0, 0.0, 0.0)
pulse = (0.25, -0.5, 0.75)
ticks = compare_delay_taps((quiet, pulse, quiet))
assert len(ticks) == 3
assert ticks[1].shadow == ticks[1].lagged
```

For explicit state injection or branching, use the original
[Circuit interface](../src/adapters/line_sensorimotor.py#L64-L67).
Construct `MatchedDelayCircuit(1)` for the shadow or `MatchedDelayCircuit(2)`
for the lagged arm. The integer is the age of the forward source in ticks.
Pass a separate register to each branch. Each successful advance returns
a fresh register and commands. Even the shadow validates its entire history.

## One intervention

Before tick t the two rows hold H[t-1] and H[t-2]. For either arm let A
denote its forward age and i the preceding ring unit, wrapping seven to zero.
With sensory drive s from the common observation, destination j computes

```text
h[t,j] = tanh(s[t,j] + 0.72 * h[t-1,j] + 0.12 * h[t-A,i])
```

The original split kernel always takes its self-links and its history copy
from the first row. The shadow packs the latest row twice into that kernel.
The lagged arm packs latest then older. The kernel shifts the same latest row
in either case and computes commands from the newly integrated row. Identical
entering rows therefore give identical outputs. A change confined to the
older row can affect only the lagged arm. The shadow matches the original
zero-extra-tick mathematics within floating-point tolerance.

| Logical payload per arm | Shadow | Lagged |
| --- | ---: | ---: |
| Active recurrent links at ages 1 and 2 | 16 and 0 | 8 and 8 |
| Register of two rows | 128 B | 128 B |
| Old row copied into next register per tick | 64 B | 64 B |
| Temporary packed kernel input per tick | 128 B | 128 B |
| Dense coefficients including five caller readout values | 1000 B | 1000 B |

The receipt counts logical arrays. It excludes temporary arithmetic, returned
trace objects, allocator overhead and physical transfers. Packing the latest
row twice can reuse cache lines. Matched logical byte counts imply neither
equal runtime nor equal peak memory. The older row is usable recurrent memory
only in the lagged arm. Capacity for storage is matched while effective
memory and startup sensitivity can still differ.

## Stability and scope

Sensory tanh contributes at most one in magnitude, so the absolute drive is
bounded by 1.84. The register and commands stay in [-1, 1]. Under two common
observations **within the same arm**, let M be the largest initial component
difference across both rows. The first new row differs by at most 0.84 M.
The copied row can still differ by M. The second new row differs by at most
0.84 M, and its copied row now meets that bound too. This gives a two-tick
bound on both rows. It requires equal inputs through the interval. An actor
taking different actions can break this premise.

The [synthetic invariants](../tests/test_line_circuit_delay_control.py) check
the component equations at absolute and relative tolerance 1e-12, impulse
timing including wraparound, exact shift, refusal of corrupt state, reset
isolation, cost agreement and reference parity. Run them locally with

```powershell
python -B -m pytest -q -p no:cacheprovider tests/test_line_circuit_delay_control.py
```

The [earlier integration-rate comparison](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/570#issuecomment-7396571076)
found stronger cue contrast for slower cue units without improving success
at delays 12 and 16. Forward transmission age, passive cue withholding and
integration rate are distinct. Both matched arms keep positive signs and
unit gain. [Sign placement](line-circuit-signs.md) and
[activity feedback](line-circuit-homeostasis.md) remain separate controls.
These literal ticks have no measured biological time calibration.

[This software control](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/844)
provides no score or training result. A later task comparison requires its
own frozen observations, role and seed assignments, readout fitting budget,
metrics, failure handling and resource limits before measurement.
