# Which motor values did each declaration identify?

[The paired declaration check](ncp-comparison-boundary.md) reconstructs
a signed switch and checks the common design. Its two fitted motor digests
start as claims. [The value check](../src/core/ncp_motor_binding.py)
can additionally compare each claim with the five supplied numbers in its
own arm. It works on synthetic inputs in memory and preserves the original
declaration reader.

## Use only the two motor fields

The [producer](../src/adapters/line_sensorimotor.py) appends one to the four
outputs, fits the score with a free bias and retains the resulting
`motor_weights` list. The [native adapter](../src/adapters/line_sensorimotor_ncp.py)
adds `fitted_motor_bytes`. Native dynamics use float32. The fitted head uses
float64, so its five values cost **40 bytes per arm** before any encoding or
report overhead.

For an invented pair, take the same keyword arguments as
`reconcile_ncp_pair` and add two explicit projections. Each must be a plain
dictionary with exactly those two fields.

```python
from src.core.ncp_motor_binding import bind_ncp_motors

binding = bind_ncp_motors(
    **pair_inputs,
    original_motor={"motor_weights": [1.0, -2.0, 0.5, -0.0, 0.25], "fitted_motor_bytes": 40},
    control_motor={"motor_weights": [-1.0, 0.0, 4.0, 0.25, -0.5], "fitted_motor_bytes": 40},
)
```

Here `pair_inputs` stands for the [invented plan and two declarations](../tests/test_ncp_motor_binding.py).
The helper reruns the declaration checks, including the planned switch,
before comparing values. Each arm supplies a list of exactly five finite
native Python floats and a native integer byte count. Integer coefficients,
booleans, array scalars and malformed shapes fail. The returned
`binding.original` and `binding.control` are detached tuples.

## Reproduce the value identity

This optional check uses one prospective encoding for
`NcpArmDeclaration.fitted_motor_sha256`. Earlier declarations have no
implied encoding. Keep their original identities intact.

1. Start with the ASCII bytes of `circadian/ncp/motor/v1` and one zero byte.
2. Append five little-endian IEEE 754 binary64 values without padding.
   Keep the four motor coefficients in the producer's output order, then
   the unpenalized bias. Preserve both signs of zero. Sorting the internal
   command indices in the topology builder cannot reorder the motor values.
3. Compute SHA-256 over the combined bytes and use lowercase hex. Compare
   against each predeclared arm in order. An identical readout in two
   separate fits is allowed. The prefix identifies the encoding and adds
   no bytes to the fitted array.

Changing a single coefficient, even one representable step, changes the
encoded input. A matching digest binds only the supplied values. If someone
changes both the numbers and the declaration, this check cannot detect
the substitution without a separately trusted reference.

## What remains open

The retained list cannot show which rows produced the fit, whether the
weights were rounded before recording, which circuit used them or whether
the core stayed fixed. The declaration result still carries unverified
source and installation claims. The historical comparison supplied a
single native arm. The synthetic checks supply no matched behavioral
results. [R9.5](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28)
still requires authentic resources, parameter alignment and separately
authorized matched comparisons. The conditional 136-neuron setup requires
its own executable source, model and data rights, compute and approvals.
