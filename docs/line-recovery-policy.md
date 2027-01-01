# Supply the controller's preferred action after an unexpected move

[RecoveryPolicyFactory](../src/adapters/line_recovery_policy.py) connects a
caller-supplied frozen port and motor vector to the callback interface of
the [paired reversal check](line-perturbation-recovery.md). The port supplies
the reset and transition methods of the [fixed H8 circuit](../src/adapters/line_sensorimotor.py).
It must be deterministic and carry **all episode memory in its state argument**.
A port with a private cursor can couple branches even if it returns new arrays.
The caller must keep the circuit fixed throughout the comparison.

## One factory per arm

Construct the factory with the port and five finite float64 values in a
one-dimensional NumPy array. The factory copies the four motor coefficients
and bias. Its no-argument call resets the port and returns a new callable.
Supply the factory itself to the evaluator, which requests a fresh callable
for every branch and replay. Use the same motor throughout those episodes.
A failure invalidates the factory and all its issued callbacks. Discard the
comparison and preserve the charged work.

Use the factory and its callbacks serially. While `reset` or `advance` is
running, a nested request for a new episode or a command raises `ValueError`
and invalidates the whole comparison. If the port catches that error and
returns, the outer call also raises `ValueError` before inspecting the
returned buffers. Every sibling callback stays invalid.

Each callable begins at an eight-value zero state. It consumes the public
center cue once, then triples of normalized position, absent cue and measured
displacement. Each triple contains three bounded native floats. A quiet
observation advances the circuit too. Each advance returns a finite float64
state of length eight and a command of length four. Copying the state before
another call lets the port reuse a scratch buffer. The command with an
appended one is dotted with the motor. A strictly positive finite score
prefers right (1). Zero and negative scores prefer left (0).

For example, a controller that preferred right can receive
`(-0.5, 0.0, -0.5)` after a reversal. The adapter sends those exact numbers
to the port. The [evaluator](../src/core/line_perturbation_recovery.py)
alone applies commands, reverses the first one, enforces legal movement and
checks observation order and replay. The callback sees no branch label,
score, hidden endpoint, legal-action mask or command override.

## Count all branches

For one gate, four cases each have a clean and a reversed branch in both
replay orders. Up to 16 resets and 176 advances cover eight episodes with
at most ten observations and eight with at most twelve. A single episode
receives one cue, four or six quiet observations and at most five later
feedback observations. The evaluator owns the 96-move ceiling.

Read `reset_attempts`, `reset_returns`, `advance_attempts`, `advance_returns`,
`score_attempts` and `commands` on the factory even after failure. A return
counts as soon as the port responds, before its output is validated. A
command counts only after a finite score. Quiet-tick preferences count here
even when the evaluator withholds motion. A rejected input costs no port
call. These counters exclude setup, fitting, elapsed time and simulator costs.

For example, suppose `advance` calls a sibling policy, catches the refusal
and returns a valid pair. The outer call adds one to `advance_attempts` and
`advance_returns`. The sibling incurs no port call, and neither request adds
a score or command. The same rule applies to the reset counters if a nested
request interrupts `reset`. If the port raises instead of returning, its
exception propagates and only the attempt counts.

## What a future comparison would need

Record every paired outcome, recoveries out of four, both directions
recovered at each delay, clean failures, initially wrong intent, voluntary
first correction, assisted moves, timeouts and both raw path lengths.
Compare added steps only when both branches finish. The second replay order
checks reproducibility and contributes work. It adds no independent cases.

The paired check starts at the center. That position also appears in
[the reference teacher schedule](sensorimotor-evidence.md), with different
delays. The historical development starts and the
[first-move controls](partition-cue-readout.md) cannot supply its clean arm.
A real comparison needs separate approval and a fresh source, fit, baseline
and cost declaration. The [direct controls](../tests/test_line_recovery_policy.py)
use a literal port only. They supply no behavioral measurement.
