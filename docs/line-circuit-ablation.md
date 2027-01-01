# Does changing one recurrent rule change which goals are reached?

The [H8 runner](../scripts/run_line_circuit_ablation.py) compares each
intervention against a matched alternative with a shared motor decoder.
It defines a deterministic synthetic development comparison. This document
contains the proposed protocol and no results.

**The ten-arm comparison is blocked.** [The feedback control](line-circuit-homeostasis.md)
and [#824](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/824)
require [G3](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/22)
and [G4](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/23)
before a separately authorized behavioral comparison. The fixed arm list
includes feedback. Removing that pair would change the protocol and digest.

This [#904 correction](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/904)
follows the engineering draft for [#882](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/882).
The [#860](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/860)
fixture exceeded its prospective callback limits. Its source, disqualified
checks and spent allowances stay with that incident. The #882 ledger checks
remain spent. The proposed scientific comparison still
requires an independent freeze and authorization.

The [earlier rate study](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/570#issuecomment-7396571076)
increased isolated cue contrast without improving goal success at delays 12
and 16. An agent can distinguish a sign and still miss a goal. It can also
reach a boundary by repeating an uninformed action. Keep the actual outcomes
separate from the cue diagnostic.

## Fixed comparisons

All ten arms have the same three sensory inputs, eight integration units,
four commands, motor threshold, legal actions and episode limit. Each ordered
pair has one shared, frozen five-coefficient decoder. The numerical updates
and link delays are engineering choices with no measured biological calibration.

| First | Second | One intervention and its limits |
| --- | --- | --- |
| `source` | `destination` | [Sign placement](line-circuit-signs.md) flips the eight forward signs. Self signs, absolute weights and connectivity stay fixed. The alignment of incoming signs with the external maps can change. |
| `age_two` | `age_one` | [Transmission age](line-circuit-delay-control.md) selects the previous or current row for the forward links. Both hold 128 B, shift 64 B and pack 128 B. Only the delayed arm can use its history. |
| `feedback` | `shadow` | [Activity correction](line-circuit-homeostasis.md) applies or ignores the correction accumulated before this tick. Both update the accumulator in 72 B of state. Gain changes both sensory and recurrent sensitivity. |
| `slow_cue_units` | `slow_other_units` | [Rate location](../scripts/run_line_circuit_timescales.py) places the four slow rates of 0.25 on units 2 through 5 or on their complement. The other four rates are 1. Both arms have mean 0.625. |

Two descriptive references follow. `uniform` uses 0.625 everywhere.
`no_recurrence` zeros the recurrent matrix. Each gets its own TRAIN decoder.
Readout exposure, arithmetic and usable memory can differ across groups.
Avoid a cross-group ranking or a claim that matching stored bytes matches
effective memory. The gain comparison retains the separate G3 and G4
authorization requirements.

## Inputs and paid work

Each case specifies integer start, integer goal and passive delay. The
[line environment](../src/core/line_navigation.py) keeps its absolute target
private. The integrators receive normalized position, signed instruction and
zero displacement once. The next d ticks show only that same position with
two zeros. The first decision uses the last of these ticks. Later decisions
see the actual returned position, zero instruction and position difference.
For k movements the total is `1 + d + (k - 1) = d + k` circuit ticks.

| Role | Literal order | Work |
| --- | --- | --- |
| TRAIN | (0,-2,9), (0,-2,10), (0,+2,9), (0,+2,10) | Generate four physical teacher episodes once. Each requires two real movements. Each arm resets at the beginning of each replay. |
| Development | Delay 7, 11, 15 in order. Within each delay visit start -1 then +1, each with goal -2 then +2. | Twelve cases per arm. Stop on goal or the sixth legal movement, whichever happens first. |

The cases differ in exact tuples from the [reference](sensorimotor-reference.md)
and [older rate comparison](../scripts/run_line_circuit_timescales.py).
Rules, observation prefixes and trajectories may overlap. The deterministic
opposed cases are correlated. There is no inference about unseen populations,
independent seeds or protected evaluation. Wiring keeps seed 28.

Replay only the four shared teacher histories. Keep four commands plus the
bias input on each labeled tick. Left and right use targets -1 and +1.
Eight teacher steps produce eight original labels. Each arm pays
`2 * (9 + 2) + 2 * (10 + 2) = 46` updates and receives those eight labels.
Four pairs contribute 16 rows apiece in declared arm, case and tick order.
The references contribute eight each. The total is 80 label exposures and
80 fit rows from eight unique movement events.

Each group uses a single float64 ridge system with summed squared error and
penalty 0.01 on the first four weights. The intercept is free. All six heads,
30 coefficients in aggregate, become read-only before the first development
case. The two members of each pair use the exact same weights. This tests
each intervention under its common decoder. An independently fitted head
could exploit a different representation.

Dividing the summed objective by the exposure count gives a mean-loss penalty
of 0.000625 for a 16-row pair and 0.00125 for an eight-row reference. Compare
only the two arms within each pair. The independent references have different
effective regularization.

The [original closed loop](../src/adapters/line_sensorimotor.py#L181-L224)
prefers right on a strictly positive command score and left otherwise. At
the boundary it takes the only legal move. The receipt preserves both choices.
A goal pays one and terminates immediately. The action limit pays zero.
All timeouts stay in the comparison.

## Outcomes and refusal criteria

For each pair compare the identical twelve cases in order. Count episodes
where the first arm alone reaches the goal, the second alone reaches it, both
do and neither does. The first-only count less the second-only count gives the
net goal difference. Preserve both kinds of tie and every path. Include
successes, timeouts, first moves away from the goal, decisions forced at a
wall, movement counts and movements beyond shortest path for every delay.
The extra-step count includes actual movements even on unsuccessful episodes.

For each start and delay, report whether both instructions succeeded and
the first score with positive goal minus the first score with negative goal.
With zero recurrence the cue has expired and current public inputs agree at
that choice. Any difference between those scores invalidates the attempt.
A zero difference can coexist with success through later forced motion.

The trajectory audit checks the visible prefix, discrete legal movement,
public displacement, reward, terminal condition and paid update count. Each
arm records maximum absolute state and command, fixed wiring and register
bytes. The two gain arms also record the applied gain range and entering
corrections at a rail. Finite float64 states and commands must stay within
[-1,1]. Reject invalid heads, histories and workload drift. Report adverse,
null and mixed outcomes. There is no case selection or significance test.

## Prospective handoff

On a clean reviewed checkout use the intended target interpreter with D:
scratch. Use a fresh interpreter and a separate new, empty D: bytecode prefix
for each invocation. The example below describes the protocol. Reserve the
example path for one use only.

```powershell
python -B -X pycache_prefix=D:/Dev/_Temp/h8-882-fresh-description -m scripts.run_line_circuit_ablation --describe
```

Store the complete description and its SHA-256 independently. It binds the
canonical sorted compact JSON of the protocol including 15 raw source hashes,
literal schedules, declared order, work caps and Python and NumPy identities.
Line endings matter. Freeze the exact reviewed commit, checkout, interpreter,
CPU and BLAS settings, full digest, fresh destination, single-attempt allowance,
failure policy and approvals with the lead before releasing work. The digest
alone provides no approval.

The runner binds project modules and their package initializers to their
checkout paths. It compares import-time bytes with the bytes at description,
admission and completion. A populated project bytecode cache refuses the
description or comparison. Keep the checkout quiescent throughout both
invocations. The local source manifest excludes external package contents,
interpreter binaries and the host. Retain their identities separately.

An authorized separate invocation requires `--expect-sha256` with the frozen
digest and `--output` with an exclusive new path on D:. Set
`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and
`NUMEXPR_NUM_THREADS` to 1 before importing numerical libraries. Use one CPU
process with the lead's admitted host guard and independent process deadline.
The paid mode offers no arm, seed, task, budget or fitting overrides.

| Complete attempt | Declared limit |
| --- | ---: |
| Teacher episodes and physical steps | 4 and 8 |
| Shared wiring setup and top-level arm constructions | 1 and 10 |
| Arm-specific TRAIN replays and ticks | 40 and 460 |
| Labeled rows and ridge solves | 80 and 6 |
| Development episodes and movements | 120 and at most 720 |
| Development transitions | at most 2040 |
| All circuit transitions and resets | at most 2500 and exactly 160 |
| Arm wiring receipts | 10 |
| Comparison wall and sampled process RSS | 20 seconds and 256 MiB |
| Encoded report including trailing newline | 1 MiB |

Each arm can spend at most `4 * (7 + 11 + 15) + 12 * 6 = 204` development
ticks. Charge every reset, transition and receipt request before checking
allowance and resources. An admission refusal counts one request and zero
circuit attempts. An attempted call is charged just before dispatch. A
raised call keeps that charge. Count a return before validating its contents.
Label attempts and development circuit ticks are precharges in the replay
and closed-loop drivers. Label returns count assembled feature rows. Physical
movement and fit counters bracket their respective environment and solver calls.

The `construction` list records one request per component in order, starting
with `shared_wiring`. Each row is present before its resource check. A denied
request keeps both flags false. Dispatch sets `attempted` and a normal return
sets `returned`. The phase names the current component even on a raised call.
Every preceding component must have returned. These charges count top-level
factories. Adapter internals and their private wiring helpers remain part of
the enclosing call. They add work without advancing the circuit clock.

The cooperative clock starts after report and sampler construction, before
thread admission and source revalidation. Require a fresh positive RSS reading
at each boundary, including after sampler shutdown and the last source check.
A past valid peak cannot satisfy the next request. The background observer
and foreground guard share a first-fault record local to the runner. A missing,
excessive or failed read closes the next admission even if memory recovers.
Work already in progress can reach its next guard. The receipt preserves the
first RSS error separately from the last valid sampled peak. The last accepted
elapsed time includes the final reading and peak lookup. Imports, initial description, destination
reservation, encoding and writes fall outside that clock. A
sampler can miss transients. External process limits must cover the entire
invocation. Logical payload bytes and sampled RSS answer different questions.

On failure retain the incomplete receipt, phase, reason, counters and available
partial cases. Any incomplete receipt suppresses every summary and paired
comparison, even after a late source or resource failure. If encoding or
the byte cap fails, the compact failure receipt drops each teacher's raw rows
and every arm's trajectory together. Teacher identities, movement charges,
construction records and per-arm counts survive. Preserve even
an empty reserved output and external logs after interruption. Stop after a
fault and send the evidence to the lead. An allowance cannot be reused.

## Engineering controls

The [#904 controls](../tests/h8_resource_metadata_controls.py) check the first
recorded reader fault, construction admission, ordered completion and a
malformed teacher export using literal metadata. All four passed under
[one prospective allowance](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/904#issuecomment-8277668129),
now spent. They used zero real or substitute circuit ports. This leaves the
threaded reader, factory dispatch and ten-arm protocol unexercised. A repeat
needs a new allowance. No scientific attempt is authorized.

The [prospective controls](../tests/h8_forward_ledger_controls.py) have five
single-operation cases and five arithmetic or literal cases. A shared meter
charges each factory request, guard and fake operation on entry, including
denials and exceptions. Reset, faulting advance and receipt each spend three
debits. Factory denial spends one. Guard refusal spends two. The aggregate
ceiling is 12 debits in one process. Only the faulting advance reaches the
fake transition. The denied advance also consumes a logical input request.

The zero-port controls cover missing readings, failed publication, strict
encoding, an independently specified cue and a full-size metadata ledger.
Six slots there express a movement count. The ledger checks 120 case records,
four pair counts and one missing return without generating trajectories or
invoking a circuit, teacher, solver, sampler or simulator. See #882 for the
prospective engineering allowance and disposition.

The single approved engineering process used all 12 debits. These controls
are outside automatic discovery. Any new invocation needs a separate
prospective allowance. The comparison itself has never run under this issue.
