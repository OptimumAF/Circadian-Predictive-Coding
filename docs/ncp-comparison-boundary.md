# Which differences belong to the NCP wiring?

[The historical comparison](sensorimotor-evidence.md) ran the official circuit
on eight development cases. It reached four goals in 32 steps. The structured
tanh circuit reached six and the rewired tanh circuit reached eight. Several
features changed together, including the transition rule and the solver.
Those outcomes give no isolated estimate of the effect of native wiring.

[The topology builder](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/851) designs one signed switch from supplied
masks. [The declaration reader](../src/core/ncp_comparison.py) addresses a
separate question. Given an independent plan, do the two declarations name
the intended switch and agree on everything the comparison must hold fixed?

## Reconcile literal inputs

The software accepts in-memory synthetic inputs. It returns a declaration
match or raises `ValueError` on a contradictory pair.

```python
from src.core.ncp_comparison import reconcile_ncp_pair

match = reconcile_ncp_pair(
    internal,
    sensory,
    expected=design,
    original_sha256=original_id,
    control_sha256=control_id,
    non_wiring_core_sha256=frozen_core_id,
    arms=(original, control),
)
```

The [invented example](../tests/test_ncp_comparison.py) derives the expected
second mask by hand before invoking the reader. All non-mask hashes in that
fixture identify invented strings. The function inspects supplied values only.
It constructs no native circuits and reads no files.

Supply an independent `NcpConditions` plan and two `NcpArmDeclaration` rows
in the order original, control. Omit no field. Use lowercase SHA-256 values
with 64 hex digits. All zeros represent missing evidence. The ordered pair
of expected mask identities and the expected common core anchor must also
come from the design. Deriving the plan from an observed arm would defeat
the comparison.

| Binding | What to hold fixed |
| --- | --- |
| Source and runtime | The declared source snapshot, release wheel, installed-code tree and runtime manifest each need an identity. The installation digest must differ from the wheel digest. Record local versions, dependencies and precision policy in the runtime manifest. |
| Topology | Twelve internal units and three input rows. The signed digest covers 12 x 12 internal entries followed by 3 x 12 sensory entries, signed int8 in source-major order. Hold unit identity and command order fixed. Use a separate uint32 switch seed. |
| Dynamics | Match the solver identity, six unfolds, one elapsed unit per observation, CPU float32 native arithmetic and both reference seeds of 28. Include observation order, initial reset behavior and case boundaries in the common protocol. |
| Core | Bind aligned non-wiring parameters and buffers by logical unit and ordered endpoint. Include inactive edge parameters. Both before and after digests for both arms must equal the independent anchor. Declare zero trainable core parameters and zero core updates. |
| Readout | Bind the same split, public observation map, teacher inputs and readout recipe. Each arm separately fits one head on 12 TRAIN actions with ridge 0.01 and five coefficients including a free bias. Fitted values may differ. Development outcomes never enter this reader. |

A common solver recipe describes how states change for a given input and
wiring. The control deliberately changes which units drive each other, so
their trajectories can differ even under the same recipe. The shared core
digest must exclude just the two masks and any derived wiring indexes,
keeping every fixed numerical coefficient in the same coordinates.

For each upstream identity the caller must preserve the original revision
and a precise byte inventory. A common runtime digest can bind the Python,
NumPy and CPU Torch builds and their dependencies. Use a separate digest for
the solver and its options. Keep wiring and native initialization seeds distinct
from the switch selector. A seed match alone leaves the parameter values open.

The function reconstructs the [signed control](../src/core/ncp_topology.py)
from the original arrays, command set and switch seed. No alternative seed is
searched if the switch is impossible. Four changes in the command block must
produce the planned distinct digest while keeping sensory wiring identical.
Ordering of the command indices in the declarations matters. The builder
uses sorted membership for its own enumeration. A shared wrong setting still conflicts
with a correctly declared independent plan.

## What still requires direct evidence?

A returned `NcpDeclarationMatch` carries the reconstructed pair and two
readout identities. Source authenticity and installed-resource identity
both remain **unverified**. A SHA-256 string records a claim. The reader can
recompute only the wiring identities. It cannot inspect actual tensors or
prove the absence of intermediate writes, hidden updates or runtime drift.

For a new synthetic pair, the optional [motor value check](ncp-motor-binding.md)
compares each arm's four coefficients and bias with its declared digest.
It cannot establish which rows produced the fit or which circuit used it.
Keep earlier declarations in their original encoding.

1. Independently verify the source release, its relationship to the
   [pinned wheel](sensorimotor-reference.md#official-ltc-ncp-comparison)
   and the exact retrieved bytes. Separately bind the installed files,
   import origins, native code and dependency versions used by each arm.
   The [existing adapter](../src/adapters/line_sensorimotor_ncp.py) checks
   the package version and CPU build. Its full-state digest includes wiring and
   cannot stand in for the shared non-wiring digest.
2. Establish actual node and parameter order, authentic seed-28 switch
   feasibility, identical numerical conventions and unchanged core ownership
   under a separately admitted protocol. The [recorded case](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/560)
   remains historical. A new comparison needs its own permission and cost
   limits. A failed switch does not justify searching other seeds.
3. Preserve the fitted-head distinction. A learned core requires its own
   comparison and optimization ledger. Identical metadata alone cannot
   establish matched dynamics, behavior or native replication.

## S15 remains a separate conditional target

The [roadmap](../RESEARCH_ROADMAP.md#29-brain-inspired-structure--separate-practical-circuits-from-biological-reconstruction)
describes a fixed 136-neuron subset with learned interfaces. The S15 entry
identifies a preprint version only. Four prerequisites remain open. Identify the exact reference
version and mapping to executable source, model and interface weights.
Determine dataset access and permitted use for each component. Specify the
solver, task, controls and evaluation split. Establish a feasible compute
budget and separate execution approval. The
[ten-unit chemical import](../src/adapters/worm_chemical_connectome.py)
covers different material. Neither it nor the NCP comparison establishes
the preprint's robustness claims. [R9.5 and G9](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28) remain open.
