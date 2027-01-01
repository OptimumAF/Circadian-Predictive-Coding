# What the NCP release can identify

The [line task](../sensorimotor-reference.md#official-ltc-ncp-comparison)
names a wheel whose Python code matches an upstream tree. The historical
run leaves its installed files unverified.

## Release files checked on 2027-01-01

Both [PyPI files](https://pypi.org/project/ncps/1.0.1/#files) matched
their [published digests](https://pypi.org/pypi/ncps/1.0.1/json).
The wheel digest also matches the historical pin.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `ncps-1.0.1-py3-none-any.whl` | 60,299 | `249b2a62c38608df62d454fe20f4e880f74c27ef97ea3a45e101d47b1b273fb5` |
| `ncps-1.0.1.tar.gz` | 38,115 | `fd791104318201de3b0e2e524577e3222435706d0e5368009b8ae2a9f3d1618f` |

We compared every regular Python file below `ncps/`, dropping the outer
source archive directory. All 33 relative paths, lengths and SHA-256
digests agreed on the original bytes (166,141 total). Each file's length
and Git blob ID also matched the
[upstream tree](https://api.github.com/repos/mlech26l/ncps/git/trees/5eb49d125ee577ee39016dec19595b7f596ecc96?recursive=1).
Only the upstream tests for Keras, TensorFlow and Torch were absent from
both packages within that scope. We ran no package code.

The [version commit](https://github.com/mlech26l/ncps/commit/695ec22d7d1831f2ced67346ef7d2f08c525bd47)
changes only `setup.py`. Its timestamp on August 14, 2024 was 13:50:43 UTC,
after both uploads at 13:38:29 and 13:38:30. Its parent contains identical
package code. File agreement cannot select the build revision or establish
publisher provenance.

For a future [matched comparison](../ncp-comparison-boundary.md), specify
the source object before filling in `source_sha256`. If the plan names the
original compressed source distribution, use the second digest above and
record the candidate Git revision separately. Keep the wheel, installed
file inventory and runtime manifest distinct. The
[adapter](../../src/adapters/line_sensorimotor_ncp.py) checks the version
and CPU build and reports the wheel pin. It never hashes the installation.
Obtain a separate approved environment and record import origins,
dependencies, solver defaults and aligned parameters before proposing a run.
The historical four successes in eight cases used an official frozen LTC
core with a fitted ridge head. Eight successes used the rewired tanh control.
Changing both wiring and dynamics prevents a wiring-only conclusion.

## S15 has a different replication target

[Qian et al., v1](https://arxiv.org/abs/2609.39322v1) (September 30, 2026)
report a fixed 136-neuron core with learned visual, modulation and action
interfaces. The [methods and figures](https://arxiv.org/html/2609.39322v1)
describe imitation from four RGB frames, predicting eight actions and
executing four. A replacement core changes the dynamics too.

| Evidence | What a replication still needs |
| --- | --- |
| Sections 4.2–4.4 report 50 evaluations and four simulated tasks (coffee push, hammer, door opening and assembly). | Resolve trial allocation, seeds and perturbations. Figure 2c adds displacement to the noise, lighting and background changes in §4.4. |
| Section 4.6 reports 20 trials per policy and condition on a six-axis arm pushing a cup from a fixed start. The NCP comparison covers nominal conditions only. | Keep hardware counts separate from simulation. The 20 trajectories in Figure 3a answer a separate noise question. |

We found no study-specific code revision, demonstration release or interface
checkpoint link in v1. Availability elsewhere and reuse terms remain
unverified. First locate author-supplied artifacts with explicit permissions.
Then reconcile the circuit mapping, solver and timestep, demonstrations,
splits, training schedule, selection rule and compute budget. Neither this
review nor the [release check](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/1134)
authorizes execution or establishes robustness.
