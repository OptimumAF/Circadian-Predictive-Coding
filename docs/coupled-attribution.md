# Fixed stationary and recurring attribution pilot

Describe the protocol without training:

```powershell
python -m scripts.run_coupled_attribution --describe
```

Run the fixed local exploratory pilot:

```powershell
python -m scripts.run_coupled_attribution
```

There are no seed, metric or tuning flags. The command prints JSON and exits 2
if any planned run or resource gate is incomplete. Redirect stdout to preserve
all outcomes. A new invocation repeats work; it is not a resume or a new seed.

## Protocol

Protocol `coupled_stationary_recurring_pilot_v1` was specified before comparative
outcomes. The prospective record is
`artifacts/runs/coupled-attribution-20261014/PROTOCOL.md`.

| Item | Fixed value |
| --- | --- |
| Initialization seeds | 23, 41, 59, in that order |
| Methods | matched BP, PC, neutral CPC, gated CPC |
| Topology | input 2, hidden `(8,8)`, scalar binary output |
| Initialization | exact shared fan-in Gaussian weights and zero biases per seed |
| Training streams | stationary A→A→A; recurring A→B→A |
| Phases | 6 updates each, batch size 8, 18 updates per learner run |
| Training data | uniform `[-1,1]`, generator seed 7301, same input order for all |
| Context labels | A: `x0 >= 0`; B: `x1 >= 0` |
| Held-out data | 64 fresh rows per context, generator seed 9101 |
| Update rate | 0.03 for every method |
| PC inference | 4 simultaneous steps at rate 0.2, precisions `(1,1)` |
| Neutral CPC | real chemistry, minimum plasticity 1 |
| Gated CPC | existing default decay .995, buildup .02, sensitivity .7, floor .2 |
| Label delay | 2 logical ticks |
| Checkpoints | 0, 6, 12, 18 committed updates |
| Evaluation | both contexts at every checkpoint, deferred until training finishes |

The fixed data are shared across initialization seeds. Intervals therefore
describe initialization variability conditional on these synthetic data, rather
than sampling uncertainty across new datasets. There is no replay, sleep,
structural adaptation, promotion, hyperparameter search or winner selection.

## Isolation and scoring

Application validation requires train and `final_test` roles, unique row IDs,
compatible float64 shapes, binary target domains and disjoint buffers across
roles. These declarations and array checks do not establish physical provenance
for arbitrary caller data. The supplied generator creates separate datasets.

Only training batches enter the existing delayed-label actor/shadow runtime.
The runner saves detached candidate states at the fixed checkpoints. Each
learner/stream run completes **all** training before a detached scorer restores
those states and receives held-out features. Held-out labels enter application
metrics only; they never enter `train_batch`, promotion, stopping or configuration.
Outputs from one fixed run do not alter subsequent run settings or execution order.

Primary metric is the same probability BCE for all methods, clipping probabilities
to `[1e-12, 1-1e-12]`; lower is better. Secondary metric is accuracy at `p >= 0.5`;
higher is better. The generator uses hard labels; the generic runner thresholds
soft targets at .5 for accuracy. Native BP loss and relaxed PC energies retain
their different IDs and are not comparison metrics.

Both contexts are reported throughout: A after learning B describes old-context
retention, B describes the new context, and the final A phase describes recurrence.
Snapshot scoring is offline, with no prediction-state update to the training model.

## Summaries and failures

All 24 seed×stream×method rows are retained. Failed and unreached rows have
explicit reasons and committed work counts. A failed stream is not scored as a
partial trajectory. Missing or duplicate records are refused by aggregation.
Any missing member of a three-seed vector suppresses its complete mean/interval;
the observed subset remains visible as descriptive data.

The existing `seed_statistics` implementation reports nominal marginal 95%
Student-t mean intervals with 2 degrees of freedom and critical value 4.303,
from the [.975 column of the NIST table](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3672.htm).
Three seeds cannot validate the approximate normality assumption. These are
exploratory intervals with no simultaneous coverage or significance claim.
Zero observed variance yields an explicit unavailable interval.
Intervals are untruncated; accuracy endpoints can exceed `[0,1]` and should not
be read as probability ranges.

The fixed paired differences are `pc - bp`, `neutral_cpc - pc`, and
`gated_cpc - neutral_cpc`, preserving these signs for both metrics. Negative BCE
differences favor the left method; positive accuracy differences favor it.
No direction is changed after seeing outcomes. Neutral parity is a correctness
control; it is not evidence of learning benefit.

## Work and resources

The whole pilot plans 432 committed updates, 3,456 training row exposures and
1,296 latent steps. This fits the existing first-pilot ceiling of 512 updates.
The script sets only its process's OMP/MKL/OpenBLAS thread settings to 1 before
importing NumPy. No GPU, download, environment rollout or paid service is used.

The 60-second wall limit covers orchestration after imports. Each learner run
receives the remaining wall allowance and an 18-update cap. The existing RSS
sampler and execution budget check a 256 MiB observed process limit. Checks occur
at safe boundaries; they do not preempt native calls or measure every transient
allocation. Final wall/RSS excess makes the report incomplete. JSON output is
limited to 32 MiB; no raw training data are written by the runner.

Reported native work is nominal completed kernel work: BP performs two full
feedforward gradient evaluations per update (including candidate validation),
whereas PC/CPC performs six coupled energy/gradient evaluations and four latent
steps. Copies, chemistry, failed attempts, schema-check overhead and scoring are
separate costs. Score forward counts and row exposures are reported; nominal
kernel counts are not FLOPs, matched compute or comparative timing measurements.

## Structure, checks and extension

```text
src/app/coupled_attribution.py                validated delayed training/deferred scoring
src/app/coupled_attribution_summary.py        complete seed vectors and paired summaries
src/adapters/coupled_attribution_pilot.py     fixed synthetic data/model/resource composition
scripts/run_coupled_attribution.py            fixed CLI and process thread settings
tests/test_coupled_attribution.py             independent isolation spies and native control
tests/test_coupled_attribution_pilot.py       data/factory/aggregation/failure/describe controls
```

Dependency direction stays inward: script → adapter → app/core. No new dependency
or environment variable is required from the user. Model snapshots remain
family-specific local state; the JSON is a result report, not a checkpoint.

```powershell
python -m pytest -q tests/test_coupled_attribution.py tests/test_coupled_attribution_pilot.py
python -m ruff check src/app/coupled_attribution.py src/app/coupled_attribution_summary.py src/adapters/coupled_attribution_pilot.py scripts/run_coupled_attribution.py tests/test_coupled_attribution.py tests/test_coupled_attribution_pilot.py
python -m ruff format --check src/app/coupled_attribution.py src/app/coupled_attribution_summary.py src/adapters/coupled_attribution_pilot.py scripts/run_coupled_attribution.py tests/test_coupled_attribution.py tests/test_coupled_attribution_pilot.py
python -m mypy --follow-imports=silent --no-incremental --no-sqlite-cache --cache-dir=NUL src/app/coupled_attribution.py src/app/coupled_attribution_summary.py src/adapters/coupled_attribution_pilot.py scripts/run_coupled_attribution.py tests/test_coupled_attribution.py tests/test_coupled_attribution_pilot.py
```

Tests run only small controls; they do not launch the full comparison. Repeating
the native control consumes another 8 updates and must fit the declared local
engineering allowance. Scientific changes to data, seeds, metrics, gates or work
require a new prospective protocol. Keep negative and incomplete outcomes intact;
do not tune the baseline or reuse final scores as selection data.

## Matching dense training work on A/B/A

The [original pilot](reports/coupled-attribution-20261014.md) gave each
method the same updates. A coupled update evaluates gradients more often
than a backpropagation (BP) update. [P2.6a](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/685)
asks how the comparison changes when BP can spend the same number of
dense matrix multiply-accumulates (MACs) in each phase.

### Where the budget comes from

For widths 2 → 12 → 8 → 1, a full gradient evaluation uses 128 MACs
per row for forward predictions, 104 for propagation through the two
hidden layers and 128 for weight gradients. Both kernels check their
proposed parameters with one more evaluation before committing.

| Method | Dense MACs per update per row | Updates per phase | Row uses | Dense MACs per phase |
|---|---:|---:|---:|---:|
| BP, one update per batch | 2 × 360 | 6 | 48 | 34,560 |
| BP, matched dense work | 2 × 360 | 19 | 152 | 109,440 |
| PC, neutral CPC or gated CPC | 120 + 6 × 360 | 6 | 48 | 109,440 |

The coupled methods first initialize both hidden layers (120 MACs).
Four inference steps, the relaxed gradient and the candidate check
then use six full evaluations. The [kernel test](../tests/test_dense_work_kernels.py)
counts calls in the actual training paths and checks tensor parity.

The [fixed protocol](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/685#issuecomment-8272880841)
uses new synthetic inputs, one shared stream, three initialization seeds
(101, 103, 107) and 149 trainable parameters per network. All arms start
each seed with the same weights and biases. CPC also tracks activity and
plasticity. Labels arrive immediately. Each phase presents six batches
of eight unique examples. Matched BP uses each batch three times and
takes one extra step on the sixth batch. Every update uses rate 0.03.
The coupled learners use inference rate 0.2 and unit precisions.

This matches **dense training MACs at phase boundaries**. Extra exposure,
elementwise operations, state checks, chemistry and elapsed time differ.
The setup changes topology and data from the original pilot. It cannot
isolate a compute effect by comparing these scores with historical ones.

### Can rescheduling alone match both costs?

**No.** At the same 48 row uses, each coupled arm spends 74,880 more dense
training MACs than BP. To reach the coupled budget, BP processes those same
48 examples another 104 times in total. The two controls answer different
questions for
[P2.6a](learning-mathematics.md#p26a-shared-deeper-updates-and-comparison-limits).

Count a row once each time it participates in a completed training update,
including a repeated presentation. Fix the same dense topology, positive
integer widths, at least one hidden layer, one binary output and a fixed
number `k` of simultaneous inference steps in 1–10,000. For the
[BP](../src/core/matched_backprop.py) and [coupled](../src/core/coupled_energy.py)
kernels, let each weight matrix contribute its number of entries per row.
Let `F` sum all these sizes, `H` omit the output matrix and `P` omit the
first matrix. Both kernels propagate only as far as the first hidden layer.
One full evaluation costs `E = F + P + F` for predictions, backward signals
and weight gradients.

BP evaluates the current and candidate parameters. The
[coupled update](../src/core/coupled_predictive_coding.py) pays for hidden
initialization, each latent step, the relaxed gradient and the candidate
check. Neutral and active gates add no dense matrix products.

```text
BP per row       b = 2E
Coupled per row  c = H + (k + 2)E
Equal row uses   n*c - n*b = n*(H + k*E) > 0 for n > 0
```

The cost is linear in the number of rows, so regrouping or reordering
batches cannot remove the gap. For equal dense work, `b * n_bp = c * n_pc`.
Divide through by `g = gcd(b, c)`. Since the reduced factors are coprime,
every positive integer solution is a multiple of `(c/g, b/g)`. These are row
counts. When both methods use the same fixed batch size, the reduced ratio
also gives the smallest positive **update** counts. Divisibility alone says
nothing about preserving the order or multiplicity of individual examples.

For the table above, `b = 720`, `c = 2280` and `g = 120`. The smallest pair is
19 BP rows to six coupled rows. With batches of eight, the scheduled 19 and
six updates scale this to 152 and 48 row uses respectively.

Run the [integer check](../scripts/check_coupled_work_feasibility.py) with
`python -B -m scripts.check_coupled_work_feasibility`. It checks all five
phase ledgers using the declared shape, step count and schedules.
The [arithmetic fixtures](../tests/test_coupled_work_feasibility.py) include
other depths and corrupted ledgers. The calculation requires no training,
data generation or saved score.

This proof covers successful fixed-step updates in the existing kernels.
It excludes aborted work, adaptive stopping, padding, changes to the
algorithms, evaluation, chemistry, elementwise operations, memory traffic
and timing. It establishes no equality of total cost or causal attribution.

### Outcome

Matched BP had lower binary cross-entropy (BCE) than PC for each
seed at each of the four main comparisons. The active gate slightly
increased BCE relative to neutral CPC in all twelve paired comparisons.
PC and neutral CPC had identical parameter digests after every update
and identical scores. The gate had no demonstrated benefit here.

Each cell gives mean BCE / accuracy over the three initializations.
All arms began at 0.723858 / 0.5260 on A and 0.659648 / 0.6927 on B.
We scored 64 fresh rows per context from detached snapshots only after
all 15 training runs finished.

| Method | A after A | B after A | A after B | B after B | A on return | B on return |
|---|---|---|---|---|---|---|
| BP | 0.664451 / 0.6094 | 0.638529 / 0.6406 | 0.663307 / 0.5781 | 0.611857 / 0.7188 | 0.607764 / 0.7240 | 0.610008 / 0.7292 |
| Matched BP | 0.560116 / 0.8958 | 0.611305 / 0.7292 | 0.591064 / 0.6979 | 0.538274 / 0.8594 | 0.459621 / 0.9427 | 0.563088 / 0.7031 |
| PC and neutral CPC | 0.694747 / 0.5833 | 0.649694 / 0.6562 | 0.694010 / 0.5469 | 0.633809 / 0.6979 | 0.664174 / 0.6094 | 0.632795 / 0.6354 |
| Gated CPC | 0.695402 / 0.5781 | 0.649925 / 0.6562 | 0.694671 / 0.5469 | 0.634905 / 0.6927 | 0.667482 / 0.6042 | 0.633987 / 0.6406 |

The scores vary substantially by seed. At seed 103 PC accuracy on
returned A was just 0.0625. Matched BP improved A accuracy on return
but lost ground on B. These are observations on one fixed data stream.

| Method | Seed | A after A | A after B | B after B | A on return |
|---|---:|---|---|---|---|
| BP | 101 | 0.619376 / 0.8906 | 0.624369 / 0.7500 | 0.594926 / 0.8438 | 0.572935 / 0.9219 |
| BP | 103 | 0.812161 / 0.0625 | 0.803351 / 0.1562 | 0.683013 / 0.5156 | 0.718532 / 0.3750 |
| BP | 107 | 0.561815 / 0.8750 | 0.562200 / 0.8281 | 0.557632 / 0.7969 | 0.531824 / 0.8750 |
| Matched BP | 101 | 0.523437 / 0.9688 | 0.569099 / 0.7500 | 0.514721 / 0.8594 | 0.434650 / 0.9531 |
| Matched BP | 103 | 0.660815 / 0.7969 | 0.681253 / 0.5469 | 0.596750 / 0.9219 | 0.505528 / 0.9531 |
| Matched BP | 107 | 0.496095 / 0.9219 | 0.522840 / 0.7969 | 0.503351 / 0.7969 | 0.438685 / 0.9219 |
| PC and neutral CPC | 101 | 0.632803 / 0.8438 | 0.636913 / 0.7500 | 0.608169 / 0.8750 | 0.598518 / 0.9219 |
| PC and neutral CPC | 103 | 0.872823 / 0.0625 | 0.869775 / 0.0625 | 0.724195 / 0.4219 | 0.832923 / 0.0625 |
| PC and neutral CPC | 107 | 0.578614 / 0.8438 | 0.575342 / 0.8281 | 0.569064 / 0.7969 | 0.561083 / 0.8438 |
| Gated CPC | 101 | 0.633870 / 0.8281 | 0.637663 / 0.7500 | 0.610033 / 0.8594 | 0.603590 / 0.9062 |
| Gated CPC | 103 | 0.873393 / 0.0625 | 0.870464 / 0.0625 | 0.724774 / 0.4219 | 0.836186 / 0.0625 |
| Gated CPC | 107 | 0.578943 / 0.8438 | 0.575885 / 0.8281 | 0.569907 / 0.7969 | 0.562671 / 0.8438 |

### Checks and costs

```powershell
python -B -m scripts.run_coupled_dense_work --describe
python -B -m pytest -q tests/test_coupled_dense_work.py tests/test_dense_work_kernels.py
```

Read the report's top-level status before comparing arms. The dense-work
runner removes scores from every checkpoint if scoring fails or the final
time or memory check rejects the comparison. Even an arm that finished all
its calls loses its scores. The report retains the failure reason, elapsed
time, available RSS, trajectories and checkpoint work. Each arm records
attempted and completed updates separately. A prediction that returned still
counts in `score_returns` if its metric failed. The
[regression tests](../tests/test_coupled_dense_work.py) use fake learners
and alternate synthetic rows.

The [recorded run](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/685#issuecomment-8273571118)
at `1b26e35f` completed 387 updates, 3,096 row uses, 648 latent steps,
1,422 gradient evaluations, 4,250,880 dense training MACs and 120 score
forwards. Measured duration was 0.141 seconds and peak sampled process
RSS was 39,927,808 bytes. Summed training sections in arm order took
16, 32, 30, 31 and 32 ms, including snapshots and hashing. These short
times do not establish a speed advantage. The frozen command requires
single-thread BLAS settings and a new exclusive output path. Repeating
it spends another pilot budget.
