# Fixed known-TRAIN PushCube continuation study

## Checking a frozen PushCube report

Before `roll_push` marks a BP or affine rollout complete, it verifies that
the exported TRAIN episode has the expected ID, reset context and TS12 spec.
The step log is a list. The episode stores its transitions in a tuple. The
runner compares the ordered rows by converting only the outer log to a tuple.
This check includes the executed teacher action in a Push17 intervention and
the returned controls after it. A disagreement leaves the report incomplete,
retains the returned prefix and records cleanup and frozen-source checks.

The [scripted controls](../tests/test_push_completion_receipts.py) use literal
predictions and fake ports. They grant no native execution or retry.

In the [frozen #441 intervention](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/441#issuecomment-6735737308),
one teacher command restored the exact next TS12 observation and geometry.
The rollout reached 50 controls with zero return. The
[terminal receipt](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/441#issuecomment-6735767127)
records that the tuple/list comparison failed before the final teacher,
source and pin checks. The attempt remains failed and spent. The receipt
names the historical report `docs/reports/push17-first-command-native-20261109.md`.

## Explicit aggregated corrective study (2026-10-21)

The existing study supports `--aggregated-correction-fit` only with
`--profile bp_mixed_retention --longer-fit --native-endpoint --correction-fit`.
All other study selections must be false. Use a fresh output in an existing
folder; run only under the reviewed local protocol, not as an unbudgeted example:

```text
python -X utf8 -B -m scripts.push_cube_continuation_study OUTPUT.json --profile bp_mixed_retention --longer-fit --native-endpoint --correction-fit --aggregated-correction-fit
```

Both source112/source120 correction packets retain their original proof and
separate episode identities. The existing weights helper prepends the same49/1
prefix rule while preserving all148 original raw weights; each of six groups has
ideal mass1/6. Reconstruction must reproduce the accepted balanced120 data,
recipe, whole continuation and full readout before any new operation. Eight
explicit198-row updates end at128/12600; six detached TRAIN readouts before/after
and four fixed native TRAIN endpoints retain all outcomes. Diagnostic updates do
not modify the candidate. New mode alone permits a6MiB report; old routes stay4MiB.

Why this: current-state supervision covers49 previously unlabelled inputs and
can now be fitted without deleting old data or introducing another runner. This
comparison uses unequal data/compute and a nonconcurrent accepted control. A
lower training residual does not prove physical success or CPC advantage. Final
remains unavailable. Add another mode only for a demonstrated research dependency;
preserve explicit source counts, prior proofs, default bounds and paid failures.

[Prospective protocol](../artifacts/runs/aggregated-correction-study-20261021/PROTOCOL.md).

## Accepted prerequisite (2026-10-21)

103 checks per Windows/Linux and scoped statics pass, including real198-row
weighted continuation with unchanged source/actor and native reference equality.
One actual two-source public-loader case admits100rows/100original receipts with
source120 derivative ID only. Independently accepted; task-level all198-row fit
and useful physical adaptation remain open.
[Executed commands, full costs/errors/skips and review](../artifacts/runs/expanded-corrective-continuation-20261021/RESULTS.md).

## Explicit198-row retained-data continuation

`run_continuous_train_continuation(source, current120, references=(old112, push,
a, b, train20), updates=8, update_rule="bp_mixed", row_weights=frozen_weights,
maximum_rows=198)` admits both50-label packets,18expert and80old rows. Any weights
must cover all198 positive finite float64 rows in declared order. Actual update/
row budgets remain explicit; the cap does not select a recipe or grant training.
The default mixed limit148/head-GN130 and default schemas/calls remain unchanged.
Only exact integers148/198 are supported; head-GN198 refuses before forks.

The selected cap follows private source/actor/candidate forks, native receipt
validation and fixed weight configuration; changed caps/weights/prior receipts
refuse before more work. Extended reports add guarded row_scope metadata; native
objectives/momentum/normalization/counters/receipt schema remain unchanged.
Released input IDs/provenance must be distinct; use the two existing public loaders.
Task-level scientific fitting requires a separately frozen reviewed small protocol.
No acquired task success follows from correctness fixtures.

```text
src/adapters/continuous_mixed_training.py            explicit immutable cap/forks/receipts
src/adapters/continuous_train_continuation.py        existing runtime composition
scripts/push_cube_correction_inputs.py              two bound releases/derived source ID
tests/test_expanded_corrective_continuation.py       real198 learning/pure admission/faults
```

```text
python -m pytest -q tests/test_expanded_corrective_continuation.py tests/test_push_cube_correction_inputs.py tests/test_continuous_mixed_continuation.py tests/test_continuous_mixed_longer_continuation.py tests/test_continuous_weighted_continuation.py
```

No dependencies/environment variables were added. Extend through these existing
boundaries only with concrete data requirements, bounded costs and independent
review; preserve default scopes and all failed results.
[Prospective contract/budgets](../artifacts/runs/expanded-corrective-continuation-20261021/PROTOCOL.md).


## Accepted current-student collection (2026-10-21)

The existing balanced120 route now releases50 provisional labels on its exact
accepted failed50-control trajectory. Only reset overlaps the old112 correction
inputs;49 current inputs now have labels.268 checks/platform, scoped statics and
independent actual review pass. No fitting of new labels or useful task success.
[Collector API, flags, modules and extension](push-cube-corrections.md) ·
[Commands, results, full costs/errors/skips and review](../artifacts/runs/balanced-student-corrections-20261021/RESULTS.md).


## Private TRAIN optimizer-velocity fit control

`--zero-velocity-fit` requires retention, longer-fit, diagnostics-only,
correction-fit and correction-readouts; it excludes native endpoints, reserved
probes and other study modes. It reconstructs the same112 source, validates the
accepted inherited balanced control/data/recipe, prepares a private zero-velocity
copy, then runs the same148-row weighted eight-update continuation and detached
five-group readouts. Original source, actor, optimizer coefficient, parameters,
counters, normalization, clocks, budgets and receipts stay guarded. Only the
private copy's velocity arrays are cleared; no native scene or learner escapes.

```text
python -m scripts.push_cube_continuation_study fresh/run.json --profile bp_mixed_retention --longer-fit --diagnostics-only --correction-fit --correction-readouts --zero-velocity-fit
python -m pytest -q tests/test_push_velocity_fit.py tests/test_push_cube_continuation_study.py
```

Run numerical work only after its frozen local protocol/software gates pass.
Why: error remains at the known reset before coverage diverges; test inherited
velocity as one possible limitation with fixed data/weights/dose, rather than
selecting another seed or training recipe. Existing reserved-probe control is
role restricted, so TRAIN is never relabeled as probe data. Both paths reuse the
same zero-array operation and preserve all failed work. No useful physical/CPC
claim follows from fit alone. No dependency or environment variable was added.

```text
src/adapters/continuous_probe_control.py     shared zero operation/private TRAIN preparation
scripts/push_cube_continuation_study.py      existing reconstruction/continuation/readout route
tests/test_push_velocity_fit.py             real private-copy and controlled routing checks
```

[Frozen scope, resource limits and scientific question](../artifacts/runs/push-velocity-fit-20261021/PROTOCOL.md).

The one frozen case is independently accepted:273 checks/platform and scoped
statics pass. Clearing velocity slightly improves correction mean half-MSE but
worsens first-action, expert Push and all three old-task means. No new physical
outcome was tested. Reconstruction and every diagnostic/update/copy cost are
recorded; the full useful-learning goal remains open.
[Executed commands, complete results, costs and review](../artifacts/runs/push-velocity-fit-20261021/RESULTS.md).

## Previous: fixed prefix/group-balanced correction study

`--balanced-correction-fit` requires `--profile bp_mixed_retention --longer-fit
--native-endpoint --correction-fit`. Other diagnostic/probe/collector flags are
excluded. The existing study reconstructs accepted112, validates its source and
the original148-row release/dose against both accepted uniform controls, then
performs eight weighted updates. No new labels, seed/dose search or baseline fit.

The fixed recipe gives each of five groups equal ideal mass: correction50,
expertPush18,A15,B50,TRAIN2015. Correction first row has raw weight49; the other49
rows each have1. Every reference row has98/group-size. Correction initial and
remainder each have ideal mass0.1. All148 observations remain exposed. Raw values,
normalized masses, groups/order and objective are recorded; snapshots retain only
learned state. Why: prior mean correction fit improves while first-action/expert
fit worsens, so test the prefix/group hypothesis once.

The fixed experiment is independently accepted: Push fails50, Pick17 succeeds22,
Pick19/20 fail50. All five fit groups are retained, including worse correction
mean/remainder and worse B native objective. Original sorted-JSON cache entry
failure and the prospectively reviewed narrow repair remain preserved.252 original
checks/platform plus23 final repair checks/platform and scoped statics pass;
this establishes the declared functionality and result, not useful acquisition.

```text
python -m scripts.push_cube_continuation_study fresh/run.json --profile bp_mixed_retention --longer-fit --native-endpoint --correction-fit --balanced-correction-fit
python -m pytest -q tests/test_push_cube_balanced_weights.py tests/test_push_cube_continuation_study.py
```

Run scientific commands only within the separately frozen reviewed local budget.
Measure all five groups on a detached balanced120 learner and all four original
native TRAIN scenes. Compare every metric with accepted uniform120, retaining
112/48/source40 history. Weighted training loss, unweighted conditioning and
physical error remain distinct. Reusing controls saves model work but makes total
compute/nonconcurrent comparisons unequal. No useful adaptation or CPC claim from
correctness alone; final and probes remain isolated.

```text
scripts/push_cube_correction_weights.py             fixed scalar recipe and validation
scripts/push_cube_continuation_study.py             existing reconstruction/readout/native path
tests/test_push_cube_balanced_weights.py            exact all-row recipe and input checks
tests/test_push_cube_continuation_study.py          routing, defaults, controls and paid failures
```

[Frozen protocol and costs](../artifacts/runs/balanced-correction-study-20261021/PROTOCOL.md) ·
[Observed results, commands and limitations](../artifacts/runs/balanced-correction-study-20261021/RESULTS.md).
No dependencies or environment variables were added. Extend through existing
learners/runner; any later recipe needs a separate evidence-based protocol and
must preserve this result, every failed attempt and heldout isolation.

## Previous increment: optional weighted mixed continuation

The existing adapter accepts
`run_continuous_train_continuation(source, training, references=references,
updates=8, update_rule="bp_mixed", row_weights=weights)`. Weights must be an exact
positive finite float64 vector for every admitted row, in training-then-reference
order; at most148 rows. Head-GN weights are refused. All records must still be
released same-spec TRAIN episodes. Zero weights and unrepresentable positive
normalized mass refuse before forks. Default continuation remains equal-row.

Weighted reports name `continuous_train_row_weighted_mixed_gripper_continuation_v1`.
`row_weighting` records raw values, normalized masses and row order, bound to the
existing episode/group/step provenance. `RecordedContinuousMixed` owns fixed batch
weights and includes exact `objective_row_weights` in each successful bounded
receipt. Forks copy configuration without RNG; the actor keeps its original policy.
Explicit all-ones weights preserve numerical state but identify the weighted loss.
Policy/snapshots do not retain weights. Prior returned evidence and weight-owner
changes refuse before more SGD; failed/opaque returns retain paid prefixes.

Counters/exposures remain actual rows, independent of mass. Selected successful
work adds N weight values/8N payload bytes and two source-derived native mass
admission calls (pregradient and core), with unchanged dense/gradient counts.
Facade/metadata validation, normalization arithmetic, copies, JSON and Python are
additional and included in observed time/RSS/storage. No scientific schedule or
physical benefit follows from these source-derived counts.

```text
src/adapters/continuous_train_continuation.py       existing runtime composition/provenance
src/adapters/continuous_mixed_training.py           fixed weights and bounded native receipts
tests/test_continuous_weighted_continuation.py      real updates, exposure and paid failures
```

The fixed CLI recipe and its one completed experiment are reported above. Future
experiments require their own frozen protocol. Keep all148 rows, frozen comparisons
and every negative result; do not import final/probe data or tune baselines.
[Commands, exact outcomes and limits](../artifacts/runs/weighted-mixed-continuation-20261021/RESULTS.md).

## Previous increment: corrective learnability diagnosis

`run_training_readout(..., corrective=True)` selects five fixed ordered TRAIN
groups: `corrections`, `push`, `a`, `b`, `train20`; distinct episode IDs and at most
148 rows. The four-group/130-row default and64KiB detached phase boundary remain.
All axes, initial/remainder, native conditioning and physical residuals are kept.

The existing CLI adds `--correction-readouts`, requiring retention, longer-fit,
correction-fit and diagnostics-only; exclude native-endpoint/collector/probes/
other readouts. It reconstructs accepted120 (fully charged again), measures112
before corrective updates and120 after validating the original complete scope.
No new dose, simulator scenes, labels, final/probe access or promotion.

```text
python -m scripts.push_cube_continuation_study fresh/run.json --profile bp_mixed_retention --longer-fit --diagnostics-only --correction-fit --correction-readouts
python -m pytest -q tests/test_push_cube_training_readouts.py tests/test_corrective_training_readouts.py tests/test_push_cube_continuation_study.py
python -m ruff check scripts/push_cube_training_readouts.py scripts/push_cube_continuation_study.py tests/test_corrective_training_readouts.py tests/test_push_cube_continuation_study.py
python -m ruff format --check scripts/push_cube_training_readouts.py scripts/push_cube_continuation_study.py tests/test_corrective_training_readouts.py tests/test_push_cube_continuation_study.py
python -m mypy --platform linux --follow-imports silent scripts/push_cube_training_readouts.py scripts/push_cube_continuation_study.py tests/test_corrective_training_readouts.py tests/test_push_cube_continuation_study.py
```

Scientific runs require fresh output and a separate frozen reviewed finite scope.
Both platforms pass247focused checks; six-path statics and independent actual
review pass. One fixed diagnosis
observes correctionhalfMSE .04476→.00644 but expertPush .03600→.07240 and correction
first-action .03275→.07349. Mean improvement does not establish physical success;
the accepted native result remains four failures. No new environment variable or
dependency. [Results, all costs/failures/review](../artifacts/runs/corrective-learnability-readouts-20261021/RESULTS.md).

```text
scripts/push_cube_training_readouts.py             existing detached five-group mode
scripts/push_cube_continuation_study.py            existing diagnostics-only composition
tests/test_corrective_training_readouts.py         actual numerical/isolation/failure checks
tests/test_push_cube_continuation_study.py          preserved modes and routing/cache checks
```

Extend through the existing learner/runtime; preserve unweighted defaults and
qualify mathematical changes before freezing another experiment. See
[ADR-0506](adr/ADR-0506-measure-corrective-fit-with-detached-readouts.md).

## Previous increment: corrective fit on all148 released TRAIN rows

Exact-boolean `correction_fit=False` / `--correction-fit` requires retention,
longer-fit and native-endpoint, excluding collector/readouts/probes/diagnostics-only.
The outer intake binds the entire accepted50-row correction release to its original
hash, student history, physical labels, receipts, paid work and target packet.
The existing study first reproduces accepted112+readout, then fits all50+18original
expert+80old TRAIN rows in one default8-update scope, reaching120/11016.

```text
python -m scripts.push_cube_continuation_study fresh/run.json --profile bp_mixed_retention --longer-fit --native-endpoint --correction-fit
```

Run only with a fresh output and a separately frozen reviewed budget after software
gates. Four native scenes use120, compared with accepted112; original48 traces stay
historical. No post120 gradient readout, new labels, promotion, final/probe access or
dose selection. [Protocol](../artifacts/runs/mixed-correction-fit-20261021/PROTOCOL.md).

Scoped software and the sole fixed physical run are independently accepted:
279PASS/0skip per Windows/Linux; nine-path statics pass. Push and all three Picks
fail50controls, losing112 Pick17 success. New1184SGDrow exposures and200controls/
1000knownCONTROLphysics are charged alongside reconstruction. No post120 TRAIN
readout was run. [Results, failures, costs and next action](../artifacts/runs/mixed-correction-fit-20261021/RESULTS.md).

```text
scripts/push_cube_correction_inputs.py            original release qualification
scripts/push_cube_continuation_study.py           existing study composition
tests/test_push_cube_correction_inputs.py         synthetic byte/history/release checks
tests/test_continuous_mixed_correction_fit.py     genuine148 fit and paid-prefix faults
tests/test_push_cube_continuation_study.py        old modes and corrective routing
```

Extend using the same TRAIN-only adapter and isolated frozen runners. Preserve
all labels/negative results and review any later dose or scientific protocol
prospectively. No new environment variables or dependencies.

## Previous increment: correction labels on frozen student states

Use `--push-corrections` with retention+longer-fit and no other endpoint/diagnostic/
probe flags. The accepted native path releases50provisional labels on the exact
failed112 trajectory, with0extraSGD/Pick. Expert success-only export stays unchanged;
no corrective fitting or useful acquisition claim. [API/tree/tests](push-cube-corrections.md) ·
[Commands, costs, failures and acceptance](../artifacts/runs/push-on-policy-corrections-20261021/RESULTS.md).

## Previous increment: explicit candidate112 physical endpoint (negative result accepted)

The existing study adds `native_endpoint=False` / `--native-endpoint`. It requires
`--profile bp_mixed_retention --longer-fit`, without diagnostics-only, reserved
probes or other diagnostic selections. It reconstructs the accepted fixed112
candidate and post-dose readout, requires their complete saved evidence to match,
then runs one frozen Push17 and Pick17/19/20 on112. This mode creates no extra dose,
labels or optimizer work beyond the reconstructed endpoint. Final remains absent.

```text
python -m scripts.push_cube_continuation_study fresh/run.json --profile bp_mixed_retention --longer-fit --native-endpoint
```

Requires fresh outputs, a separately frozen budget, passing focused checks and
independent review before execution. The original48 failed Push trace stays in
`after_push`; new112 evidence uses `native_push` and the three `pick` results.
Source40 comparisons retain their label; `native_endpoint_vs_mixed48` uses accepted
48 physical controls. Starting observations/settings must match, models stay
frozen, prior returns/cached controls are guarded before further scenes. Complete
negative outcomes admit the remaining fixed scenes; incomplete evidence stops.
No new dependency or configuration variable. Implementation/tests/review and
execution status are recorded in [RESULTS](../artifacts/runs/mixed-longer-native-endpoint-20261021/RESULTS.md).

173 focused checks pass on each Windows/Linux, scoped statics and independent
actual review pass. The sole fixed trial fails Push50; Pick17 succeeds41controls,
19fails50,20fails50 versus mixed48 successes16/14 on17/20 and failure50 on19.
191new controls/955known CONTROLphysics, plus paid48GN+72SGD reconstruction and
the original112 readout. No new training dose/teacher/probe/final access or retry.
Improved TRAIN fit did not establish useful acquisition. Next extend the existing
port/teacher with TRAIN-only correction queries on actual student states/history,
qualify receipts/isolation/paid failures before any frozen collection or fit;
success-only expert export and all negatives remain intact.

## Previous increment: fixed longer TRAIN fit

The existing API adds exact-boolean `longer_fit=False`; CLI `--longer-fit` requires
`--profile bp_mixed_retention --diagnostics-only`, exclusive of `--reserved-probes`
and `--training-diagnostics`. Invalid combinations refuse before IO. It reproduces
source40/2776 and original mixed48/3560, then one new64-update scope reaches
112/9832 on the identical98 TRAIN rows and one detached post-dose readout.
Source40/candidate48 remain exact. Native clocks/receipts/counters/objective and
all paid prior reports must validate before more work. No final/probe data enters.

Command shape (fresh existing folder/outputs and a new prospective budget required;
the recorded study allowance is already spent):

```text
python -m scripts.push_cube_continuation_study fresh/run.json --profile bp_mixed_retention --diagnostics-only --longer-fit
```

Historical `after_push` belongs to48's failed trace, not112; no native scene runs
in this mode. No learner is exported/promoted. Source reconstruction is paid again
(48GN+original8SGD), then64SGD6,272 exposures plus one post-readout4grad98rows/
12forwards294rows. No new optimizer, labels, initialization, fit, RNG or dependency.
The accepted48 readout is reused; stage-local `compare_fit.py` performs only fixed
saved scalar deltas, all groups/axes/first-remainder/metrics. Native BCE/mixed loss
is distinct from comparable physical normalized half-MSE.

```text
src/adapters/continuous_train_continuation.py       explicit mixed admission1..64
scripts/push_cube_continuation_study.py             existing fixed study composition
tests/test_continuous_mixed_longer_continuation.py  genuine bounded64/isolation/faults
tests/test_push_cube_continuation_study.py          preserved modes and routing guards
artifacts/runs/mixed-longer-train-fit-20261021/compare_fit.py  pure saved scalar analysis
```

```text
python -m pytest -q tests/test_continuous_mixed_longer_continuation.py tests/test_continuous_train_continuation.py tests/test_continuous_mixed_continuation.py tests/test_push_cube_continuation_study.py
python -m ruff check src/adapters/continuous_train_continuation.py scripts/push_cube_continuation_study.py tests/test_continuous_mixed_longer_continuation.py tests/test_push_cube_continuation_study.py artifacts/runs/mixed-longer-train-fit-20261021/run_check.py artifacts/runs/mixed-longer-train-fit-20261021/run_tests.py artifacts/runs/mixed-longer-train-fit-20261021/compare_fit.py
python -m ruff format --check src/adapters/continuous_train_continuation.py scripts/push_cube_continuation_study.py tests/test_continuous_mixed_longer_continuation.py tests/test_push_cube_continuation_study.py artifacts/runs/mixed-longer-train-fit-20261021/run_check.py artifacts/runs/mixed-longer-train-fit-20261021/run_tests.py artifacts/runs/mixed-longer-train-fit-20261021/compare_fit.py
python -m mypy --platform linux --follow-imports silent src/adapters/continuous_train_continuation.py scripts/push_cube_continuation_study.py tests/test_continuous_mixed_longer_continuation.py tests/test_push_cube_continuation_study.py artifacts/runs/mixed-longer-train-fit-20261021/run_check.py artifacts/runs/mixed-longer-train-fit-20261021/run_tests.py artifacts/runs/mixed-longer-train-fit-20261021/compare_fit.py
```

193PASS/0skip per Windows/Linux, scoped statics and independent actual review
pass. Push TRAIN half-MSE .3482→.0360, initial gripper error ~+2→+.07566;
all three old group means worsen. No physical success or CPC advantage follows.
Why this: extend existing conventional learning to address the measured fit gap
before another algorithm. Next implement an explicit112 native-endpoint mode for
one Push17 plus Pick17/19/20, qualify routing/isolation, freeze/review its four-scene
budget before execution; no further training selected from outcomes.
[Exact commands, costs, all endpoints, failures and review](../artifacts/runs/mixed-longer-train-fit-20261021/RESULTS.md).

## Previous increment: remaining learnability on reserved resets

The ordinary study API adds `reserved_probes: bool = False`. Enable it only with
`profile="bp_mixed_retention"` and `diagnostics_only=True`; invalid flag types and
modes refuse before IO. It runs the existing private one-update probe at source40
and mixed48, reusing qualified reserved23/24 exports and original TRAIN17/19/20
score-only episodes. New input qualification does not grant collection authority.
Only probe_train23 updates the disposable learner. Probe_test24 stays score-only,
final is unavailable, and no adapted learner is returned or promoted.

```text
scripts/push_cube_continuation_study.py         fixed opt-in study composition
scripts/push_cube_reserved_probe_inputs.py     fixed original reserved input intake
tests/test_continuous_probe_mixed.py           genuine mixed isolation/score/faults
tests/test_push_cube_reserved_probe_inputs.py  synthetic byte/role/history refusals
tests/test_push_cube_continuation_study.py     preserved routing plus opt-in guards
```

Command shape, requiring an existing output folder, four fresh reserved paths
and a separately frozen compute budget (the recorded study is already spent):

```text
python -m scripts.push_cube_continuation_study fresh/run.json --profile bp_mixed_retention --diagnostics-only --reserved-probes
```

Input files are fixed by digest, role, identity, complete decoded payload and
executed history. No new dependency or product environment variable. Both original
source and whole mixed continuation must reproduce accepted evidence; source
reconstruction, probe updates and all diagnostics are charged. No physical scenes
run in this mode. The full reports preserve endpoints, per-axis physical errors,
native objective tags, receipts/clocks/partial work and all comparison directions.
The returned original plan is checked before subsequent work. Source/candidate
states/objectives differ; gain differences are descriptive, not causal evidence.

Linux143focused checks pass; Windows134unchanged passes plus9repaired passes,
with original9failure/source/freeze/receipts preserved. Scoped statics and
independent actual review pass. Both private probes improve fresh imitation,
while mixed's old-task error grows on allthree readouts. No physical task success,
CPC advantage or broad readiness is demonstrated. B19readout uses original22rows,
separate from50row continuation corrections. Combined fit+probe flags were not
separately numerically exercised; the recorded protocol selected probes only.

```text
python -m pytest -q tests/test_continuous_probe_mixed.py tests/test_push_cube_reserved_probe_inputs.py tests/test_push_cube_continuation_study.py
python -m ruff check scripts/push_cube_continuation_study.py scripts/push_cube_reserved_probe_inputs.py tests/test_continuous_probe_mixed.py tests/test_push_cube_reserved_probe_inputs.py tests/test_push_cube_continuation_study.py
python -m ruff format --check scripts/push_cube_continuation_study.py scripts/push_cube_reserved_probe_inputs.py tests/test_continuous_probe_mixed.py tests/test_push_cube_reserved_probe_inputs.py tests/test_push_cube_continuation_study.py
python -m mypy --platform linux --follow-imports silent scripts/push_cube_continuation_study.py scripts/push_cube_reserved_probe_inputs.py tests/test_continuous_probe_mixed.py tests/test_push_cube_reserved_probe_inputs.py tests/test_push_cube_continuation_study.py
```

Then-next extension (now completed above): allow explicitly selected mixed TRAIN continuation a bounded longer
fixed dose, preserving existing SGD math/default8/commonhead8, and qualify source/
actor/receipt/cost/partial-work guards before one prospective TRAIN-only fit study.
Prior TRAIN underfit justifies this conventional learning repair; no new optimizer,
probe/final-based selection, native work or performance benefit is implicit.
[Exact protocol, all results/costs/failures and independent acceptance](../artifacts/runs/mixed-remaining-learnability-20261021/RESULTS.md).

## Previous increment: optional TRAIN fit readouts

The existing driver accepts exact boolean API arguments `training_diagnostics`
and `diagnostics_only`. Enabling readouts diagnoses every Push/A/B/TRAIN20 row on
source40 and mixed48 using the native objective and separately labeled physical
normalized half-MSE. Only the detached diagnostic owner evaluates gradients;
source and actor remain exact, with paid failures and prior evidence retained.
Diagnostics-only requires the retention profile and adds zero native scenes.
The older profiles/default remain available with both flags false.

```text
scripts/push_cube_continuation_study.py     opt-in routing and original fixed study
scripts/push_cube_training_readouts.py     bounded TRAIN-only detached diagnostics
tests/test_push_cube_training_readouts.py  native math/isolation/paid fault checks
tests/test_push_cube_continuation_study.py preserved routing plus new flag guards
```

Example command shape (requires a fresh destination and a new prospective budget;
the recorded scientific invocation is already spent):

```text
python -m scripts.push_cube_continuation_study fresh/run.json --profile bp_mixed_retention --training-diagnostics --diagnostics-only
```

This command reconstructs the accepted checkpoints and pays their optimizer costs
again; read-only diagnostics do not remove reconstruction cost. No new dependency
or environment variable. Model/native/memory/thread/time caps are in the protocol.

```text
python -m pytest -q tests/test_push_cube_training_readouts.py tests/test_push_cube_continuation_study.py
python -m ruff check scripts/push_cube_training_readouts.py scripts/push_cube_continuation_study.py tests/test_push_cube_training_readouts.py tests/test_push_cube_continuation_study.py
python -m ruff format --check scripts/push_cube_training_readouts.py scripts/push_cube_continuation_study.py tests/test_push_cube_training_readouts.py tests/test_push_cube_continuation_study.py
python -m mypy --platform linux --follow-imports silent scripts/push_cube_training_readouts.py scripts/push_cube_continuation_study.py tests/test_push_cube_training_readouts.py tests/test_push_cube_continuation_study.py
```

118focused checks/platform, scoped statics and independent actual review pass.
The sole fixed diagnosis finds improved mean Push fit, near-maximal initial Push
gripper error and worse fit in all three old groups. No new native success or CPC
benefit follows. Next compose the already accepted reserved23/24 probe API after
checking mixed-policy compatibility and freezing costs; no new collector, reused
TRAIN-as-probe data or extra optimizer dose selected from test outcomes.
[Protocol, literal commands, results, costs and review](../artifacts/runs/push-train-fit-diagnosis-20261021/RESULTS.md).

## Historical original head-GN study

The ordinary fixed study driver composes the existing source stream/acquisition,
private continuation and native ports in process. It requires the six original
qualified cached receipts and the accepted 18-row Push supervision export. Inputs,
seeds, labels, dose and metrics are fixed; this is not a tuning CLI or deployer.
No new dependency or environment variable is introduced. Use the pinned optional
ManiSkill environment and prospective resource limits in the linked protocol.

```text
scripts/push_cube_continuation_study.py         fixed in-process study and frozen Push return
tests/test_push_cube_continuation_study.py      controlled helper/receipt/routing checks
artifacts/runs/push-cube-learned-continuation-20261021/  protocol, commands, reports, review
```

The recorded command is already spent; do not rerun it as a documentation check.
The module entry point is `python -m scripts.push_cube_continuation_study <fresh-output.json>`;
the exact pinned WSL invocation and limits are in repair-commands.json. It reserves
four fresh output paths. Each opaque stage's paid report is held and checked before
more work; corrupted/replaced prior evidence is refused and preserved alongside
the original capture. Failed work cannot release a learner or silently restart.

Observed and independently accepted: 22 focused checks pass on both Windows/Linux,
scoped AST/Ruff/format/Linux-platform mypy pass; the original20pass/2fail Windows
cohort and prospective repair remain recorded. Tests use literal state/fake IO,
zero genuine model initialization/forward/optimization or SDK work.

The one native study is **negative for Push acquisition**: before/after both fail
in50controls. Old Pick17/19/20 still succeed in17/37/20controls, versus reused
accepted source17/20/20. Source reconstruction plus continuation costs56GN/
3680row exposures/224SVDsolves; native174controls/870knowncontrolphysics. This is
neither matched compute nor generalization/recurrence/safety/circadian evidence.
All final/probe/guard roles remain unavailable; no candidate promotion occurs.

Why this: existing APIs already provide the needed continuation. The actual gap
was physical learned-task evidence, not another snapshot/loader API. B references
keep actual executed history when their separate released correction targets enter
the explicitly named derived supervision packet; original evidence remains intact.

```powershell
python -m pytest -q tests/test_push_cube_continuation_study.py
python -m ruff check scripts/push_cube_continuation_study.py tests/test_push_cube_continuation_study.py
python -m ruff format --check scripts/push_cube_continuation_study.py tests/test_push_cube_continuation_study.py
python -m mypy --platform linux --follow-imports silent scripts/push_cube_continuation_study.py tests/test_push_cube_continuation_study.py
```

Original next extension (now implemented; current next action is above): add an
explicit private mixed-objective BP continuation using the
existing XYZ-MSE/gripper-BCE math, keeping the common-MSE/head-GN default, source
and actor intact. Test saturated endpoint correction and cost/isolation first;
freeze a separate small protocol before another learner/native experiment.
[Results, all commands/costs/failures, diagnosis and review](../artifacts/runs/push-cube-learned-continuation-20261021/RESULTS.md).
