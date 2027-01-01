# Bounded coupled latent inference

Run the fixed local trace:

```powershell
python -m scripts.run_coupled_inference
```

It prints one fixed-step PC update, early-stop PC/neutral-CPC updates and guarded
fallback PC/neutral-CPC updates from exact shared tensors. This is an engineering
control with training data only. It does not measure speed or learning benefit.
R1.5's declared allocated-time comparison is now accepted in a separate
[engineering-preset study](reports/engineering-preset-comparison-20261017.md).
The original failed timing studies remain failed; general benefit is unresolved.

The retained trace has fixed PC energy `.616200` after six latent steps, early
PC/neutral-CPC energy `.643086` after two, and fallback energy `.660378` after
zero accepted steps. Early stopping gives a less-relaxed training energy here;
the lower evaluation count is not evidence of equal-quality efficiency.

## Policy and native calls

### Recurring stream integration

```powershell
python -m scripts.run_coupled_inference --stream
```

This fixed engineering demo uses the existing delayed attribution stream:
seed23, A6/B6/A6, eight rows per wake, label delay2, checkpoints0/6/12/18.
PC, neutral CPC and active CPC share original initialization and policy
`CoupledInferencePolicy(min_steps=2, gradient_tolerance=1.0)`, cap4/rate.2,
parameter rate.03. The tolerance comes from the original engineering example;
it was not selected from these final scores. BP's accepted baseline is retained
without retraining. This is not a matched-compute comparison.

Each original18update session starts before learner work and shares the global
30second deadline/RSS ceiling. Final64A/64B readouts occur after all18 wakes in
each case. Failures preserve completed update charges and partial final scoring;
unknown native attempts/costs remain null. Source learners stay unchanged. The
CLI prints incomplete results and exits1; the original no-argument trace keeps
its call shape and output. PC/neutral semantic parity is required for completion.

The report includes signed BCE acquisition/retention/return differences, whose
formulas are frozen in the [small native protocol](../artifacts/runs/r15-bounded-stream-20261017/PROTOCOL.md).
New-B gain uses B6−B12, distinct from the older shift report's B0−B12. Positive
gain is better; positive old-A loss or return gap is worse. Endpoints can show
further fitting without proving useful skill or recovery.

`build_learner(..., inference_policy=policy)` now accepts an independently owned
policy for ordinary/tracked PC and CPC. Invalid/corrupted policies, minimum>4,
and policies supplied to BP fail before native construction. `None` preserves
the old fixed loop and constructor arguments. Generic training receipts expose
energy, not inference counters: the demo reports those costs as unavailable.
The saved native qualification separately instruments returned diagnostics,
candidate checks, norms/comparisons, predictions and whole observed overhead.

Why this: reuse the existing runner, factory and numerical kernel for a small
runnable integration. The separate matched-time runner already exists; both
its10ms and30ms qualifications failed, with adaptive updates reaching cap6.
This demo neither repairs those failures nor closes R1.5b or establishes savings.

```python
from src.core.coupled_inference import CoupledInferencePolicy

policy = CoupledInferencePolicy(
    min_steps=2,
    gradient_tolerance=1e-5,
    relative_energy_tolerance=None,
)
result = model.train_epoch(
    X_train, y_train, learning_rate=0.01,
    inference_steps=6, inference_learning_rate=0.1,
    inference_policy=policy,
)
print(result.inference)
```

Both coupled PC and CPC accept the keyword-only, per-call policy. Without it,
`inference_steps` remains the exact fixed count and `result.inference` is `None`.
With it, that argument is the hard proposal cap. Model initialization, objective,
precisions, parameter updates and target-free prediction are unchanged.

`CoupledInferencePolicy` is frozen and validates native integer `min_steps` in
1–10000 and optional native finite nonnegative tolerances. `None` disables a
criterion; both `None` means guarded cap-only inference. The call requires a
native integer cap in 1–10000, minimum no greater than cap, and positive finite
native inference rate. Booleans and NumPy scalar controls are refused. Policy
validation runs again on use. All arrays retain existing float64/shape/finite
rules and binary training targets must lie in `[0,1]`.

## Exact stopping and fallback behavior

The pure `infer_coupled` kernel holds parameters, input, training targets and
precisions fixed. It initializes owned hidden latents from target-free
feedforward values and evaluates the existing coupled energy. Every proposal
simultaneously updates all latents from the same accepted evaluation's partials.

1. Reject nonfinite latent proposals before evaluation.
2. Evaluate a finite candidate. A numerical evaluation failure or **any** finite
   energy increase rejects that candidate. There is no line search or retry.
3. Accept a finite candidate with nonincreasing energy.
4. After at least `min_steps` accepted updates, check gradient infinity norm
   first, then relative energy drop. Reaching the cap gives `max_steps`.

The residual is the maximum absolute latent partial across every hidden layer,
including the energy kernel's `1/B` batch normalization. It is a stationarity
residual, not the hidden prediction-error norm. Relative energy drop is
`(old_energy-new_energy)/max(1,abs(old_energy))`. Thresholds use `<=`; if both
criteria hold, the reason is `gradient_tolerance`. Equal finite energies are
accepted, so exact or rounded plateaus can trigger the energy criterion.

On an unsafe proposal, return the last accepted latent/evaluation pair with
`used_fallback=True` and reason `nonfinite_candidate`, `numerical_failure` or
`energy_increase`. Safety overrides the minimum: zero accepted steps is possible.
An invalid or numerically invalid **initial** problem has no valid fallback and
raises. Schema/programmer `ValueError` is not converted to a numerical fallback.
The inputs are borrowed and must be quiescent; output arrays are owned. This is
a synchronous numerical boundary, not concurrent or untrusted execution.

Why this: a bounded proposal that worsens the represented energy should not
replace a valid state. Returning the last accepted state supplies an explicit,
budgeted fallback without hidden extra iterations or learning-rate tuning.
Strict rejection can also respond to floating-point rounding; it is not a proof
of convergence or a guarantee that the minimum is always reached.

Native training uses the returned state's gradients for the ordinary atomic
parameter step. CPC chemistry/gates use that same returned state, including a
feedforward fallback. A valid fallback can therefore still produce a parameter
update. Candidate parameter energy/finite checks and CPC chemistry checks must
all pass before publication; failure leaves all committed model fields intact.
An energy-nonincreasing latent prefix does not guarantee parameter-step descent.

## Work diagnostics and state boundaries

`result.inference` is an immutable scalar diagnostic with:

- `attempted_steps`, `accepted_steps`, `reason`, `used_fallback`;
- `energy_evaluations`: initial plus every attempted candidate evaluation,
  including a candidate evaluation that fails;
- `gradient_norm_evaluations`: initial norm plus one for every accepted step;
- `energy_comparisons`: one proposed-versus-current monotonicity comparison per
  successfully evaluated candidate, including a rejected energy increase;
- initial/final energy and final latent gradient infinity norm.

Gradient/relative-energy threshold comparisons and relative-drop arithmetic are
not separately counted by `energy_comparisons`. These counters identify kernel,
norm and monotonicity work; they do not enumerate every scalar stopping operation.

Stopping reuses the accepted evaluation; it adds norm reductions/comparisons,
not an extra gradient kernel solely for stopping. Parameter candidate validation
adds one more energy/gradient evaluation **outside** these inference counts.
The fixed path performs `inference_steps+1` inference evaluations and one parameter
candidate evaluation. Counters are neither FLOPs nor measured time savings.
Any future comparison must include these reductions, comparisons, initialization,
candidate validation and other orchestration overhead.

The native policy is per training call, so native snapshot format/state is
unchanged. `CoupledLearner(..., inference_policy=policy)` owns a copied fixed
adapter policy and copies it again when forking. Restoring a native snapshot
does not replace adapter settings, budgets or authority. The established
`TrainingDiagnostic` port still returns only its native energy; detailed
inference work is available from direct native training results. No durable
decoder, promotion criterion or new runtime resource guarantee is introduced.

Only currently available training-role labels may enter inference/stopping. Final
evaluation data must remain outside it. Inference is not performed at prediction
time by the existing target-free classifier.

## Modules and checks

```text
src/core/coupled_inference.py                 policy, guarded pure inference, counters
src/core/coupled_predictive_coding.py         optional per-call PC integration
src/core/coupled_circadian_predictive_coding.py shared CPC inference and atomic wake
src/adapters/coupled_learners.py              owned fixed adapter policy and forks
scripts/run_coupled_inference.py              fixed five-update engineering trace
tests/test_coupled_inference.py               independent exact stopping/fallback controls
tests/test_coupled_inference_integration.py   native parity, chemistry, ownership and failures
tests/test_coupled_inference_cli.py           actual CLI and scalar work records
```

```powershell
python -m pytest -q tests/test_coupled_inference.py tests/test_coupled_inference_integration.py tests/test_coupled_inference_cli.py
python -m ruff check src/core/coupled_inference.py src/core/coupled_predictive_coding.py src/core/coupled_circadian_predictive_coding.py src/adapters/coupled_learners.py scripts/run_coupled_inference.py tests/test_coupled_inference.py tests/test_coupled_inference_integration.py tests/test_coupled_inference_cli.py
python -m ruff format --check src/core/coupled_inference.py src/core/coupled_predictive_coding.py src/core/coupled_circadian_predictive_coding.py src/adapters/coupled_learners.py scripts/run_coupled_inference.py tests/test_coupled_inference.py tests/test_coupled_inference_integration.py tests/test_coupled_inference_cli.py
python -m mypy --follow-imports=silent --no-incremental --no-sqlite-cache --cache-dir=NUL src/core/coupled_inference.py src/core/coupled_predictive_coding.py src/core/coupled_circadian_predictive_coding.py src/adapters/coupled_learners.py scripts/run_coupled_inference.py tests/test_coupled_inference.py tests/test_coupled_inference_integration.py tests/test_coupled_inference_cli.py
```

The CLI sets OMP/MKL/OpenBLAS threads to one before NumPy imports. No dependency
or persisted environment configuration is added. The separate accepted comparison
retains all seeds, original failures and stopping/instrumentation overhead.
Its quality interval crosses0; no large sweep or threshold tuning on final
scores is authorized by these engineering checks or saved comparison.

## Stopping cost on deeper recurring streams (#723)

**No residual run stopped early.** All 162 residual updates hit the
six-step cap without meeting the threshold. Their parameter paths,
diagnostics and scores matched fixed six exactly. Switching to two steps
saved four latent proposals per update and changed no final accuracy.
Six steps reduced binary cross-entropy (BCE) on both contexts for seeds
113 and 127 and increased it on both for seed 109.

The [frozen comparison](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/723#issuecomment-8274905002)
used a 2 → 12 → 8 → 1 network with six updates on A, six on B and six
back on A. All arms received the same eight rows per update within a seed.
The residual criterion compared energy drop divided by the larger of one
and the absolute previous energy to 0.001 from step two onward. All arms
retained the same fallback guard. No fallback occurred.

### Final accuracy and BCE

Each accuracy cell gives correct predictions out of 64 held-out rows after
the return to A. Neutral CPC matched PC at every update and checkpoint.
The six-step columns also give the residual result.

| Model | Seed | A correct | B correct | A BCE, 2 | A BCE, 6 | B BCE, 2 | B BCE, 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PC and neutral CPC | 109 | 27 | 6 | 0.7589804 | 0.7592756 | 0.8644968 | 0.8666625 |
| PC and neutral CPC | 113 | 53 | 45 | 0.5975530 | 0.5940882 | 0.6223282 | 0.6217762 |
| PC and neutral CPC | 127 | 48 | 40 | 0.6033415 | 0.6013406 | 0.6252480 | 0.6239984 |
| Gated CPC | 109 | 27 | 6 | 0.7597379 | 0.7599885 | 0.8660297 | 0.8680611 |
| Gated CPC | 113 | 53 | 45 | 0.6004005 | 0.5971192 | 0.6244664 | 0.6239244 |
| Gated CPC | 127 | 47 | 40 | 0.6064505 | 0.6045460 | 0.6244636 | 0.6232539 |

### Work and timing

Each row covers 54 updates **per method**. Every proposed latent step was
accepted and compared once. Each latent energy evaluation had one gradient
norm evaluation. Parameter checks added 54 energy evaluations per cell.

| Schedule | Latent steps | Latent energies | PC ms | Neutral CPC ms | Gated CPC ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed two | 108 | 162 | 21.2635 | 20.0529 | 20.5171 |
| Fixed six | 324 | 378 | 34.0798 | 35.7831 | 35.7976 |
| Residual | 324 | 378 | 34.9825 | 34.6932 | 35.3943 |

One CPU run measured time inside guarded training calls. Detached scoring
ran only after training, with 216 forwards at updates 0, 6, 12 and 18.
The complete run recorded 486 updates, 3,888 training row visits, 2,268
latent proposals and 3,240 energy evaluations including candidate checks.
Elapsed time was 0.406 s with a sampled process peak of 40,513,536 bytes.
These three paired seeds test fixed exposure. Timing variation, equal-time
quality and learned initialization remain open. No threshold was retuned.

## Checking phase work for a future comparison (#842)

Use `scripts.check_coupled_stopping_work.compare_phases` on two completed
training traces before looking at scores. Declare the fixed count in advance.
The #723 fixed arms use `fixed2` and `fixed6`. The checker also accepts
`fixed3`, `fixed4` and `fixed5` for designing a separate comparison. The
`residual` arm assumes the original minimum of two, maximum of six and
relative energy tolerance of 0.001. Each trace carries its model seed, method,
initial parameter digest, ordered (context, unique batch ID) pairs and one
`CoupledInferenceDiagnostics` per completed update. The caller binds those
IDs to the same eight-row batches, settings and role assignments in both arms.
The IDs and diagnostics alone cannot authenticate the underlying arrays or
reconstruct intermediate energy drops.

For the 2 → 12 → 8 → 1 geometry, latent initialization costs 120 dense
multiply-accumulates (MACs) per row. Each energy and gradient evaluation
costs 360. A successful update with k accepted steps uses one initial
evaluation, k proposals and one parameter candidate check. Its cost is
8 × (120 + 360 × (k + 2)) MACs. The checker reuses the
[fixed-work derivation](coupled-attribution.md) and compares each six-update
phase separately. A fallback withholds the phase MAC total because a failing
evaluation may be incomplete. Attempted work and refusal counters remain visible.

`comparison.matched` requires equal dense MACs, gradient norm counts and
energy comparisons across both arms in each phase. Check
`pair.residual.early_stops` in each of `comparison.phases` to see whether
the criterion actually saved steps. A tolerance hit on step six counts as
convergence with no savings. `pair.cap_only` marks six unconverged cap hits.
Fixed counts carry no convergence requirement. The residual arm also computes
a relative drop at every accepted step from two onward, reported separately.
Matching dense work leaves those operations, memory traffic, orchestration
and elapsed time outside the equality claim.

As a synthetic example, residual counts 2, 6, 3, 5, 4, 4 sum to the same
24 steps as six fixed-four updates. Both require 109,440 dense MACs in that
phase. The residual arm also performs 18 tolerance checks. If the counts
instead average two on A, six on B and four on the return to A, the final
total still agrees but the first two phases fail. These examples use invented
diagnostics. The historical #723 schedules, cap hits and results stand as
reported. A prospective comparison must retain mismatched pairs and failures
and predeclare its schedules before observing any outcomes.

### Which residual traces can the endpoints rule out? (#948 and #1054)

A **miss** means the relative drop exceeded `0.001` and the loop could
continue. Equality stops the loop. The checker asks whether the recorded
endpoints allow every required miss within one update.

Let `k` count accepted steps and `m` count the checks that had to miss.
The first check follows step two. A hit at step six still counts as a
tolerance stop, even though it saves no proposals.

| Reported outcome | Checks that had to miss |
| --- | --- |
| Tolerance hit | All eligible checks before the hit, `k - 2` |
| Cap without convergence | Every check from step two through six, five misses |
| Safety fallback | Every eligible accepted step before rejection, `max(0, k - 1)` |

A rejected proposal consumes work but adds no residual check. A first hit
at step two requires no misses. Fixed-count traces have no residual rule.

Consider a synthetic `max_steps` record with six accepted steps and energy
falling from `0.0015` to `0`. One eligible drop could exceed `0.001`, but
the five required drops would together exceed the entire decrease. The
checker rejects the record even though it passes the single-miss bound.

**Why the bound works.** For finite, nonnegative binary64 energies, the
accepted sequence never increases. Its exact decreases telescope to the
initial energy minus the final energy. The first guard uses that whole
decrease as an upper bound on any one drop. For `m >= 2`, at least one of the
required misses has an exact drop at most
`(initial_energy - final_energy) / m`, even if step one consumed part of
the decrease.

The checker takes the exact difference of the saved endpoints as fractions
and divides by `m` before rounding to binary64. It then divides the rounded
drop by `max(1.0, final_energy)`. This divisor is no larger than the actual
step's divisor. Both roundings preserve the upper bound, including at ties
and for subnormal values. A bound at or below the tolerance rules out the
record because that check would have stopped the loop.

Passing leaves the hidden sequence unknown. This necessary check applies
only to prospective work comparisons. It changes no learner, tolerance,
work charge or historical #723 result.
