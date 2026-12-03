# Private return through the frozen PickCube rollout

2026-11-09 · R2.1-CTRL.RETURN.READOUT · [Issue #479](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/479#issuecomment-6741375773)

The prior #478 turn was progress. The new integration fixture connects its
guarded `before_probe`, `after_probe` and `after_return` callbacks to the
existing `run_frozen_rollout`. No production change was needed. Each phase
uses the same TS12 resets in order, old TRAIN 17, score-only probe TRAIN 23,
and probe TEST 24. The test runs BP, PC, neutral CPC and active CPC, and adds
one active-CPC failure on the last close. Scenes are deterministic doubles.

Each case starts with one two-row fixture warm-up. The probe consumes only
the two reserved probe TRAIN rows, then the private return consumes only the
same two old TRAIN rows used for warm-up. The fresh test rows stay score-only.
Both private stages record one paid receipt, zero replay, and their original
local clock progression. The nine frozen rollout calls per case consume two
commands each and record zero optimizer work. Scripted zero-return scores do
not prevent the return. The guarded callbacks leave the source unchanged and
release the borrowed learners. The injected final close failure leaves the
readout incomplete and preserves the two private paid receipts.

## Executed checks and costs

From physical `D:\Dev\Repositories\Circadian`, with process-local `TEMP`,
`TMP`, `TMPDIR` and tool caches on D:, local `.venv`, and one BLAS/OMP thread.

```powershell
$run = 'import subprocess, sys, time; t=time.perf_counter(); status=subprocess.run([sys.executable, *sys.argv[2:]], timeout=int(sys.argv[1])).returncode; print(f"Fixture wall {time.perf_counter()-t:.3f}s"); sys.exit(status)'
$f = 'tests/test_continuous_return_frozen_rollout.py'
python -c $run 45 -m pytest -q -p no:cacheprovider $f
python -c $run 30 -m pytest -q -p no:cacheprovider --basetemp D:\Dev\_Temp\circadian-479-fixture-final $f
python -m ruff format --check $f
python -m ruff check $f
python -m mypy --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-479 $f
python -m mypy --platform linux --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-479-linux $f
git diff --check -- src/adapters/continuous_probe.py src/adapters/continuous_nearest_return.py scripts/maniskill_continuous_smoke.py
```

The first fixture invocation ended with four passes and one failure in
13.548 seconds. The fake environment held an exception object whose traceback
kept the borrowed learner alive. Both paid receipts and the failure report
were already verified. Raising a fresh exception fixed the test fixture.
The final invocation passed all five in 13.509 seconds. Scoped Ruff, both
mypy targets and diff passed. Independent source review accepted the
composition and fixture evidence.

Each invocation used five H2 initializations, 160 initialized normal values,
15 two-row updates including warm-up, and 45 fake resets and close attempts
with 90 returned controls and predictions. The last close returned an error.
Each invocation wrote 45 synthetic reports. The final output is 397,093 B,
with largest file 9,178 B, in `D:\Dev\_Temp\circadian-479-fixture-final`.
The first output is 397,098 B in `D:\Dev\_Temp\pytest-of-Avery\pytest-56`.
No solver, teacher, original data, simulator, final evaluation, full suite,
clean clone, CI, release run or scientific artifact was used.

## Next action

The composed software path is ready for study preparation. The successful
old PickCube evidence in #410 is conventional BP; the existing PC/CPC native
smoke demonstrates execution of a frozen policy. A common qualified learned
starting point for four families has not been established by this fixture.
Reconcile the fixed TRAIN 17 starting point in `run_learning_rollout` with
the accepted #410/#411/#413/#432 summaries. Determine whether a saved matched
old-reset cohort can be reused, or freeze one bounded warm-source
qualification before any private native comparison. A source miss cannot
count as forgetting or recovery. Parents #18/#21/#23/#33 remain open.
