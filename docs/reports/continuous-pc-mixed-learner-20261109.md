# Mixed binary-gripper updates in continuous PC and CPC

2026-11-09 · R2.1-CTRL.WARM.LEARNER · [Issue #481](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/481)

The prior #480 turn verified the shared BP/PC task loss and bounded inference.
The owned learner now selects that energy when its existing base policy
declares `binary_gripper_axis`. No serialized policy field was added. The
learner still validates exact endpoint labels before inference. Its current
momentum, wake and gating logic applies to the returned mixed-energy partials.

```python
base = ContinuousBCPolicy(spec, binary_gripper_axis=3)
learner = NumpyContinuousPCLearner(ContinuousPCPolicy(base))
result = learner.train_batch_with_work(features, targets)
```

Mixed updates and admitted failures report the distinct mixed PC energy ID.
An inference result carrying the wrong ID is refused before any proposal.
A failure after a proposal retains observed work and leaves the original
parameters, momentum, counters and wake state in place. The disposable probe
and return use the correct ID in their delayed receipts. The frozen rollout
and readiness reporting identify the actual source energy. Target-free
physical predictions keep their existing bounds and mapping. The older
default MSE, learned-robot training admission and BP-only mixed corrective
contracts retain their existing behavior.

## Executed checks

From physical `D:\Dev\Repositories\Circadian` with the local `.venv`, one
BLAS/OMP thread and process-local `TEMP`, `TMP`, `TMPDIR` and caches on D:.

```powershell
$run = 'import subprocess, sys, time; t=time.perf_counter(); status=subprocess.run([sys.executable, *sys.argv[2:]], timeout=int(sys.argv[1])).returncode; print(f"Fixture wall {time.perf_counter()-t:.3f}s"); sys.exit(status)'
python -c $run 35 -m pytest -q -p no:cacheprovider tests/test_continuous_pc_mixed_learner.py tests/test_numpy_continuous_pc.py tests/test_continuous_cpc.py
$files = 'src/adapters/numpy_continuous_pc.py', 'src/adapters/continuous_probe.py', 'src/adapters/readiness_step_diagnostics.py', 'scripts/maniskill_continuous_smoke.py', 'tests/test_numpy_continuous_pc.py', 'tests/test_continuous_pc_mixed_learner.py'
python -m ruff format --check @files
python -m ruff check @files
python -m mypy --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-481 @files
python -m mypy --platform linux --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-481-linux @files
git diff --check -- @files
```

91 cases passed in 3.563 seconds. Nine new cases covered exact BP prediction
parity at shared initialization, PC/neutral/active update parity with the
reviewed energy and existing wake rule, invalid role and label refusal,
two late failure paths, private receipts and one two-control fake frozen
scene. The new cases used 12 tiny initializations, 184 normal values and
eight numerically admitted two-row update attempts, six of which published.
Three additional bounded inference calls checked the native results against
the pure core. The old test for refusal of a valid mixed policy was narrowed
prospectively to reject corrupted nested fields, since valid opt-in admission
is the requested change. Draft test formatting was corrected before execution.
Ruff, Windows and Linux-target mypy and scoped diff passed. Independent
source review accepted the native and downstream objective boundaries.

No original model/data, numerical solver, simulator, final evaluation,
scientific experiment, full suite, CI or release check ran. The earlier
successful mixed BP source and the negative shared MSE observations remain
separate. Common native warm success and circadian benefit are unverified.

Next extend the existing `run_continuous_learnability` and learned-robot TRAIN
admission for a fixed mixed A-only warm protocol. Verify each family's energy
ID in the paid packet and frozen report, and keep BP-only correction and
Gauss-Newton modes separate. Freeze any native case before running it. Parents
#18/#21/#23/#33 remain open.
