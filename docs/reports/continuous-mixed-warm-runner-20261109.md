# Mixed binary-gripper loss in the shared TRAIN runner

2026-11-09 · R2.1-CTRL.WARM.RUNNER · [Issue #482](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/482)

The existing TRAIN runner now admits axis-3 mixed PC, neutral CPC and active
CPC with A-only updates and executed PickCube TS12 history. This uses the
existing BP task likelihood and each family's own update rule. The existing
BP-only correction and head Gauss–Newton paths retain their admission rules.
The new path refuses replay, probes, stage-balanced packets and other history
recipes. It checks the CLI request before reading teacher files.

The shared stream pays for A updates and measures B separately in read-only
residual and conditioning panels. The runner checks the mixed energy ID on
paid packets and native update diagnostics, then checks it on the frozen
readout. Work reports distinguish training rows, diagnostic rows and mixed
loss row evaluations. The new path reports both the PC training energy and
the shared task objective so they can be compared at their respective levels.

The existing CLI accepts `--binary-gripper --a-only-control --taskspace-history
executed --readiness-teachers` with `--learner-family bp`, `pc`, `neutral-cpc`
or `active-cpc`. Teacher paths, the output path and the update dose belong in
the run protocol.

## Executed checks

From physical `D:\Dev\Repositories\Circadian`, with process-local `TEMP` and
`TMP` set to `D:\Dev\_Temp`, `PYTHONDONTWRITEBYTECODE=1` and BLAS/OMP/MKL
thread counts set to one. Commands use the checkout's `.venv`.

```powershell
$run = 'import subprocess, sys, time; t=time.perf_counter(); status=subprocess.run([sys.executable, *sys.argv[2:]], timeout=int(sys.argv[1])).returncode; print(f"Fixture wall {time.perf_counter()-t:.3f}s"); sys.exit(status)'
.\.venv\Scripts\python.exe -c $run 35 -m pytest -q -p no:cacheprovider tests/test_continuous_mixed_warm_runner.py tests/test_bp_binary_gripper_robot_learning.py
.\.venv\Scripts\python.exe -c $run 10 -m pytest -o addopts='' -q -p no:cacheprovider tests/test_continuous_mixed_warm_runner.py tests/test_bp_binary_gripper_robot_learning.py
$files = 'scripts/run_continuous_robot_learning.py', 'src/adapters/continuous_learnability_demo.py', 'src/adapters/continuous_learnability_modes.py', 'tests/test_continuous_mixed_warm_runner.py'
.\.venv\Scripts\ruff.exe format --check --no-cache @files
.\.venv\Scripts\ruff.exe check --no-cache @files
.\.venv\Scripts\mypy.exe --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-482 @files
.\.venv\Scripts\mypy.exe --follow-imports=silent --platform linux --cache-dir D:\Dev\_Temp\circadian-mypy-482-linux @files
git diff --check -- @files
```

The initial 33 fixture cases passed in 2.224 seconds under 35 seconds.
Ruff and diff passed. Both mypy targets flagged the fault table's inferred
type in the new negative test. After annotating the table, the final 33
cases passed in 2.380 seconds under the separately declared 10-second cap.
Ruff format/lint, both mypy targets and the scoped diff passed. The three
new end-to-end cases observed nine paid two-row updates and six controls
in three scripted scenes. They checked exact A inputs, separate B readouts,
rejection of corrupted native diagnostics and unchanged frozen owners. The
remaining new cases covered disallowed requests and CLI dispatch. Existing
BP checks ran in both invocations. A separate read-only reviewer checked
admission, isolation, work and frozen provenance and found no blocker.

Fixtures used literal input and temporary reports. No original teacher data,
solver, simulator, scientific run or final evaluation was used. The full
suite, clean clone, CI and release checks were skipped. The accepted native
three-update runtime and continuous replay evidence were reused. The original
four-family RGB misses and TS12 MSE BP miss remain recorded. The successful
mixed BP Gauss–Newton policy used a different protocol.

Parents #18/#21/#23/#33 remain open. Next freeze one small native A-only
executed-TS12 warm qualification using the existing TRAIN 17 and 19 inputs.
Record source and input identity, fixed four-family roster, seed, update
dose, success criterion and compute and rollout limits before review and
execution. If warm acquisition fails, record that outcome before testing
retention or recovery. Native matched acquisition, retention, recovery and
circadian benefit remain unverified.
