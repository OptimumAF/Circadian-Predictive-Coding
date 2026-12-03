# Match the binary-gripper task loss in continuous PC

2026-11-09 · R2.1-CTRL.WARM.LIKELIHOOD · [Issue #480](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/480#issuecomment-6741524806)

The prior #479 turn verified the composed frozen rollout with literal scenes.
The accepted RGB four-family TRAIN 17 cohort completed 24 updates and 696
training-row exposures per arm. Each arm returned zero after 50 controls.
The accepted TS12 A-only BP MSE case also missed. The later #410 BP control
solved the old PickCube resets using the mixed binary-gripper objective.
Its exact axis-3 policy is currently refused by `ContinuousPCPolicy` and
the learned-robot runner for PC/CPC. #411, #413 and #432 therefore provide
separate BP adaptation evidence and do not supply a matched warm cohort.
Only compact historical summaries were read. All earlier outcomes and
spent allowances remain in their original records.

The core now exposes `evaluate_continuous_pc_mixed` and the optional
`binary_gripper_axis` argument in `infer_continuous_pc`. They reuse BP's
validated task loss and preactivation derivative. Continuous axes keep
normalized half-MSE. The declared binary gripper axis uses endpoint labels
−1/+1 and binary cross-entropy at twice the preactivation. This preserves a
nonzero gradient for a wrong saturated gripper prediction. Hidden penalties,
free-latent inference bounds and physical feedforward predictions retain their
existing behavior. Mixed PC results identify their energy and task separately.
The old pure evaluator signature and default inference route stay available.

## Verification

From physical `D:\Dev\Repositories\Circadian` using the local `.venv`, one
BLAS/OMP thread, and process-local `TEMP`, `TMP`, `TMPDIR` and caches on D:.

```powershell
$run = 'import subprocess, sys, time; t=time.perf_counter(); status=subprocess.run([sys.executable, *sys.argv[2:]], timeout=int(sys.argv[1])).returncode; print(f"Fixture wall {time.perf_counter()-t:.3f}s"); sys.exit(status)'
python -c $run 35 -m pytest -q -p no:cacheprovider tests/test_continuous_pc_mixed_gripper.py tests/test_continuous_pc.py tests/test_continuous_pc_inference.py tests/test_continuous_bc_row_weights.py -k 'not independent_cpu_float64_torch_graph'
$files = 'src/core/continuous_bc.py', 'src/core/continuous_pc.py', 'src/core/continuous_pc_inference.py', 'tests/test_continuous_pc_mixed_gripper.py'
python -m ruff format --check @files
python -m ruff check @files
python -m mypy --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-480 @files
python -m mypy --platform linux --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-480-linux @files
git diff --check -- @files
```

154 pure tests passed in 2.034 seconds under a 35-second allowance. The nine
new cases verify exact loss and output-gradient equality with BP, wrong-sign
saturation, every free-latent and parameter partial by central differences,
bounded mixed inference, and strict input refusal. Existing default PC and
weighted BP cases passed. Three unchanged Torch graph tests were excluded.
Initial formatting differences were corrected before the combined run. Ruff,
Windows and Linux-target mypy, scoped diff and independent math review passed.

No original training or model artifacts, learner updates, simulator scenes,
native experiment, full suite, CI or release checks ran. Matching the task
likelihood at the same logits does not establish a comparable successful warm
policy or equal computation. Native usefulness and CPC benefit remain open.

Next wire the opt-in through `ContinuousPCPolicy` and `_infer_update` with
distinct mixed diagnostic IDs, atomic updates and literal BP/PC/CPC checks.
Keep the legacy learner and robot admission defaults. Then qualify a fixed
matched warm protocol before any private return study. Parents #18/#21/#23/#33
remain open.
