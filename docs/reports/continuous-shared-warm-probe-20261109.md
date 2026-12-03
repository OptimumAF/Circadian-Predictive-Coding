# Private adaptation from a shared learned continuous policy

2026-11-09 · R2.1-CTRL.WARM.SHARED · [Accepted issue evidence](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/484#issuecomment-6742164113)

The fixed #483 warm recipe missed TRAIN 17 in all four families. The
separately qualified #410 BP policy solved the known PickCube resets. The
existing isolated first-order probe and old-TRAIN return now accept an
explicit warm family when the caller supplies a released, learned TRAIN BP
owner. Every arm copies the same parameters and preserves the source policy's
geometry, normalization and binary-gripper setting. Local momentum, update
counters and CPC wake state start fresh, with zero random draws.

```python
result = run_continuous_probe(
    released_bp,
    probe_plan,
    warm_family="active-cpc",
    first_order_return=True,
    training_readouts=(old_train,),
    return_training=old_train,
    endpoint_observer=observe,
)
```

The ordinary owner constructors still support their seeded defaults. The
optional parameter path validates geometry and copies arrays into a new
owner. The warm probe leaves the BP prior's policy, arrays, momentum and
historical counters in place. The report identifies the prior work and one
logical parameter payload separately from private update receipts and costs.
The prior is captured from native state before any public observation. The
new owner's parameters, policy and zero local optimizer state are checked
before admitting learning. The original owner stays guarded at observation
boundaries. A replacement after the probe retains the paid receipt and
refuses the old-TRAIN return.

The first update uses the declared `probe_train` packet, and the return
uses the declared original TRAIN packet. Probe-test readouts remain
score-only. The shared warm opt-in is confined to first-order return.
The existing plan checks still refuse replay, solver and incompatible
return options. The returned data consists of reports. The deployed and
benchmark learners receive no probe updates.

## Executed checks

From physical `D:\Dev\Repositories\Circadian` with the local `.venv`.
Process-local `TEMP` and `TMP` were on `D:\Dev\_Temp`,
`PYTHONDONTWRITEBYTECODE=1` and OMP, MKL and OpenBLAS threads were one.

```powershell
$run = 'import subprocess,sys,time; t=time.perf_counter(); code=subprocess.run([sys.executable,*sys.argv[2:]],timeout=int(sys.argv[1])).returncode; print(f"Fixture wall {time.perf_counter()-t:.3f}s"); sys.exit(code)'
$cases = 'tests/test_continuous_shared_warm_probe.py', 'tests/test_continuous_first_order_return.py'
.\.venv\Scripts\python.exe -B -c $run 30 -m pytest -o addopts='' -q -p no:cacheprovider @cases
.\.venv\Scripts\python.exe -B -c $run 28 -m pytest -o addopts='' -q -p no:cacheprovider @cases
.\.venv\Scripts\python.exe -B -c $run 25 -m pytest -o addopts='' -q -p no:cacheprovider @cases
$files = 'src/adapters/numpy_continuous_bc.py', 'src/adapters/numpy_continuous_pc.py', 'src/adapters/continuous_probe.py', 'src/adapters/continuous_nearest_return.py', 'tests/test_continuous_shared_warm_probe.py'
.\.venv\Scripts\ruff.exe format --check --no-cache @files
.\.venv\Scripts\ruff.exe check --no-cache @files
.\.venv\Scripts\mypy.exe --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-484 @files
.\.venv\Scripts\mypy.exe --follow-imports=silent --platform linux --cache-dir D:\Dev\_Temp\circadian-mypy-484-linux @files
git diff --check -- @files
```

The initial 28 cases passed in 17.076 seconds, with a 30-second cap. Ruff
and diff passed. Both mypy targets flagged the dynamic return keyword
expansion and two fixture annotations. After correction, all 28 cases
passed in 16.843 seconds under the separately declared 28-second cap.
Independent review found that a public snapshot could change the prior
before its detached values were captured. Native capture and pre-acquisition
parity checks closed the gap. The final 29 cases passed in 18.222 seconds
under the separately declared 25-second cap. Final Ruff format/lint,
Windows/Linux-target mypy and scoped diff passed. Independent source
re-review accepted the repaired admission and isolation boundaries.

The 12 new cases used literal H2 policies with no random draws. They
verified exact mixed-action starting predictions across all four families,
zero local counters and momentum, exact wake initialization, the correct
two paid packets and original owner checks. The positive paths applied
eight two-row updates. The replaced-owner case paid one two-row probe and
refused the return. Six incompatible requests were refused before
warm-owner creation. A separate injected weight change was refused before
learning. The 17 existing cases supplied the default-path regression.
Across both suites there were 20 two-row update attempts per invocation.

No original checkpoint or teacher data, native simulator, solver, final
evaluation, scientific run, full suite, clean clone, CI or release check
ran. No new empirical artifact was generated. Accepted prior repeated
runtime, replay and negative warm results retain their original scopes.

## Next action

Prepare a fixed native shared-prior study using the existing #410 restore
and the existing frozen endpoint observer. Start with the original TRAIN 17
return and fixed probe 23, with 24 score-only. Reconcile any exact saved BP
endpoints before allocating new runs. Freeze the four-family roster, dose,
endpoint resets, metrics and work limits before execution. This tests
adaptation from the same qualified policy. Native acquisition, retention,
recovery, compute parity and circadian benefit remain open, along with
parents #18/#21/#23/#33.
