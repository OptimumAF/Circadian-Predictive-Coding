# First-order private replay and exposure-matched current control

2026-11-09 · R2.1-CTRL.REHEARSAL.FIRST · [Accepted issue evidence](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/486#issuecomment-6742711525)

The shared-prior #485 run lost the old TRAIN 17 skill in every first-order
arm. The separate positive #432 joint result used full-network Gauss–Newton.
This increment makes old TRAIN rehearsal available to the existing
first-order private probe and return for BP, PC, neutral CPC and active CPC.

Pass the existing replay plan, old TRAIN episodes and fresh separate replay
budget to `run_continuous_probe` with `first_order_return=True`. Each paid
probe update uses the exact arriving `probe_train` packet plus the separately
authorized old rows. Alternatively pass `current_repeat_indices` with a fixed
strictly increasing tuple of indices into the probe packet. The comparator
can repeat exactly as many rows as the rehearsal arm adds. The two modes
are mutually exclusive. The old-TRAIN return keeps its own packet and budget.

The delayed runtime continues to see the original probe packet and role.
The bound learner port expands the batch only after the reserved label
arrives. Old TRAIN charges are permanent before the native update. The
report separates probe, old replay and repeated-current exposures from paid
updates. Fixed probe-test rows remain score-only. The original prior and
deployed owner are separate from the private updates. Default plain probe,
first-order return and full-network rehearsal paths retain their contracts.
The first-order PC recorder seals native work as it captures the result
and verifies the exact number of sealed records. A later observer that
changes or appends a record leaves the paid receipt and authentic work
intact and prevents the return.

## Executed checks

From physical `D:\Dev\Repositories\Circadian` with the local `.venv`,
`TEMP` and `TMP` on `D:\Dev\_Temp`, bytecode disabled and BLAS/OMP/MKL
thread counts set to one.

```powershell
$run = 'import subprocess,sys,time; t=time.perf_counter(); code=subprocess.run([sys.executable,*sys.argv[2:]],timeout=int(sys.argv[1])).returncode; print(f"Fixture wall {time.perf_counter()-t:.3f}s"); sys.exit(code)'
.\.venv\Scripts\python.exe -B -c $run 45 -m pytest -o addopts='' -q -p no:cacheprovider tests/test_continuous_first_order_rehearsal.py
.\.venv\Scripts\python.exe -B -c $run 70 -m pytest -o addopts='' -q -p no:cacheprovider tests/test_private_continuous_rehearsal.py tests/test_continuous_shared_warm_probe.py
.\.venv\Scripts\python.exe -B -c $run 45 -m pytest -o addopts='' -q -p no:cacheprovider tests/test_continuous_first_order_rehearsal.py tests/test_private_continuous_rehearsal.py tests/test_continuous_shared_warm_probe.py
.\.venv\Scripts\python.exe -B -c $run 40 -m pytest -o addopts='' -q -p no:cacheprovider tests/test_continuous_first_order_rehearsal.py tests/test_private_continuous_rehearsal.py tests/test_continuous_shared_warm_probe.py
$files = 'src/adapters/continuous_probe.py', 'src/adapters/continuous_nearest_return.py', 'src/adapters/continuous_probe_rehearsal.py', 'src/adapters/continuous_learnability_modes.py', 'tests/test_continuous_first_order_rehearsal.py'
.\.venv\Scripts\ruff.exe format --check --no-cache @files
.\.venv\Scripts\ruff.exe check --no-cache @files
.\.venv\Scripts\mypy.exe --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-486 @files
.\.venv\Scripts\mypy.exe --follow-imports=silent --platform linux --cache-dir D:\Dev\_Temp\circadian-mypy-486-linux @files
git diff --check -- @files
```

All 11 new cases passed in 9.393 s. The paired positive cases exercised 16
native updates and 48 training-row exposures. An injected PC failure attempted
one four-row batch, retained its two old replay charges and did not admit
the return. Wrong roles, reused budget, mixed mode, invalid indices and
invalid old mixed-gripper labels were refused before native work. Exact
input and source state checks passed. The new fixture used no random
initialization or dense solver. The 43 regression cases passed in 9.642 s
and included the existing bounded full-network fit checks and plain
shared-prior return. Ruff format/lint, Windows and Linux-target mypy and
scoped diff passed.

Independent review found the latest first-order PC work row could be
changed by the first post-update observer before sealing. The recorder
now seals the exact row at append, and the terminal check restores the
paid prefix on refusal. The added fixture changes the energy count in
that gap and verifies that the genuine count, paid receipt and replay
charge survive while return is refused. The first combined recheck passed
55 cases in 16.703 s under a separately declared 45 s cap. The 12 new
cases attempted 18 updates over 56 rows, including both injected failure
paths. Re-review found an appended row could still escape the index checks.
The recorder now pins the original list and exact capture count. The extra
case adds a forged row and verifies refusal with the authentic row intact.
The final combined behavioral run passed 56 cases in 16.849 s under a
separate 40 s cap. Its 13 new cases attempted 19 updates over 60 rows.
Initial mypy on this repair flagged the capture's holder type. Two
annotation-only corrections passed final Ruff, Windows/Linux mypy and
diff checks. The behavioral suite was reused after the annotation change.
Independent source re-review accepted the final capture and count checks.

No saved policy or data, SDK, simulator, final data, scientific run, full
suite, clean clone, CI or release check ran. No new empirical artifacts
were generated. The #485 forgetting and earlier positive and negative
observations retain their original scopes.

## Next action

Freeze one bounded native pair per family from the exact #410 prior. The rehearsal
arm should combine the fixed 18 probe 23 rows with the original 15 TRAIN 17
rows. The current-only arm should repeat a fixed ordered 15-row probe
subset at the same update dose and physical exposure. Use the existing
frozen 17/23 readouts and offline score-only 24. Include the additional
row exposure explicitly when comparing with #485. Native acquisition,
retention, recovery, matched computation and circadian benefit remain
open, along with parents #18/#21/#23/#33.
