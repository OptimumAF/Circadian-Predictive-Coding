# Exposure-matched first-order PickCube rehearsal

2026-11-09 · R2.1-CTRL.REHEARSAL.NATIVE · [Accepted issue evidence](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/487#issuecomment-6742888676)

Old TRAIN replay preserved the known TRAIN 17 skill in PC, neutral CPC and
active CPC at both measured endpoints. All three current-only counterparts
lost it. BP replay acquired probe 23 immediately after the probe and
retained that success after the return update. BP current repetition
first solved 23 after return. Both BP arms lost TRAIN 17. No arm solved
both tasks at either measured endpoint, and no arm recovered a lost old
skill after the return update.

| Family | Probe additions | TRAIN 17 after probe | Probe 23 after probe | TRAIN 17 after return | Probe 23 after return |
|---|---|---|---|---|---|
| BP | Old replay | Miss | Success, 26 | Miss | Success, 26 |
| BP | Current repeat | Miss | Miss | Miss | Success, 35 |
| PC | Old replay | Success, 17 | Miss | Success, 26 | Miss |
| PC | Current repeat | Miss | Miss | Miss | Miss |
| Neutral CPC | Old replay | Success, 17 | Miss | Success, 26 | Miss |
| Neutral CPC | Current repeat | Miss | Miss | Miss | Miss |
| Active CPC | Old replay | Success, 17 | Miss | Success, 17 | Miss |
| Active CPC | Current repeat | Miss | Miss | Miss | Miss |

Numbers beside successes are returned controls. Every success had any and
final success true and sparse return one. All misses reached 50 controls
with sparse return zero. Exact starting predictions on the A17 and probe
23 packets supported reuse of the #410 old success in 22 controls and
the #411 initial 23 miss in 50 controls. The smaller 18-row #485 probe
remains a separate historical comparison.

The PC and neutral CPC readouts were equal on the three offline panels in
both arms. Active CPC matched their task-success outcomes. Its shorter
post-return old-task episode is a single fixed-reset observation. The
study leaves reliability, generalization and circadian advantage open.

## Score-only and training diagnostics

All replay arms had lower A17 half-MSE than their respective current arm.
Every current arm had lower probe 23 and score-only 24 half-MSE than its
replay partner at both measured stages. BP replay still solved 23 earlier
in the sequence. Task 24 was scored offline throughout.

| Family | Final A17 replay / current | Final probe 23 replay / current | Final score-only 24 replay / current |
|---|---:|---:|---:|
| BP | .008174 / .031494 | .012240 / .011264 | .025640 / .019170 |
| PC | .005265 / .019174 | .027311 / .018129 | .045700 / .034646 |
| Neutral CPC | .005265 / .019174 | .027311 / .018129 | .045700 / .034646 |
| Active CPC | .005045 / .017859 | .027892 / .018845 | .046305 / .035417 |

## Work and verification

Every arm started from the exact same preserved 80-update, 17,600-row
prior and imported 8,736 logical parameter bytes without random model
initialization. Each paid 16 probe updates on 528 rows and one return
update on 15 rows. Of the 4,344 total training-row exposures, 2,304 were
original probe rows, 960 separately charged old replay rows, 960 fixed
current-repeat rows and 120 original TRAIN return rows. All eight arms
had the same 17 updates and 543 exposures. No solver or fitted statistics
were used.

Each PC-family arm returned 68 latent steps and 85 energy evaluations
over 2,715 energy row exposures. Each CPC arm returned 17 chemistry and
gate operations. The BP work records derive 17 training forward/backward
returns and 1,251,072 selected dense multiply-accumulates per arm. Each
arm returned 132 common diagnostic rows and 102 observer/reference
prediction rows. Model and momentum cost 17,472 logical bytes per owner
and CPC wake state adds 1,024. Each old replay bank holds 3,480 logical
numeric bytes for its 15 complete transitions. The joint feature-target
payload is 4,224 B per 33-row batch in either arm. Snapshot, validation, temporary allocation
and SDK internals add work outside those counts. Equal update and row
counts do not establish equal total computation.

The 32 frozen rollouts returned 1,357 controls and 6,785 known controller
physics steps. GNU time reported 67.60 seconds, 534,404 KiB peak RSS and
exit 0. The 43 named child files total 4,952,160 B, with a largest file of
153,702 B. The native run used one serial process. SAPIEN logged an
ICD-discovery warning, and all guarded endpoint checks completed.
Readback exited 0 in 0.079 seconds. The one native allowance is spent.

The active-CPC literal driver pair passed in 9.404 seconds under its 30 s
limit. It paid 34 updates on 1,086 literal rows with eight mocked readouts.
No saved data, SDK or solver was used in that fixture. Ruff formatting
and lint, both mypy targets, Bash syntax, scoped diff and pre/post
30-entry input/source verification passed. The accepted #486 behavioral
suite was reused. No product source changed. No final data, native 24,
query, sweep, full suite, clean clone, CI, promotion or release ran.

## Reproduction record

From physical `D:\Dev\Repositories\Circadian` with process-local
`TEMP` and `TMP` set to `D:\Dev\_Temp`. The literal check used one
BLAS/OMP thread. The launcher uses the pinned installed WSL environment,
software renderer, one thread, D: temp/cache, timeout and file limits.
The native command below is the historical launch. Existing output
prevents another launch.

```powershell
$stage = 'artifacts/runs/continuous-first-order-rehearsal-native-20261109'
.\.venv\Scripts\python.exe -B -c 'import subprocess,sys,time; t=time.perf_counter(); code=subprocess.run([sys.executable,"-B",sys.argv[1]],timeout=30).returncode; print(f"Fixture wall {time.perf_counter()-t:.3f}s"); sys.exit(code)' "$stage/check_study.py"
$files = "$stage/study.py", "$stage/check_study.py", "$stage/readback.py"
.\.venv\Scripts\ruff.exe format --check --no-cache @files
.\.venv\Scripts\ruff.exe check --no-cache @files
.\.venv\Scripts\mypy.exe --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-487 @files
.\.venv\Scripts\mypy.exe --follow-imports=silent --platform linux --cache-dir D:\Dev\_Temp\circadian-mypy-487-linux @files
wsl.exe -d Ubuntu --cd /mnt/d/Dev/Repositories/Circadian --exec /usr/bin/bash -n "$stage/run.sh"
wsl.exe -d Ubuntu --cd /mnt/d/Dev/Repositories/Circadian --exec /usr/bin/sha256sum --check --strict --quiet "$stage/source.sha256"
wsl.exe -d Ubuntu --cd /mnt/d/Dev/Repositories/Circadian --exec /usr/bin/bash "$stage/run.sh"
.\.venv\Scripts\python.exe -B -c 'from pathlib import Path; import subprocess,sys,time; root=Path(sys.argv[1]); t=time.perf_counter(); handle=(root/"observed.json").open("xb"); status=subprocess.run([sys.executable,"-B",str(root/"readback.py")],stdout=handle,timeout=20).returncode; handle.close(); print(f"readback_exit={status} elapsed_s={time.perf_counter()-t:.3f}"); sys.exit(status)' $stage
```

The same native handle 25171 returned terminal 0. The launcher verified
the pins again at exit. The final manifest SHA-256 is
`975545c5ad01c06b5c3f7ce64037e51af15e184b2267adc463ff080e577a41c7`.
Each full private receipt, trace and resource record remains local.
Independent PRE accepted the frozen inputs and protocol. Independent POST
accepted the completed accounting and interpretation from compact receipts.
[Protocol](../../artifacts/runs/continuous-first-order-rehearsal-native-20261109/PROTOCOL.md) · [Observed work and outcomes](../../artifacts/runs/continuous-first-order-rehearsal-native-20261109/observed.json)

## Next action

Reuse the raw42 trajectory projection from the accepted Pick23 grasp
diagnostic on the fixed 16 post-probe traces from this cohort. Compare
first returned grasp, grasp loss and closest held goal distance for the
same 17 and 23 reset in each matched pair. This can localize the remaining
joint-success failure before changing the learner. Keep 24 out of the
diagnostic and do not rerun training or the simulator for this readout.
Parents #18/#21/#23/#33 remain open.
