# Where the matched PickCube rollouts missed

2026-11-09 · R2.1-CTRL.REHEARSAL.STAGES · [Accepted issue evidence](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/488#issuecomment-6743640924)

The 16 fixed post-probe trajectories from #487 separate several failure
patterns on the same reset observations. All three PC-family replay arms
on probe 23 approached to within 7.405–7.418 mm by the minimum max-axis
TCP-to-cube measure. None issued a negative gripper command or returned
a grasp. The corresponding current-only arms closed at control 10,
grasped at 12 and then lost the grasp. Active CPC later regrasped.

On TRAIN 17, the PC-family current arms grasped and held to the end,
but their closest held distances stayed outside the 25 mm geometric
reference. The replay counterparts entered that radius at control 16
and succeeded. BP replay grasped on TRAIN 17 and entered the reference
at control 21. It finished 32.090 mm from the goal while still holding,
and the official task result remained a miss. On probe 23, BP grasped
at control 10 in both arms. The replay arm succeeded, while the
current-only arm held throughout and came no closer than 25.255 mm.

| Family | Reset | Replay grasp / loss | Replay closest held (mm) | Current grasp / loss | Current closest held (mm) |
|---|---:|---|---:|---|---:|
| BP | TRAIN 17 | 12 / — | 21.875 | — / — | — |
| BP | Probe 23 | 10 / — | 17.907 | 10 / — | 25.255 |
| PC | TRAIN 17 | 11 / — | 19.054 | 12 / — | 91.103 |
| PC | Probe 23 | — / — | — | 12 / 15 | 228.012 |
| Neutral CPC | TRAIN 17 | 11 / — | 19.054 | 12 / — | 91.103 |
| Neutral CPC | Probe 23 | — / — | — | 12 / 15 | 228.012 |
| Active CPC | TRAIN 17 | 11 / — | 15.325 | 12 / — | 41.224 |
| Active CPC | Probe 23 | — / — | — | 12 / 16 | 96.824 |

Grasp and loss indices refer to the states returned by the recorded
controls. Closest held distances are Euclidean. The readout localizes
observed misses on these resets. The accepted native outcomes and
interpretation of the original study remain unchanged. It leaves the
mechanism, generalization, joint success, recovery and circadian benefit
open.

## Executed checks

The existing #452 decoder and executed-history verifier were reused.
All eight complete raw reset observations matched per seed. The bounded
read verified exact role and identity, source and paid work counters,
observation joins, history, reward and terminal flags. Each digest
identifies the exact bytes decoded in that read. Historical identity
uses the accepted roster, lengths and receipts.

From physical `D:\Dev\Repositories\Circadian`, using the local `.venv`,
process-local `TEMP` and `TMP` set to `D:\Dev\_Temp`, `PYTHONPATH=.`
and bytecode disabled.

```powershell
$stage = 'artifacts/runs/continuous-rehearsal-stages-20261109'
$fixture12 = 'import subprocess,sys,time; t=time.perf_counter(); code=subprocess.run([sys.executable,"-B",*sys.argv[1:]],timeout=12).returncode; print(f"Fixture wall {time.perf_counter()-t:.3f}s"); sys.exit(code)'
$fixture5 = $fixture12.Replace('timeout=12','timeout=5')
.\.venv\Scripts\python.exe -B -c $fixture12 -m pytest -o addopts='' -q -p no:cacheprovider "$stage/test_stages.py"
.\.venv\Scripts\python.exe -B -c $fixture5 -m pytest -o addopts='' -q -p no:cacheprovider "$stage/test_stages.py"
$files = "$stage/stages.py", "$stage/test_stages.py"
.\.venv\Scripts\ruff.exe format --check --no-cache @files
.\.venv\Scripts\ruff.exe check --no-cache @files
.\.venv\Scripts\mypy.exe --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-488 @files
.\.venv\Scripts\mypy.exe --follow-imports=silent --platform linux --cache-dir D:\Dev\_Temp\circadian-mypy-488-linux @files
.\.venv\Scripts\python.exe -B -c 'import subprocess,sys,time; start=time.perf_counter(); code=subprocess.run([sys.executable,"-B",sys.argv[1]],timeout=20).returncode; print(f"diagnostic_exit={code} host_seconds={time.perf_counter()-start:.3f}"); sys.exit(code)' "$stage/stages.py"
```

The first 10 literal tests passed in 0.943 s. Both mypy targets flagged
a missing reset-map annotation. After the correction, the final 10
passed in 0.881 s and Ruff formatting and lint, both mypy targets and
scoped diff passed. Eight source pins matched the prepared manifest
before launch. Independent PRE reviewed the fixed roster, metrics and
work limits. The diagnostic exited 0 in 0.386 s host and 0.138 s body
with 26,558,464 B sampled process RSS. It made exactly 16 bounded
opens, requested 2,080,611 B and returned 2,080,595 B. It decoded
677 controller transitions and 693 TS12 observations. The compact
output is 8,341 B, SHA-256
`3ed86f6c837e037fe6c953494d10688c190416e1307e6bf739989f2ab27b57b5`.
Independent POST accepted the compact receipt and scoped interpretation.
The historical command is single-use and the attempt is spent.
[Protocol](../../artifacts/runs/continuous-rehearsal-stages-20261109/PROTOCOL.md) · [Compact readout](../../artifacts/runs/continuous-rehearsal-stages-20261109/summary.json)

No product changes, model, training, replay, simulator, saved task 24,
final data, full suite, CI or release work occurred.

## Next action

Compare the recorded closest-approach states on the three PC-family
probe 23 replay traces with the original released probe-train 23
closing segment. Check the fixed state and action projection before
designing a gripper-only diagnostic intervention that can be measured
against the existing old-task retention result. Keep task 24 out of the
diagnosis. Parents #18/#21/#23/#33 remain open.
