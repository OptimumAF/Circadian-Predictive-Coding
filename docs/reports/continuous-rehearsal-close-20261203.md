# Pick23 replay approaches compared with the teacher close

2026-12-03 · R2.1-CTRL.REHEARSAL.CLOSE · [Issue #489](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/489)

All three saved replay arms started from the exact teacher TS12 reset. Their closest ungrasped pre-control states occurred at control 21. The teacher first closed at control 9 and returned a grasp. In the chosen replay states, the cube was about 7.4 mm above the TCP. In the teacher closing state it was 6.5 mm below the TCP. The arms were close by scalar distance but differed by 13.9 mm on the signed vertical axis. Previous translation commands also differed. All four states had zero prior closing count.

| Source | Control | Cube minus TCP, world XYZ (mm) | Goal minus cube, world XYZ (mm) | Previous issued XYZ | Issued XYZ | Issued gripper | Returned grasp |
| --- | ---: | --- | --- | --- | --- | ---: | --- |
| Probe-train 23 teacher | 9 | (2.871, 0.551, −6.503) | (−63.661, 0.896, 276.164) | (0.003, 0.010, −0.167) | (0, 0, 0) | −1.000000 | Yes |
| PC, replay | 21 | (−3.712, −2.642, 7.418) | (−56.763, −12.179, 276.165) | (−0.399, 0.114, −0.472) | (−0.392, 0.112, −0.478) | 0.999408 | No |
| Neutral CPC, replay | 21 | (−3.712, −2.642, 7.418) | (−56.763, −12.179, 276.165) | (−0.399, 0.114, −0.472) | (−0.392, 0.112, −0.478) | 0.999408 | No |
| Active CPC, replay | 21 | (−3.879, −2.548, 7.405) | (−57.436, −10.397, 276.164) | (−0.405, 0.121, −0.484) | (−0.398, 0.118, −0.489) | 0.999633 | No |

Previous gripper commands were 1.0, 0.999386, 0.999386 and 0.999613 in table order. PC and neutral CPC matched on every reported value. The scalar approach distance is insufficient to justify a gripper-only intervention at control 21. These recorded states leave open whether an earlier geometry-and-history match, or a different allocation of the same probe training rows, could improve grasp while preserving the observed old skill. Rehearsal retention and acquisition remain separate outcomes from this descriptive comparison. [Matched native acquisition and retention](continuous-first-order-rehearsal-native-20261109.md) · [Earlier failure-stage readout](continuous-rehearsal-stages-20261109.md)

## Reproduction record

The fixed protocol and executable are under `artifacts/runs/continuous-rehearsal-close-20261202/`. The source lock SHA-256 is `2ea6bb88db2b17f42ec2fb3bcef22d5d3487653e492a3cb267d954f35ecb7892`. The process bound the accepted #488 summary and all three report hashes, reused the exact native receipt and history checks, and validated the digest-bound probe-train 23 teacher via the existing typed loader. The compact output SHA-256 is `651f5f43b4f10440a31c217076dd633d9835bb967123e932368f08c8dd01fb52`. The staged files totaled 19,931 B at exit.

From the physical `D:\Dev\Repositories\Circadian` checkout. Set `TEMP`, `TMP`, and `TMPDIR` to `D:\Dev\_Temp` and `PYTHONPATH=.`.

```powershell
$stage = 'artifacts/runs/continuous-rehearsal-close-20261202'
$files = "$stage/compare_close.py", "$stage/test_compare_close.py"
.\.venv\Scripts\ruff.exe format --check --no-cache @files
.\.venv\Scripts\ruff.exe check --no-cache @files
.\.venv\Scripts\mypy.exe --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-489 @files
.\.venv\Scripts\mypy.exe --follow-imports=silent --platform linux --cache-dir D:\Dev\_Temp\circadian-mypy-489-linux @files
.\.venv\Scripts\python.exe -B -c 'import subprocess,sys; sys.exit(subprocess.run([sys.executable,"-B",*sys.argv[1:]],timeout=20).returncode)' -m pytest -o addopts='' -q -p no:cacheprovider "$stage/test_compare_close.py"
.\.venv\Scripts\python.exe -B -c 'import subprocess,sys,time; start=time.perf_counter(); result=subprocess.run([sys.executable,"-B",sys.argv[1]],timeout=20); print(f"diagnostic_exit={result.returncode} host_seconds={time.perf_counter()-start:.3f}"); sys.exit(result.returncode)' "$stage/compare_close.py"
```

The initial type check flagged a missing fixture annotation. After correction, eight literal tests passed in 2.10 s, and scoped Ruff format/lint and both mypy targets passed. The accepted decoder hashes and 13 new source-lock entries matched before the single case. The bounded child exited 0 in 0.473 s host and 0.041788 s body, with 44,969,984 B sampled RSS. Four exact receipt/trace reads returned 469,118 B, and the three qualified teacher-loader reads returned 30,480 B. The process decoded 150 saved controls and consumed the 18-row teacher record. The one attempt is spent. The lead self-reviewed the source and compact result. No model, optimizer, new native rollout, Pick24, guard, final data or policy publication was used.
