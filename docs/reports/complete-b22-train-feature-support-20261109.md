# Complete B22 TRAIN feature support

[Scoped issue #438](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/438#issuecomment-6735372830)

The #410 BP source used the seven-group, 220-row complete B22 TRAIN bank. The #432/#436 return experiments rehearsed the 80-row a/b/train20 subset. The existing prepared readiness support uses a different roster and checks raw geometry and causal command history. The new explicit `summarize_complete_b22_feature_support(groups)` uses the existing complete-B22 TRAIN admission and marginal summary. It compares the stored TS12 vectors across episodes with the same grasp flag. Corrected action targets do not stand in for executed commands.

## Observed TRAIN geometry

The full bank contained 162 ungrasped and 58 grasped rows. The rehearsal subset contained 34 ungrasped and 46 grasped rows. Every row in each query group found an eligible same-grasp row in another episode in both banks.

| Query group | Rows | Mean squared nearest distance, full | Mean squared nearest distance, rehearsal |
|---|---:|---:|---:|
| Current corrections | 50 | 0.449174 | 7.133246 |
| Corrections | 50 | 0.179045 | 5.638074 |
| Push | 18 | 0.298733 | 5.492158 |
| A | 15 | 3.302673 | 3.302673 |
| B | 50 | 0.497759 | 2.500515 |
| TRAIN20 | 15 | 2.953415 | 2.953415 |
| B22 | 22 | 0.050892 | 0.050892 |

The full bank includes every rehearsal candidate, so its distance is bounded by the subset distance for any matched query. The magnitude of the gaps distinguishes the correction and Push groups and the stored B rows. These are unweighted distances between TRAIN observations with no selection threshold. The result establishes neither live-visited support nor a causal effect of rehearsal composition. A comparison with fixed TRAIN rollout observations and command alignment is still needed. B24 and guard outcomes remain outside training and tuning.

## Execution and scope

Physical checkout `D:\Dev\Repositories\Circadian`, HEAD `6b0c3a085cfdb5491c46f37275211000667a7ec1`. One read returned 166,439 bytes from the original TRAIN bundle after a request for 166,440 bytes including the EOF check. SHA-256 matched `f8086cca0919d3bee24ccd166c10c0153b103c9b40c34594c117d8c76bbaeb6b`. The existing bundle admission validated its bundled TRAIN replay records, which contributed neither features nor outcomes to the diagnostic. No checkpoint or reserved data was read.

The case returned all seven groups and 440 queries. It recorded 54,292 candidate visits, 28,924 same-grasp distance evaluations, 347,088 distance coordinates and six exact equality checks. The body took 0.354 s and peaked at 44,941,312 B sampled RSS. Host exit 0 in 0.501 s. Stage size was 21,513 B including the host receipt. The scoped source map SHA-256 is `f574e185ec6c32f662dfe97be70053519920d66a17e5bcc2cb3cab9dc257367f`.

```powershell
$stage = 'artifacts/runs/complete-b22-train-feature-support-20261109'
$paths = @('scripts/push_cube_training_readouts.py','tests/test_complete_b22_feature_support.py',"$stage/study.py")
$selectors = Get-Content "$stage/tests.selectors"
& .venv/Scripts/python.exe -B -m pytest -o addopts= -q -p no:cacheprovider @selectors
& .venv/Scripts/ruff.exe format --check @paths
& .venv/Scripts/ruff.exe check --no-cache @paths
& .venv/Scripts/python.exe -B -m mypy --follow-imports=silent @paths
& .venv/Scripts/python.exe -B -m mypy --platform linux --follow-imports=silent @paths
& .venv/Scripts/python.exe -B -c 'import ast, pathlib, sys; ast.parse(pathlib.Path(sys.argv[1]).read_text(encoding="utf8")); print("Python AST OK")' "$stage/study.py"
$tokens = $null
$errors = $null
[void][Management.Automation.Language.Parser]::ParseFile((Resolve-Path "$stage/run-case.ps1"), [ref]$tokens, [ref]$errors)
git diff --check
# The one launch was gated on the reviewed source-map hash.
& "./$stage/run-case.ps1"
```

The initial 52 tests passed in 1.33 s. Independent PRE caught the possibility of a rounded zero squared distance for unequal rows. Exact-match counting now checks row equality and accounts for each check. A patch initially missed the formatted test anchor and made no changes. The repaired combined suite passed all 53 tests in 1.34 s (1.758 s host). The preserved readiness fixture recorded 20 prepared rows and 1,005 conservative diagnostic row visits across 36 calls. Ruff, format, default and Linux-target mypy, AST, launcher parsing and diff checks passed.

Independent PRE and compact POST accepted. The compact receipts total 11,398 B. The local stage retains the protocol, source, pins, tests, spent markers and full scalar result. The full suite, fit, RNG, native execution, final data, independent replication, CI and release checks were skipped.

## Next action

Inspect `src/core/continuous_command_fidelity.py` and the existing `scripts/maniskill_continuous_smoke.py` TRAIN readout to see whether their accepted evidence can identify the first observation/action divergence for the fixed Push17 task. Use the TRAIN-only feature comparison as a companion to command diagnostics. A new native readout needs a distinct bounded protocol if the existing accepted evidence lacks the required signal. Recovery, held-out transfer reliability, comparative CPC and release stay open.
