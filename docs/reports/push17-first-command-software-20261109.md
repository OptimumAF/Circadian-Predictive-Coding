# Push17 first-command diagnostic software

[Scoped issue #440](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/440#issuecomment-6735647341)

The existing frozen Push runner now accepts `first_command_from=teacher` for exact TRAIN BP and seed 17. The study caller must obtain the teacher through its existing digest-bound reader. The runner owns and checks the 18-row successful TRAIN episode and validates its stored executed TS12 history. It admits a Push17 TRAIN port, checks the recorded reset before prediction, keeps the ordinary step-zero BP prediction, then rechecks the reset before sending the teacher's first command. Every later action comes from the same frozen BP path.

The optional report separates reset checks, intervention attempts and returns, recorded reset/command equality and post-first-step grasp/geometry equality. Existing BP prediction and native control receipts keep their original meaning. Missing or mismatched returns preserve attempted or paid work and close the original port. Ordinary callers omit the new report field and keep their existing path.

## Qualification

Physical `D:\Dev\Repositories\Circadian`, HEAD `6b0c3a085cfdb5491c46f37275211000667a7ec1`, with existing changes preserved. One fake-port fixture set exercised exact substitution, two BP predictions, causal executed-history encoding, unchanged source, reset mismatch, late reset mismatch, malformed teacher role/id/history/native precision, source input ownership, and wrong or lost first return. No real model initialization, neural forward, training, original artifact read or SDK execution occurred. The established frozen-seed controls include their original small nearest fixture.

```powershell
$stage = 'artifacts/runs/push17-first-command-software-20261109'
$paths = @('scripts/push_cube_continuation_study.py','tests/test_push_first_command.py')
$selectors = Get-Content "$stage/tests.selectors"
& .venv/Scripts/python.exe -B -m pytest -o addopts= -q -p no:cacheprovider @selectors
& .venv/Scripts/ruff.exe format --check @paths
& .venv/Scripts/ruff.exe check --no-cache @paths
& .venv/Scripts/python.exe -B -m mypy --follow-imports=silent @paths
& .venv/Scripts/python.exe -B -m mypy --platform linux --follow-imports=silent @paths
git diff --check
```

The first combined process returned 53 passed and one failed in 3.96 s (5.432 s host). The non-native32 fixture failed during construction, before it could exercise the runner. The correction builds an otherwise valid record and then substitutes the malformed action. The runner reuses the existing executed-history validator for native precision.

The final combined process passed all 54 cases in 2.05 s (2.662 s host). The new cases logged seven fake factories, resets and closes, eight fake control attempts with seven returns, and nine doubled BP predictions. The frozen-seed suite retained its one literal nearest initialization/append, five queries, eight fake controls and ten closes. The selected legacy suite captured its original fake factory, prediction, control and cleanup failures. Stage receipts preserve both passes and the exact fixture meters. Project temp stayed on D: with one numeric thread and a 45-second process backstop. The retained stage is 6,451 B.

Scoped format, lint, default/Linux-target mypy and diff checks passed. Independent source review accepted the default, role/reset, paid-work and provenance boundaries. The lead executed and checked the tests. The full suite, original inputs, native simulator, independent replication, CI and release checks were skipped.

## Next action

Freeze one native Push17 intervention with the unchanged qualified #410 BP source and the original Push17 teacher release admitted by `read_push_training(PUSH)`. Reuse #439's saved comparison. Predeclare exact initial TS12 and the first post-command grasp/geometry comparison, all remaining BP controls and final outcome under the existing 50-step cap. A changed next observation or outcome would be evidence about this single teacher-assisted intervention. Learned improvement, lost-task recovery, reliable transfer, comparative CPC and release remain open.
