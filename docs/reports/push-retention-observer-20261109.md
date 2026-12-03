# Push17 retention observer for private BP adaptation

R2.1-PUSH.RETENTION.OBSERVER adds push_retention_observer(observations) beside the existing frozen Push rollout. Give it an empty dictionary and use the returned callable as the existing probe endpoint observer, or compose it synchronously with the existing Pick observer. It admits one exact TRAIN TS12 BP readout at each ordered stage: before probe, after probe, and optionally after return. It invokes the existing guard around a fixed seed-17 TRAIN rollout. [Owning issue](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/450)

The caller receives only compact outcomes, endpoint flags, errors and paid work. The monitor does not retain the borrowed learner, prediction outputs, or trajectories. A complete miss is recorded as a valid observation. An incomplete rollout preserves its observed work before refusing the probe endpoint. The existing source, candidate and paid-report guards still apply. The monitor supplies evidence to the caller and does not choose training data, update counts or return actions.

The successful fixture exercised the actual disposable BP probe and return path with fake Push environments. It recorded success, a complete miss and success at the three endpoints. Those fake outcomes demonstrate routing only. The second fixture injected a close error after the return update and Push control had returned. The observer retained the paid return, control and close attempt. The frozen source remained exact and every borrowed readout's weak reference expired after both calls.

## Verification

Physical checkout D:/Dev/Repositories/Circadian at 6b0c3a085cfdb5491c46f37275211000667a7ec1. TEMP, TMP and TMPDIR pointed to D:/Dev/_Temp. One numerical thread, no pytest plugin autoload or bytecode, and a 20 s host backstop.

~~~powershell
$paths = @('scripts/push_cube_continuation_study.py','tests/test_push_retention_observer.py')
& .venv/Scripts/ruff.exe format --check @paths
& .venv/Scripts/ruff.exe check --no-cache @paths
& .venv/Scripts/python.exe -B -m mypy --follow-imports=silent --cache-dir D:/Dev/_Temp/circadian-450-mypy-win @paths
& .venv/Scripts/python.exe -B -m mypy --platform linux --follow-imports=silent --cache-dir D:/Dev/_Temp/circadian-450-mypy-linux @paths
git diff --check
& .venv/Scripts/python.exe -B -m pytest -o addopts= -q -p no:cacheprovider tests/test_push_retention_observer.py
~~~

Eight tests passed in 4.66 s (5.222 s host). Ruff, both mypy targets and whitespace passed after correcting draft test collection annotations before execution. The ledger recorded two full-GGN attempts, two SGD attempts, 12 physical fixture row exposures including four replay exposures, six gradients, two solves, 38 forwards and 4,712 selected snapshots. Six fake factories, resets and controls returned. The fake close callback ran six times, while the native-shaped receipt correctly refused the final close return after the injected failure. Independent review accepted the patch, fixture behavior and work receipts. The fixture scope, logs and work ledger remain at artifacts/runs/push-retention-observer-20261109/.

No original training or probe data, real SDK, random initialization, actual adaptation experiment, final access, clean clone, full suite, CI or release ran. The referenced downloaded legacy prompt was absent, so the repository continuation workflow applied.

## Next action

Freeze and execute one bounded Push-to-Pick23-to-Push adaptation case through the existing disposable probe and return path. Recreate the successful TS12 Push continuation once, verify its saved metrics, then use the released Push17 TRAIN packet as the explicit rehearsal and return packet and the already declared Pick23 probe training packet for acquisition. The existing Pick24 probe-test packet stays score-only and final data stays inaccessible. Use the fixed Push17 monitor at each stage and retain the existing Pick23 native acquisition readout. Freeze update count, replay charges, observer work and all resource caps before execution. Recovery requires an observed loss and subsequent regained success. Previously accepted Pick23 acquisition and Pick17 maintenance remain separate evidence. Parents #18/#21/#23, comparative science and release remain open.
