# Matched Push phase initialization

R2.1-PUSH.PHASE.INIT adds fork_push_phase_policy(source) beside the existing Push rollout and TRAIN release reader. An ordinary fork and the TS17 fork inherit identical BP parameters, velocity, counters and policy settings. The TS17 branch uses the matching action spec and appends five zero input rows to the first-layer parameters and velocity. It owns its arrays and does not reinitialize the learner or draw random values. It refuses incompatible source type, input width, training role and observation standardization. [Owning issue](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/447)

In a literal fixture, both forks produced the same initial native32 commands, preserved independent storage and left their shared source unchanged. One two-row SGD update in each fork produced matching original parameter and velocity slices within the declared tolerance. The two active phase rows changed, and the three absent rows stayed exactly zero.

The saved-source parity run restored the exact #410 TS12 state at 80 updates and 17,600 training rows, then scored the same 18 released Push17 TRAIN inputs under TS12 and TS17. All 72 initial native32 command values matched by bit pattern. Maximum float64 command difference was 0.0. This qualifies initial command parity on this exact panel. The case performed zero saved-source updates or native controls.

## Verification

Physical checkout D:/Dev/Repositories/Circadian at 6b0c3a085cfdb5491c46f37275211000667a7ec1. TEMP, TMP and TMPDIR were D:/Dev/_Temp. Windows fixtures used one numerical thread, no automatic pytest plugin loading or bytecode, and a 20 s host backstop.

~~~powershell
$stage = 'artifacts/runs/push-phase-initialization-20261109'
$paths = @('scripts/push_cube_continuation_study.py','tests/test_push_phase_initialization.py',"$stage/study.py")
& .venv/Scripts/ruff.exe format --check @paths
& .venv/Scripts/ruff.exe check --no-cache @paths
& .venv/Scripts/python.exe -B -m mypy --follow-imports=silent --cache-dir D:/Dev/_Temp/circadian-447-mypy-win @paths
& .venv/Scripts/python.exe -B -m mypy --platform linux --follow-imports=silent --cache-dir D:/Dev/_Temp/circadian-447-mypy-linux @paths
$tokens = $null
$errors = $null
$null = [System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path "$stage/run-case.ps1").Path,[ref]$tokens,[ref]$errors)
git diff --check
& .venv/Scripts/python.exe -B -m pytest -o addopts= -q -p no:cacheprovider tests/test_push_phase_initialization.py
& "./$stage/run-case.ps1"
~~~

Six tests passed in 0.98 s (1.438 s host). Four literal forwards covered 14 rows, including two SGD updates with four total row exposures. The initial Windows mypy check returned three diagnostics for a missing test list annotation and a variable reused across state and command arrays. The corrected tests and all scoped checks passed before fixtures or original inputs. Independent PRE accepted the implementation and frozen procedure. The six reviewed hashes, in module, test, runner, protocol, launcher and phase-core order, held before and after execution.

~~~text
31ce5b2a43381bf353df3c10c9a21298fbd057809b37ac56d35771c16bf650ee
34f4a833c43ec1d9bf816409f93d1619841d9418be4c357bb89a993ba1ea6141
0231f76a03b1fb8a4159614416c09aa2b4ffad0ac3781cf58f4a7c0f2dfd8d8b
3d425584c5c911f82963c603821558ecaa703ddb0f95faee5120c7305c4480af
795ac0aaed3befec4ab941cd1f99ea95d04581e1b4cc429032adfaf938da5dad
ea58f22e86cbd71bd8b0448a49e0d75c449e7ee46d22b1826bb6ecc1ceba5980
~~~

The sole WSL Python 3.12.3 / NumPy 1.26.4 case exited 0 in 4.474 s host, 1.563 s body and 1.66 s GNU wall. Sampled peak RSS was 61,440,000 B and GNU peak was 60,088 KiB. Stage before the host receipt was 15,786 B with zero case logs. One read each returned 251,264 B of saved checkpoint and 71,913 B of released Push17 source, under 251,265 B and 1,048,577 B request limits. The case used exactly two forwards at (18,12) and (18,17), seven selected snapshots with 132,544 B copied, and 144 native32 conversions. The original state, owners, legacy NumPy RNG and all 14 reused source pins held. Independent POST read 1,558 B of scalar receipts and accepted initial parity on the fixed panel. Scope, launcher, source and receipts are retained at artifacts/runs/push-phase-initialization-20261109/. No simulator, replay, probe or final data ran. Full suite, clean clone, CI and release were skipped.

## Next action

Freeze and execute one small matched TS12/TS17 BP training and native Push17 comparison through the existing release reader and roll_push. Use the same source, 18 ordered targets, fixed SGD update count and seed-17 TRAIN rollout limits, and require initial parity before training. Preserve the original #410 and #441 outcomes and all costs. The phase release contains no close or hold input, so those phase rows receive no direct supervised gradient from this panel. Equal exposure leaves different feature computation, and one known reset will not establish generalization. Reliable acquisition, retention, context return, comparative CPC and release remain open.
