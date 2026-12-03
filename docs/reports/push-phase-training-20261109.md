# Released Push17 phase training inputs

R2.1-PUSH.PHASE.TRAIN adds read_push_phase_training_pairs(path) to the existing Push release reader. The default TS12 reader still returns its original ContinuousEpisode. Both entry points share the same digest, TRAIN release, command receipt, cost and export checks. The new entry point returns 18 ordered TS17 inputs and the original four-axis native actions. [Owning issue](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/446)

Each input uses the released pre-action physical state and the same causal encoder as the frozen rollout. The TS12 prefix must equal the released observation. The next history uses the native action bound by the returned receipt, and the phase carries forward from the current encoder output. Saved teacher stage labels do not enter the feature. No terminal feature is fabricated from a future frame. The exact frozen targets, order and values remain unchanged.

One bounded projection of the original 71,913-byte Push17 TRAIN release returned all 18 rows and 18 successful phase calls. It produced six align, five descend and seven push inputs, in that order. The release contains no close or hold inputs. This is observed support for this one demonstration. It supplies no estimate of policy quality, native reachability of other phases, or held-out performance.

## Verification

Physical checkout D:/Dev/Repositories/Circadian at 6b0c3a085cfdb5491c46f37275211000667a7ec1. TEMP, TMP and TMPDIR pointed to D:/Dev/_Temp. One numerical thread, no bytecode, and separate 20 s host backstops. The fixture process disabled automatic pytest plugin loading. The one released projection ran with PYTHONPATH set to the repository, both spent markers, and four reviewed source hashes checked before and after.

~~~powershell
$stage = 'artifacts/runs/push-phase-training-20261109'
$paths = @('scripts/push_cube_continuation_study.py','tests/test_push_phase_training.py')
& .venv/Scripts/ruff.exe format --check @paths
& .venv/Scripts/ruff.exe check --no-cache @paths
& .venv/Scripts/python.exe -B -m mypy --follow-imports=silent --cache-dir D:/Dev/_Temp/circadian-446-mypy-win @paths
& .venv/Scripts/python.exe -B -m mypy --platform linux --follow-imports=silent --cache-dir D:/Dev/_Temp/circadian-446-mypy-linux @paths
& .venv/Scripts/python.exe -B -m pytest -o addopts= -q -p no:cacheprovider tests/test_push_phase_training.py tests/test_push_cube_continuation_study.py::test_should_rehydrate_only_the_bound_successful_eighteen_row_training_release tests/test_push_cube_continuation_study.py::test_should_refuse_replaced_receipt_or_export_without_requerying_any_labels
& .venv/Scripts/ruff.exe format "$stage/project.py"
& .venv/Scripts/ruff.exe check --no-cache "$stage/project.py"
& .venv/Scripts/python.exe -B -m mypy --follow-imports=silent --cache-dir D:/Dev/_Temp/circadian-446-mypy-win "$stage/project.py"
& .venv/Scripts/python.exe -B "$stage/project.py"
git diff --check
~~~

12 tests passed in 1.20 s (1.627 s host). Seven new cases check order, history, targets, lack of stage input, refusal of changed digest, authority, geometry, action receipt and seed, and refusal of an inconsistent projected prefix. Five existing reader cases passed. Ruff, both mypy targets for changed repository code, Windows mypy for the runner and whitespace checks passed. Independent PRE accepted the code, limits and frozen input binding. Reviewed SHA-256 values below are for module, test, runner and scope in that order.

~~~text
984f8d0ab2a1c300e045e950148dcf1d608a8682ed89471f04fc1a81b493a5e7
45eb8d2d300f48c657b63831333984874f77c0cb298d227b651ad326381c6ddf
21cb6f0c00fc0a06d192ff5d6a0b500b1db71933a9173bd188ca63474bff16b9
7ae7845b4c4f3d2c34d995229328a5d14637ea8f939c56a72bea7d83ca713279
~~~

One projection exited 0 in 0.736 s host and 0.00383 s measured body. It used one exact digest-checked read through the existing 1,048,577-byte request cap, with 71,913 source bytes and 639 B of scalar logs. The stage occupied 5,054 B before the host receipt. Independent POST checked 747 B of scalar receipts and accepted the scoped result. No action values or original state vectors were exported. Scope, runner, logs and receipts remain at artifacts/runs/push-phase-training-20261109/. No teacher decisions, fitted learner, RNG, optimizer, simulator, probe or final data ran. Full suite, clean clone, CI and release were skipped. The referenced legacy downloaded prompt was absent, and the current repository prompt supplied the workflow.

## Next action

Implement and literal-test a matched TS12/TS17 BP initialization for a bounded conventional comparison. Use the exact same TS12 source and optimizer state for both, with the TS17 branch initially appending zero phase weights and velocity. Verify initial command parity, then freeze equal row/update exposure and the same known-reset native readout before actual training. Preserve every previous failure. The release lacks close and hold training examples, so those indicators start untrained. Acquisition, retention, context return, comparative CPC and release remain open.
