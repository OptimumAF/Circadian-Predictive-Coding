# Causal Push phase rollout

R2.1-PUSH.PHASE.ROLLOUT wires the #444 phase feature into the existing frozen TRAIN rollout. Call roll_push(learner, label="phase", phase_observation=True) with an exact TRAIN BP learner using push_cube_phase_spec(). The opt-in rejects TS12, probe-trained learners and a recorded first-command substitution before creating the port. TS12 remains the default. The existing port and its physical transition report keep the 12-coordinate contract. [Owning issue](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/445)

Before each opted-in prediction, the loop uses the port's checked public state and matches the new feature's TS12 prefix to the port observation. It joins later observations to the preceding returned transition. After a control returns, it verifies the encoded next-history tail against the actual native action and advances only from that action. Phase names are retained in the opted-in report. The existing source guards, action bounds, paid prediction/control accounting, task outcome and cleanup apply.

A fake Push19 rollout delivered eight predictions and controls with phases close six times, then descend, then push. The feature used the actual float32-rounded prior action, including when it differed from the requested float64 value. A mismatched public state refused before prediction. A changed returned action or changed next observation stopped after one paid control and retained the transition and cleanup evidence. Default and one-command routes were rechecked in the same fixture process.

## Checks

Physical checkout D:/Dev/Repositories/Circadian at 6b0c3a085cfdb5491c46f37275211000667a7ec1. Existing changes were preserved. TEMP, TMP and TMPDIR were D:/Dev/_Temp. Fixtures used one numerical thread, disabled pytest plugin autoload and bytecode, and had a 20 s host backstop.

~~~powershell
$paths = @('scripts/push_cube_continuation_study.py','tests/test_push_phase_rollout.py')
& .venv/Scripts/ruff.exe format --check @paths
& .venv/Scripts/ruff.exe check --no-cache @paths
& .venv/Scripts/python.exe -B -m mypy --follow-imports=silent --cache-dir D:/Dev/_Temp/circadian-445-mypy-win @paths
& .venv/Scripts/python.exe -B -m mypy --platform linux --follow-imports=silent --cache-dir D:/Dev/_Temp/circadian-445-mypy-linux @paths
& .venv/Scripts/python.exe -B -m pytest -o addopts= -q -p no:cacheprovider tests/test_push_phase_rollout.py tests/test_push_first_command.py
git diff --check
~~~

21 tests passed in 1.92 s (2.979 s host), nine new phase-route cases and 12 existing first-command/default cases. The phase ledger recorded four fake factory/reset/close calls and ten returned controls/predictions. The other module recorded seven factory/reset/close calls, nine prediction calls and eight attempted controls with seven returns. Its lost native-return double is an expected fault fixture. All scoped checks passed with inherited line-ending notices. Independent review accepted the patch, observed counts and partial-result behavior. Phase names describe prepared inputs, so a partial phase list can include an input whose prediction did not return. Scope, logs and ledgers are at artifacts/runs/push-phase-rollout-20261109/. No actual SDK, BP arithmetic, RNG, original scientific data, final data or experiment ran. Full suite, clean clone, CI and release were skipped.

## Next action

Use the checked raw pre-action states and returned actions already carried by the existing Push17 TRAIN release reader to implement the matching offline TS17 batch projection. Reconstruct history from each returned action, match every TS12 prefix and preserve the exact row order and targets. Test on literal data before any bounded original-input access or fit. Use the stored pre-action states directly to avoid guessing geometry or a terminal phase. Learned performance, acquisition, retention, recovery, comparative CPC and release remain open.
