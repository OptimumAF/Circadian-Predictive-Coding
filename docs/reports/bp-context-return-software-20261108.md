# R2.1-CTRL.RETURN full-network BP software qualification

[Scoped issue #435](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/435#issuecomment-6734878113)

## Behavior

The existing continuous probe accepts `return_training=old_episode` when exact BP uses explicit joint rehearsal. The return packet must equal one of the declared old TRAIN readouts. The existing composer admits its one-update budget and clock before B acquisition. After B finishes, the same delayed-label loop runs one ordinary SGD update on the disposable successor. The original checkpoint and actor remain frozen. Both B views and the old monitors are score-only in this return phase. Final roles are rejected, and no promotion or adapted learner export is available. Existing single-stage and retained-nearest paths remain available with their original defaults.

The successful literal fixture used one joint fit on four rows, including two separately charged A replay rows, then one ordinary return fit on two A rows. The return began at the exact B endpoint with identical scores. It recorded one deferred poll before the A label, one paid A receipt, two A training rows, and four score rows each for the B training view, B held-out view and A monitor across the pre/post return checkpoints. The result exposes the A return gain and B fit delta. A failing after-return observer preserved both stages' paid work and the actual refusal. These fixtures establish the software boundary and accounting. Native recovery and transfer, meaningful retained usefulness, CPC comparisons and release qualification remain open.

## Validation

Physical D checkout at `6b0c3a085cfdb5491c46f37275211000667a7ec1`, with inherited #433 edits preserved. Stage `artifacts/runs/bp-context-return-software-20261108/` contains the prospective protocol, exact selectors, logs, status and two existing regression meters. Project temp was on D: and numerical thread settings were one. All three pytest children had a 45-second process-specific backstop.

```powershell
$stage = 'artifacts/runs/bp-context-return-software-20261108'
$paths = @('src/adapters/continuous_probe.py','src/adapters/continuous_nearest_return.py','tests/test_continuous_bp_return.py')
& .venv/Scripts/python.exe -B -m pytest -o addopts= -q -p no:cacheprovider tests/test_continuous_bp_return.py
$selectors = Get-Content "$stage/combined.selectors"
& .venv/Scripts/python.exe -B -m pytest -o addopts= -q -p no:cacheprovider @selectors
& .venv/Scripts/ruff.exe format --check @paths
& .venv/Scripts/ruff.exe check --no-cache @paths
& .venv/Scripts/python.exe -B -m mypy --follow-imports=silent @paths
& .venv/Scripts/python.exe -B -m mypy --platform linux --follow-imports=silent @paths
git diff --check
```

- Initial focused exit 1, 7 passed and 1 failed in 3.04 s. The final work guard masked an ordinary observer failure because the exception path replaced intact paid containers. The fix restores trusted data only when the paid evidence itself has changed.
- Independent source review caught a dispatch order that could ignore a requested return in zero-velocity mode and a missing B fit metric. Both were corrected. The second focused exit 1 had 8 passed and 1 failed in 3.08 s. The added zero-velocity regression used an invalid full-fit plan. The final fixture uses a valid paired SGD plan and verifies refusal before fitting.
- Final combined exit 0, 42 passed in 9.60 s (10.015 s host). The retained-nearest regression recorded 24 updates on 54 input rows and 84,172,800 B process peak RSS. The existing four-family endpoint regression used 32 draws, 8 SGD attempts and returns, 16 training rows and 48 prediction rows. Both stayed within their existing literal limits. The new BP fixtures used no model initialization or RNG.
- Scoped Ruff, format and default and Linux-target mypy passed. The first mypy run caught an untyped fixture list, now annotated. Independent review accepted the amended source, and the lead executed and checked the tests. No independent replication occurred.

The full suite, original checkpoint reads, historical reruns, native SDK, CI, clean-install and release checks were skipped. The legacy external execution-prompt file was absent at its named Downloads path. Current versioned AGENTS.md and AGENT_PROMPT.md provided the active workflow.

## Next action

The #432 producer's terminal schema retains B readouts and counters. It does not export the private B model. Draft one prospective native protocol that restores the qualified #410 source, reconstructs the fixed #432 B fit prefix only as needed to reproduce the paid endpoint, then runs one ordinary A return and obtains fresh, frozen B readouts. Bind the A packet prospectively from the original ordered TRAIN roster. Reuse the accepted earlier endpoint results where valid. Keep final evaluation unavailable and preserve the earlier reserved and guard misses. This software increment grants no native or model allowance.
