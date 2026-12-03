# Recurring affine MiniGrid checkpoint handoff

2026-11-09 · R4.2-MG.JC.CHECKPOINT · [Issue #474](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/474#issuecomment-6740709523)

The accepted restored three-update capture and isolated R2.1 diagnostics already
exist. #473 found no Pick19 recovery benefit from the fixed weighted return.
The recurring MiniGrid evidence offers a shorter route to native acquisition
and loss measurements. #397 measured the current-only final G miss and returned
A success, but did not play the intermediate states. The joint final controls
in #124 and #127 still need qualification for the new comparison.

`run_context_linear_stream(..., recurring_checkpoint_observer=receive)` accepts
the observer in the ordinary recurring joint and current-only TRAIN modes.
`receive` gets one tuple of `(update, snapshot)` pairs at 2, 6 and 8. The runner
copies the existing in-memory snapshots, with 18, 108 and 180 cumulative fit
rows respectively. All ten fits and 48 TRAIN scores finish before handoff.
The runner compares captured receipts with the finished stream and rechecks
the original wall/RSS budget with the sampler live. The existing update-10
observer runs first when both are supplied. Consumer work needs its own budget.

The final-tree literal fixture exercised both controls through the ordinary
stream. It also covered a ninth-fit loss, replaced receipt capture, and a
91-second fake-clock jump during capture. The latter two retain their paid
evidence. The deadline case preserves all ten receipts and suppresses both
callbacks. The fit and score ports use literals throughout this test file.

## Verification

From `D:\Dev\Repositories\Circadian`, with process-local `TEMP` and `TMP`
on `D:\Dev\_Temp`, `PYTHONDONTWRITEBYTECODE=1` and Ruff/mypy caches on D:.
The interpreter was `.venv\Scripts\python.exe`.

```powershell
python -c 'import subprocess, sys; sys.exit(subprocess.run([sys.executable, *sys.argv[1:]], timeout=15).returncode)' -m pytest -q -p no:cacheprovider tests/test_recurring_current_control.py
$files = 'scripts/run_minigrid_linear_fit_control.py', 'tests/test_recurring_current_control.py'
python -m ruff format --check @files
python -m ruff check @files
python -m mypy --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-474 @files
python -m mypy --platform linux --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-474-linux @files
git diff --check -- @files
```

The final run passed 47 cases in 4.29 seconds command wall time. Both Ruff
checks, both mypy targets and the scoped diff passed. The earlier 30-second
and 15-second allowances ran 46 cases in 4.35 and 4.18 seconds. The first
mypy runs found a reused local name and a missing test annotation. Independent
review then found the receipt-capture deadline gap. The final budget check
and fake-clock fixture closed it, and the reviewer accepted the combined patch.

No numerical solver, simulator, historical raw-model reread, probe or final
layouts were used. No experiment artifact was generated. The full suite,
clean-clone, CI and release gates were skipped. Fixture acceptance establishes
the handoff and refusal behavior. Native acquisition, retention and recovery,
generalization, matched computation and circadian benefit remain open.

Next fixture-test exact 2/6/8 admission in the existing frozen evaluator for
the original A/G TRAIN blue/red games while preserving update-10 defaults.
Then freeze and review one matched local protocol before native work, and
qualify #397/#124/#127 for reuse. Parents #18/#21/#23/#33 remain open.
