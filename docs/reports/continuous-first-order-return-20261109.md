# Isolated first-order probe and old-task return

2026-11-09 · R2.1-CTRL.RETURN.ADMISSION · [Issue #478](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/478)

The prior #477 turn completed a native affine recovery comparison. The existing
continuous TRAIN runner already supports A/B/A for all four families, and the
ordinary disposable probe already supports four-family before/after readouts.
The missing composition was a private fresh update followed by an original old
TRAIN return without BP-specific full-network rehearsal. The older four-family
replay comparison and native results #411/#413/#432 retain their original scope.

```python
report = run_continuous_probe(
    source,
    probe_plan,
    training_readouts=(old_train,),
    return_training=old_train,
    first_order_return=True,
    endpoint_observer=observe,
)
```

The opt-in uses the existing native update of each family. It admits an ordinary
unweighted probe and one original old TRAIN packet that exactly matches a
declared readout. Both stages score the same old TRAIN and fresh `probe_test`
episodes. Fresh test labels stay score-only. The return has a separate
one-update budget and logical clock, created before acquisition. The existing
guarded observer exposes `before_probe`, `after_probe` and `after_return` on
private readouts. The report retains acquisition and return receipts separately.
An acquisition observer refusal prevents the return. A return observer refusal
retains both paid updates. The default probe, BP full-network rehearsal return
and retained-nearest return keep their existing interfaces and reports.

## Verification

From physical `D:\Dev\Repositories\Circadian` with process-local `TEMP`,
`TMP`, `TMPDIR` and tool caches on D:, with the local `.venv` and one BLAS/OMP
thread for the focused test commands.

```powershell
$run = 'import subprocess, sys, time; t=time.perf_counter(); status=subprocess.run([sys.executable, *sys.argv[2:]], timeout=int(sys.argv[1])).returncode; print(f"Fixture wall {time.perf_counter()-t:.3f}s"); sys.exit(status)'
python -c $run 25 -m pytest -q -p no:cacheprovider tests/test_continuous_first_order_return.py tests/test_continuous_bp_return.py tests/test_retained_memory_return.py
$files = 'src/adapters/continuous_probe.py', 'src/adapters/continuous_nearest_return.py', 'tests/test_continuous_first_order_return.py'
python -m ruff format --check @files
python -m ruff check @files
python -m mypy --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-478 @files
python -m mypy --platform linux --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-478-linux @files
git diff --check -- @files
```

The final run passed 41 cases in 17.046 seconds, including 17 new and 24 legacy
cases. The new suite used four tiny initialized policies and eleven two-row
updates including the paid observer-failure cases. It checked exact input
roles and rows, detached source state, equivalent boundary scores, local
delayed receipts and rejection of mixed or undeclared return requests.

Earlier invocations passed 11 tests in 9.40 seconds, then 12 new tests in
9.69 seconds and 24 legacy cases in 8.88 seconds. Draft Ruff and mypy findings
on wrapping and annotations were corrected. Independent review found a
direct-entry admission gap that allowed requests the public wrapper refused.
The composition now rejects replay options and non-plain plans before either
update, and five direct-entry cases verify the refusal. The first 41-case
run passed fixtures and failed mypy on a test dictionary annotation. The
final exact-tree fixtures, Ruff, Windows/Linux-target mypy and diff passed.
Independent re-review accepted the corrected composition and scoped fixture
evidence.

This is correctness evidence on synthetic arrays. The new path performs the
same scheduled updates and row exposures across families. Each family still
has its own objective and computation, including PC inference and CPC wake
work. No fresh-task success, old-task recovery, matched computation or CPC
advantage follows. No original data, native simulator, final evaluation,
full suite, clean clone, CI, release checks or comparative artifact ran.

Next connect the existing first-order `after_return` observer to the existing
`run_frozen_rollout` in the fixed 23/24 and old TRAIN endpoint fixture. The
four families already pass the frozen fresh scoring fixtures. Verify same
reset roles, closure and frozen ownership at the composed return boundary
before selecting any native comparison. Parents #18/#21/#23/#33 remain open.
