# Fixed indexed TRAIN rows for joint rehearsal

The existing disposable BP joint fit now accepts `replay_row_indices`.
This lets a prospective Push/Pick composition comparison keep the same
18 replay rows per wake as #451 while using original held Pick supervision
identified in #456. Full-bank replay remains the default.
[Accepted issue evidence](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/457#issuecomment-6738084237) · [TRAIN support](pick-train-goal-x-20261109.md)

The stream bank admission still validates and owns each complete TRAIN
source and applies full retained row/byte limits. The indexed joint BP
route then admits exactly one nonempty tuple of strictly increasing
source indices per episode. It uses the original observation and target
at each index in bank order. A sampled packet never becomes a synthetic
episode, and its observations keep the recorded causal history.
The caller must also supply the complete sources as old TRAIN readouts.
Probe-test is scored only. The separate ordinary return continues
to train on the complete declared old TRAIN episode.

`src/adapters/continuous_probe_rehearsal.py` binds indices, original
sources and selected joint arrays using its existing guard. The public
probe and BP return adapters forward the option. Reports preserve full
retained rows and bytes and show the selected source indices, spans
and per-fit replay count. The original replay budget pays the selected
exposures before a fit, including a fit that subsequently fails.
[Usage](../private-continuous-rehearsal.md#fixed-indexed-train-rehearsal)

## Verification

The final focused run returned 64 passes in 4.74 s (5.180 s host).
The indexed integration exercised a real tiny full-network fit on two
probe rows and two selected old rows, with two replay charges and a
separate two-row SGD return. A separate case performed a three-row fit
and refused a second one after its single selected replay exposure
exhausted the budget. An injected three-row native refusal kept its
one replay charge. New fixtures verify exact original array order,
causal TS12 history, role and source refusal, separate retention and
exposure limits, corrupted indices and unchanged source state. The
reused rehearsal and return tests cover their existing tiny-fit
budgets. Selected stream tests cover complete bank admission.

```powershell
.venv/Scripts/python.exe -B -m pytest -o addopts= -q -p no:cacheprovider --basetemp=D:/Dev/_Temp/circadian-457-fixtures-accepted tests/test_indexed_continuous_rehearsal.py tests/test_private_continuous_rehearsal.py tests/test_continuous_bp_return.py tests/test_continuous_stream_rehearsal.py::test_should_own_complete_bank_and_charge_declared_numeric_payload_only tests/test_continuous_stream_rehearsal.py::test_should_refuse_unbounded_or_mixed_bank_before_any_training
```

The initial suite reported 62 passes and one failed strict-descent
literal fixture. A one-test reproduction confirmed the rejection.
The adjusted fixture kept distinct observations and the original
target pairs. The next suite reported 63 passes and one history
fixture failure because the simulated executed actions had not been
converted to exact float32. The test now performs that conversion
at the literal execution boundary. Initial mypy annotation failures
were corrected. The production optimizer and history validation
were unchanged by these fixture fixes. All four test invocations
used 16.534 s of the 35 s host allowance. Stdout and stderr remain
under `artifacts/runs/indexed-train-rehearsal-20261109/`.

Final Ruff format/check, Windows/Linux mypy and `git diff --check`
passed. Independent source and fixture review accepted role isolation,
retained-versus-charged rows, the fixed packet and ordinary return.
There was no original data access, SDK, simulator, native comparison,
final evaluation, full suite, clean clone, CI or release check.

Next freeze a fixed 18-row mixed replay roster from the original
TRAIN sources at the same #451 warm-up, wake and row dose. Retain
Push17 rows and include held Pick negative-X examples in the
25–50 mm band. Freeze deterministic indices before any outcome read,
qualify reuse of the Push-only control, and measure unassisted
acquisition, retention and return on the original resets. Native
usefulness, recovery, comparative CPC and release remain open in
#18/#21/#23.
