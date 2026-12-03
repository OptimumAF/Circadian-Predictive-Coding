# Phase-spanning 18-row TRAIN replay packet

R2.1-PICK.REPLAY.PHASE qualified a second fixed mixed replay packet
through the existing indexed rehearsal path. It preserves the #458
nine Push/nine Pick split. Within the complete B50 TRAIN episode,
the new rule uses four current-unheld rows before the first held
observation and five current-held rows. It samples evenly in source
order and includes both ends of each partition. The extra held row
fills the odd ninth slot. Official TRAIN grasp alone determines
phase membership. Pick24 outcomes, geometric thresholds and
commands supplied no selection signals. [Previous mixed packet](push-pick-mixed-replay-20261109.md)

| Original source partition | Available | Selected zero-based indices |
| --- | ---: | --- |
| Push17 TRAIN | 18 | 0, 2, 4, 6, 8, 10, 12, 14, 16 |
| B50 TRAIN before first held | 11 | 0, 3, 6, 10 |
| B50 TRAIN currently held | 34 | 11, 19, 27, 36, 46 |

The original bank remains 68 complete rows and 15,776 numeric bytes.
All 68 executed-history joins validated. The existing joint fit will
use 18 new probe TRAIN rows followed by these 18 old TRAIN rows.
Across 16 wakes the planned replay exposure is 288 rows. The original
full Push17 episode remains the return packet. The offline
qualification paid zero replay exposures. It establishes that the
packet is usable at the same fit dose and provides no native efficacy
result.

## Validation and cost

The actual indexed runner performed one literal 36-row joint
Gauss–Newton fit and charged exactly 18 old exposures. Its fixture
checked the ordered arrays against the source rows, kept target and
recorded history separate, and verified that the source owner did
not change. Other focused fixtures check the fixed quotas, complete
capacity, role refusal and causal closing-count refusal.

```powershell
$env:TEMP='D:\Dev\_Temp'
$env:TMP=$env:TEMP
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH='.;tests'
$env:MYPYPATH='tests'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$stage='artifacts/runs/pick-phase-spanning-replay-20261109'
.venv/Scripts/python.exe -B -m pytest -q -p no:cacheprovider --basetemp=D:/Dev/_Temp/circadian-461-fixtures "$stage/test_study.py"
.venv/Scripts/python.exe -B -m pytest -q -p no:cacheprovider --basetemp=D:/Dev/_Temp/circadian-461-fixtures-final "$stage/test_study.py"
.venv/Scripts/ruff.exe format --no-cache --check "$stage/study.py" "$stage/test_study.py"
.venv/Scripts/ruff.exe check --no-cache "$stage/study.py" "$stage/test_study.py"
.venv/Scripts/mypy.exe --cache-dir D:/Dev/_Temp/circadian-461-types --follow-imports=silent "$stage/study.py" "$stage/test_study.py"
.venv/Scripts/mypy.exe --platform linux --cache-dir D:/Dev/_Temp/circadian-461-types-linux --follow-imports=silent "$stage/study.py" "$stage/test_study.py"
& "./$stage/run-case.ps1"
git diff --check
```

The first fixture invocation passed four and failed two in 1.627 s.
The bad close-count case hit a constructor check before its intended
causal guard, and the two literal probe contexts differed. Those
fixtures and a missing test-only type annotation were corrected.
The final six tests passed in 1.593 s. Ruff, both mypy targets,
PowerShell parse and diff checks passed. Independent review accepted
the production study, the corrected fixtures and the terminal
receipts.

The one original TRAIN qualification exited 0 in 0.6898662 s host
and 0.013949400 s body with seven unchanged source pins. It opened
only the exact 166,439 B bundle and 71,913 B Push release, for
238,352 B returned, with 56,713,216 B sampled RSS and 17,510 B
stage files before the host receipt. Logs were empty. Protocol,
source and compact receipts are in `artifacts/runs/pick-phase-spanning-replay-20261109/`.
The original-source run used no model, SDK, simulator, reserved data
or final evaluation. Full suite, clean clone, CI and release were skipped.
Production source and previous evidence remain unchanged.

Next freeze one matched-dose native comparison of the new packet
and the #458 held-only mixed packet. Bind a common warm-up and the
exact saved #458 acquisition, and predeclare ordinary frozen Pick
TRAIN reset19 as the B-context readout. Use the original Push17
TRAIN readout and return packet to measure old-task retention.
Account for both reconstructions and all new controls before
launch. Keep the prior Pick24 comparison sealed from the candidate
workflow. Parents #18, #21 and #23 remain open.
[Accepted issue evidence](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/461#issuecomment-6738800512)
