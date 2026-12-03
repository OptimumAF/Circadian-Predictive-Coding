# Paired MiniGrid recovery after A returns

2026-11-09 · R4.2-MG.JC.RETURN.NATIVE · [Issue #477](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/477#issuecomment-6741054126)

Repeated-current fitting recovered both A cues when A returned and lost both
G cues it had acquired. Joint reuse kept both A and both G cues solvable. The
return readout used the two exact saved policies from #476, with zero new
fitting, training updates, replay or optimizer work.

| Control | A successes at updates 2 / 6 / 8 / 10 | G successes at updates 6 / 8 / 10 |
| --- | --- | --- |
| Joint reuse | 2/2 · 2/2 · 2/2 · 2/2 | 0/2 · 2/2 · 2/2 |
| Repeated current | 2/2 · 0/2 · 0/2 · 2/2 | 0/2 · 2/2 · 0/2 |

At update 10, each successful game terminated after nine steps with return
0.49375. Both repeated-current G games truncated after 16 steps with return
zero. All eight games used the same seed-17 original TRAIN cue pairs and
closed. The joint arm retained A without a measured loss, so A recovery is
observed only for repeated current. Earlier prefixes and costs are recorded
in the [paired acquisition report](recurring-affine-prefix-native-20261109.md).

Both fit histories used 252 physical fit rows per arm and the same batch
shapes. This comparison establishes a retention and recovery trade-off on
these fixed TRAIN resets. Reliability, generalization, matched computation
and circadian benefit remain open. Historical #397/#124/#127 results remain
separate references.

## Execution and verification

The prior #476 turn was progress. No production source changed. The driver
read the accepted 2,025,134-byte #476 capture once, checked SHA-256 and paid
receipts, and admitted both 10-fit/252-row snapshots with the existing decoder.
The original training clocks, budgets and receipts remained provenance.
The frozen owner and caller RNG checks passed. The readout recorded eight
resets and 86 returned predictions/steps, split 36 joint and 50 repeated
current, with zero raw saved-score forwards.

The sole reviewed native command exited 0 in 1.445 seconds command wall.
Measured body wall was 1.123 seconds with 73,904,128 B sampled peak process
RSS. Capture `actual.json` was 377,695 B, SHA-256
`e399f02afab829a8651e1f541dce5aa8ec1c3da6641dcb3283b88c22780f5ff2`.
Independent PRE and POST accepted the protocol, exact source, paid evidence
and observed outcomes. Lead and reviewer each read the new capture once for
scalar projection. No raw #397 data was read. [Protocol and exact native command](../../artifacts/runs/recurring-affine-return-native-20261109/PROTOCOL.md)

```powershell
$f = 'artifacts/runs/recurring-affine-return-native-20261109/execute.py'
python -m ruff format --check $f
python -m ruff check $f
python -m mypy --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-477 $f
python -m mypy --platform linux --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-477-linux $f
git diff --check -- scripts/run_minigrid_linear_fit_control.py src/adapters/minigrid_policy_evaluation.py tests/test_recurring_current_control.py
```

All listed checks passed. AST/module resolution and installed version checks
also passed. The accepted #475 literal gate was reused. The one-case native
allowance is spent. No new model tests, probes, final-layout games, full
suite, clean clone, CI or release work ran.

## Next action

Move beyond the completed fixed affine TRAIN comparison. R2.1 diagnostics
and disposable probe fitting already exist. #411 left native retention
incomplete, #413 finished with negative native results, and #432 observed
fresh-task acquisition with old-task retention in one private neural
rehearsal case. The existing `run_continuous_probe` return lane requires
BP-only joint rehearsal with full-network fitting. The ordinary isolated
SGD probe is already a separate path. Next test the admission boundary for
an isolated, matched SGD return across BP, PC, neutral CPC and active CPC
using the existing endpoint-observer fixtures. Establish which roles and
paid state can be reused before adding a shared return or scheduling any
native fit. Keep the spent cases and all negatives. Parents
#18/#21/#23/#33 remain open.
