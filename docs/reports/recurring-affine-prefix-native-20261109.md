# Paired MiniGrid acquisition and retention

2026-11-09 · R4.2-MG.JC.PREFIX.NATIVE · [Issue #476](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/476)

Both affine controls acquired G after its TRAIN pair arrived. Joint reuse
kept both A cues solvable at every measured prefix. The repeated-current
control lost A after C and still missed it after G. Both controls used the
same 72 original TRAIN rows and the same fit batch sizes. This is one fixed
known-TRAIN comparison at seed 17.

| Control | Update | G, each cue | A, each cue |
| --- | ---: | --- | --- |
| Joint | 2 | Miss, 0 return, 16 steps, truncated | Success, 0.49375 return, 9 steps |
| Joint | 6 | Miss, 0 return, 16 steps, truncated | Success, 0.49375 return, 9 steps |
| Joint | 8 | Success, 0.49375 return, 9 steps | Success, 0.49375 return, 9 steps |
| Repeated current | 2 | Miss, 0 return, 16 steps, truncated | Success, 0.49375 return, 9 steps |
| Repeated current | 6 | Miss, 0 return, 16 steps, truncated | Miss, −1 return, 7 steps, terminated |
| Repeated current | 8 | Success, 0.49375 return, 9 steps | Miss, 0 return, 16 steps, truncated |

Each row summarizes two G and two A games. Every success terminated without
truncation. All 24 readout environments and both G teacher environments
closed. The A miss at update 6 had a different ending from the A miss at
update 8. Neither ending was a runtime failure.

Historical #397 observed both A cues succeed and both G cues miss after the A
return at update 10. Historical joint #124/#127 solved all four games. The
#397 core layout and physics source pins match the current checkout, and the
reported game recipes agree. The historical runs used separate fits and
collections, so A recovery and G retention after return remain open for the
paired case. No historical raw capture or model was reloaded.

## Observed costs

| Work | Joint | Repeated current |
| --- | ---: | ---: |
| Returned fits and paid receipts | 10 | 10 |
| Physical fit rows | 252 | 252 |
| Arrival exposures, including 18 returned A rows | 90 | 90 |
| Joint old-row exposures | 162 | 0 |
| Extra current-row exposures | 0 | 162 |
| Peak retained bank rows | 54 | 0 |
| Materialized input array bytes | 598,752 | 598,752 |
| TRAIN scoring calls / rows | 48 / 432 | 48 / 432 |
| Native readout resets / steps / predictions | 12 / 136 / 136 | 12 / 146 / 146 |

All 20 attempted fits returned. There were 18 shared teacher steps in
addition to 282 native readout steps, for 300 total. The zero-update and
zero-replay readout session retained its original limits across all six
checkpoints. Source, actor, frozen owner and caller RNG checks passed. Local
Gym draws were unmeasured. Equal row exposure and batch shapes leave rank,
memory, total compute and timing comparisons open.

## Execution and verification

The prior #475 turn was progress. This turn adds only the local study driver,
protocol and evidence, and reuses the accepted #474/#475 implementation and
87-case gate. No production behavior changed. The protocol contains the exact
native command and prospective limits. [Frozen protocol](../../artifacts/runs/recurring-affine-prefix-native-20261109/PROTOCOL.md)

Before launch, the driver passed Ruff format/lint and Windows/Linux-target
mypy with `--follow-imports=silent`. AST and module-resolution checks verified
the exact file and the absence of a capture. Installed dependency metadata
matched Python 3.14.7, NumPy 2.4.6, MiniGrid 3.1.0 and Gymnasium 1.2.3.
Scoped diff passed. The first Ruff check requested a line wrap, fixed before
the final checks and review. Independent PRE accepted the frozen source.

```powershell
$f = 'artifacts/runs/recurring-affine-prefix-native-20261109/execute.py'
python -m ruff format --check $f
python -m ruff check $f
python -m mypy --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-476 $f
python -m mypy --platform linux --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-476-linux $f
git diff --check -- scripts/run_minigrid_linear_fit_control.py src/adapters/minigrid_policy_evaluation.py tests/test_recurring_current_control.py
```

The sole native command exited 0 in 3.645 seconds command wall. The measured
body took 3.252 seconds with 86,405,120 B sampled peak process RSS. Capture
`actual.json` was 2,025,134 B, SHA-256
`b9dd4f30a24f76046a43a6a293bdda391c977ffded4f094196a8a291bb3c6858`.
A single lead readback used Python `Path.read_bytes`, `json.loads` and
`hashlib.sha256` to check the artifact and project the costs and episodes.
Independent POST used one bounded read and accepted the exact fit roster,
game geometry, ending reasons, costs, state isolation and scoped interpretation.
The native allowance is spent. Final/probe games, update-10 games, the full
suite, clean clone, CI and release gates were skipped.

Next qualify the two already saved update-10 states in this paired capture
with the existing snapshot decoder. Freeze a separate zero-fit readout of
the same eight known-TRAIN games before running it. That would test whether
A returns and whether G stays solvable on the exact paired fits. No new
seed, fit, metric or final-layout work is needed for that question. Parents
#18/#21/#23/#33 and generalization, reliability and CPC benefit remain open.
