# Frozen MiniGrid games at recurring fit prefixes

2026-11-09 · R4.2-MG.JC.READOUT · [Issue #475](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/475#issuecomment-6740798033)

The prior #474 turn was progress. It exposed detached states from the two
ordinary recurring fit modes after the original training budget and receipts
were checked. This increment uses those states in the existing frozen evaluator.

Call `evaluate_context_linear_stream_checkpoint` with `recurring_catalogue=True`
and `recurring_prefix=True`. Pass an untouched `ContextLinearLearner`, the
snapshot, the original zero-update and zero-replay readout budget, and a
boundary check. The accepted geometry is fixed.

| Fit update | Cumulative fit rows | Latest rows per cue head |
| --- | ---: | ---: |
| 2 | 18 | 9 |
| 6 | 108 | 27 |
| 8 | 180 | 36 |

The games use original G TRAIN blue and red, then original A TRAIN blue and
red. They retain seed 17, the 16-step limit, and the existing frozen scorer.
The report identifies the recurring prefix and its source fit counts. The
ordinary recurring call still admits update 10 with 252 rows and two 36-row
heads. Other readout modes keep their existing admission rules.

The new tests run both real stream controls through the detached handoff and
existing evaluator, using a literal solver and scripted environments. Per
control they verify ten paid fits, 48 TRAIN scores, three prefix readouts and
the default final readout. Each of the 16 scripted games uses two steps and
closes. Nine refusal cases cover geometry, failed fit work, mode mixing and
the absence of an explicit opt-in. Independent review accepted the final
source and the scope of this evidence.

## Verification

From physical `D:\Dev\Repositories\Circadian`, with process-local `TEMP`,
`TMP`, `TMPDIR` and test tool caches on D:. Interpreter `.venv\Scripts\python.exe`.

```powershell
python -c 'import subprocess, sys; sys.exit(subprocess.run([sys.executable, *sys.argv[1:]], timeout=30).returncode)' -m pytest -q -p no:cacheprovider tests/test_recurring_affine_readout.py tests/test_recurring_current_control.py tests/test_recurring_current_workflow.py
$files = 'src/adapters/minigrid_policy_evaluation.py', 'tests/test_recurring_affine_readout.py'
python -m ruff format --check @files
python -m ruff check @files
python -m mypy --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-475 @files
python -m mypy --platform linux --follow-imports=silent --cache-dir D:\Dev\_Temp\circadian-mypy-475-linux @files
git diff --check -- @files
```

87 focused tests passed in 9.23 seconds command wall. Both Ruff checks, both
mypy targets and the scoped diff passed. The draft format check flagged a
long test signature, which was wrapped before the combined run. No numerical
solves, native games, final or probe layouts, historical raw reports, full
suite, clean clone, CI or release checks ran. No experimental capture was generated.

## Next scientific increment

Native #397 measured a G miss and an A success at update 10 for both cues.
Joint #124 and installed #127 report successes on all four games. Their game
recipes match the proposed prefix games, but the final evidence comes from
separate historical runs. Reuse the accepted summaries at that scope. Keep
the spent #397 raw report untouched.

Freeze and review one paired local protocol using a shared original A/B/C/G
TRAIN roster, each existing fit control once, and only the three prefix
readouts per control. The fixed roster implies 20 fits, 504 fit-row exposures,
24 readout games and at most 384 readout steps before collection costs. Set
wall, memory, capture and failure limits before execution. Use G at updates 6
and 8 to observe acquisition, and A at updates 2, 6 and 8 to observe retention
and loss. Treat update-10 recovery as historical unless the state and input
provenance can be paired. Acquisition, recovery, generalization, matched
computation and circadian benefit remain open. Parents #18/#21/#23/#33 remain open.
