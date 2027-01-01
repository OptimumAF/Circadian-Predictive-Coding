# Historical continual-strength saved figures

[Compare both historical profiles side by side](legacy-continual-profile-report.md)


## P9.5b20 — original continual-strength text and saved presentation (2026-10-06)

Only this saved text validation/presentation scope is complete after its gates.
The exact original UTF-8 CRLF text is 735 bytes, SHA-256
`d2411f42266801d22f87ef4442b064c4f0f814460bd98c28091640acd886cdd4`.
Five complete metadata bodies and the original text were bound before parsing.
Nine nonempty lines, seven declared seed IDs, four setup literals, 15 original
center/+/- pairs and four Circadian sleep literals are preserved (45 numeric
literals total). The complete source body and publication record remain in the
view; 27 table rows include all values and explicitly unrecorded BP/PC sleep fields.
One PNG/SVG pair presents six panels; every label, bar, whisker coordinate and
PNG decode/pixel check passed, with the full PNG visually inspected.

The source declares seeds [3,7,11,19,23,31,37], rotation 40.0 degrees,
translation (0.90,-0.70), and Phase B train fraction 0.14. Translation units are
unrecorded. Seed IDs do not prove seven actual independent executions. Original
`+/-` is not defined as SD, SEM, CI or another statistic; figures reproduce the
notation without statistical reinterpretation. Retention and balanced formulas,
aggregation, full tuned configuration/baseline capacities, dataset/build/code/
dependencies/weights, per-seed results, execution environment, timing/memory/work
and attempt/failure history are unknown. No means, spreads, seeds or metrics were
recomputed, selected or substituted. BP/PC sleep fields remain unrecorded;
Circadian preserves sleep_events=5.00, splits=5.00, prunes=0.00, hidden_end=17.00.
The exact zero prune field has no drawn PNG bar; translation sign is retained.
Retention +/- may extend above 1; original center+/- values are retained on a
0–1.05 display range rather than clipped. Statistical meaning remains unknown.

Mixed outcomes are preserved: recorded B_post BP0.933/CPC0.930/PC0.927;
retention PC0.997/CPC0.993/BP0.985; balanced CPC0.949/PC0.947/BP0.946.
These rounded differences support no significance or fair performance ranking.
Registry kind is `historical_tuned`; corrected profile repeats are distinct.
This text does not independently establish exact stopping/test-label use.
Historical protocol limitations remain; no corrected evaluation isolation,
matched capacity, complete provenance, replication or scientific admission claim.
Original registry missing-path lists are empty, not evidence of complete execution
provenance. Only this family is covered; parent P9.5/P9.5b remain unchecked.

Evidence: [saved presentation guide](docs/legacy-continual-strength-figures.md),
`artifacts/runs/p95-continual-strength-20261006/` complete source/metadata copies,
view, all-values table, saved-summary PNG/SVG, visual-review, readback/readback-v2,
static-validation, acceptance, coverage-delta, terminal and final-accounting.
Seven malformed-text refusal controls and a signed-translation positive control
passed. No existing scientific result or publication was rewritten.

Budget: prospectively 600 aggregate engineering seconds, hard 60 seconds per
child, 64 MiB owned artifacts; fixed 160 seconds for manual/discovery/visual/
closing work plus every captured attempt. Final accounting reserves its entire
60-second command cap; this is not whole-session elapsed time or process RSS.
Science350.7925872/360 and runtime168.7993043/180 remain spent without reset.
Full pytest/native/Torch/CI/mypy/clean-clone and original scientific readers were
skipped in this ignored-helper/additive-document scope; their gates remain open.
Existing Pillow used, no new dependency/download/model/dataset/device/sweep.
Whole checkout, HEAD and installed packages preserved except the new guide and
seven reversible additive documentation edits. Owning-with repair j6c remains
human-deferred; G0/R0.3/fullR3.1 and all other unfinished tasks remain open.

Plan rationale: original text has undefined spread notation and incomplete
execution evidence. Present its exact values and unknowns without inventing
uncertainty semantics, favorable winners or corrected-profile equivalence.
This is a separate saved-presentation increment; no scientific acceptance
criterion is weakened. Remaining missing original sources/work is preserved.

Exact next P9.5b21: freeze complete legacy-continual-hardest publication/coverage metadata and whole docs/benchmarks/benchmark_continual_shift_hardest_case_2026-02-28.txt before parsing in a fresh small engineering scope. Inspect complete original text/config/results/protocol/seed/resource/failure/environment/unknowns and registered figures; independently validate saved values and present uncovered views. Preserve historical tuned versus corrected-profile-repeat distinctions; no default backfill, seed selection, source borrowing, inferred independence/admission or original semantic-reader/model/dataset/CI dispatch.

## Complete original text

```text
Continual Shift Benchmark
-------------------------
Phase A trains on base distribution; phase B trains on shifted/rotated distribution.
Seeds: [3, 7, 11, 19, 23, 31, 37]
Phase B transform: rotation=40.0 deg, translation=(0.90, -0.70)
Phase B train fraction: 0.14

Backprop: A_pre=0.975+/-0.012, A_post=0.960+/-0.022, B_post=0.933+/-0.026, retention=0.985+/-0.026, balanced=0.946+/-0.016
Predictive coding: A_pre=0.970+/-0.016, A_post=0.967+/-0.016, B_post=0.927+/-0.024, retention=0.997+/-0.020, balanced=0.947+/-0.008
Circadian predictive coding: A_pre=0.975+/-0.015, A_post=0.968+/-0.009, B_post=0.930+/-0.023, retention=0.993+/-0.008, balanced=0.949+/-0.010, sleep_events=5.00, splits=5.00, prunes=0.00, hidden_end=17.00
```

## Every recorded value

| Original model | Field | Exact recorded notation |
|---|---|---|
| Backprop | A_pre | 0.975 +/- 0.012 |
| Backprop | A_post | 0.960 +/- 0.022 |
| Backprop | B_post | 0.933 +/- 0.026 |
| Backprop | retention | 0.985 +/- 0.026 |
| Backprop | balanced | 0.946 +/- 0.016 |
| Backprop | sleep_events | Unrecorded |
| Backprop | splits | Unrecorded |
| Backprop | prunes | Unrecorded |
| Backprop | hidden_end | Unrecorded |
| Predictive coding | A_pre | 0.970 +/- 0.016 |
| Predictive coding | A_post | 0.967 +/- 0.016 |
| Predictive coding | B_post | 0.927 +/- 0.024 |
| Predictive coding | retention | 0.997 +/- 0.020 |
| Predictive coding | balanced | 0.947 +/- 0.008 |
| Predictive coding | sleep_events | Unrecorded |
| Predictive coding | splits | Unrecorded |
| Predictive coding | prunes | Unrecorded |
| Predictive coding | hidden_end | Unrecorded |
| Circadian predictive coding | A_pre | 0.975 +/- 0.015 |
| Circadian predictive coding | A_post | 0.968 +/- 0.009 |
| Circadian predictive coding | B_post | 0.930 +/- 0.023 |
| Circadian predictive coding | retention | 0.993 +/- 0.008 |
| Circadian predictive coding | balanced | 0.949 +/- 0.010 |
| Circadian predictive coding | sleep_events | 5.00 |
| Circadian predictive coding | splits | 5.00 |
| Circadian predictive coding | prunes | 0.00 |
| Circadian predictive coding | hidden_end | 17.00 |

## Saved display

![Six original-summary panels](../artifacts/runs/p95-continual-strength-20261006/saved-summary.png)

[SVG](../artifacts/runs/p95-continual-strength-20261006/saved-summary.svg)

## Owned structure and rerun boundary

```text
artifacts/runs/p95-continual-strength-20261006/
  run.py, prepare.py, render.py, audit.py, validate_static.py, finish.py
  metadata/       five complete bound metadata bodies
  next-inputs/    exact whole original text
  static-before/  complete six helpers before formatting
  command-*/      exact captured argv/outcomes (command-NNN.* files)
  view.json, all-values.md, saved-summary.{png,svg}
  scope/inputs/readback-v2/visual-review/static-validation/acceptance/terminal/final-accounting.json
```

Write-once receipts deliberately prevent rerunning into this closed namespace.
The next family requires a fresh source binding and engineering scope; extend via
a separate ignored helper module, keeping repository algorithm interfaces stable.


Completed task ID: P9.5b20 only after sequential acceptance/preservation close.
Commands: `.venv/Scripts/python.exe -X utf8 artifacts/runs/p95-continual-strength-20261006/run.py ...` captures exact argv/cwd/status/seconds/stdout/stderr:
001 prepare exit0: full AGENTS/plan/log and checkout reconciliation against b19;
1022 prior nonignored files, HEAD182077,25 packages; complete metadata/source bind.
002 render exit0: original text/view/27-row table/six-panel PNG/SVG.
003 audit exit0: independent original values/geometry/pixels/seven refusals.
004 audit exit0: added full header/setup-line equality before formatter snapshot;
prior accepted receipt retained as readback.json; authoritative readback-v2.json.
No source/view/figure changed. Both audits charged, no failed commands so far.
005 Ruff format exit0: three reformatted, three unchanged.
006 static exit0: six helpers Ruff check, format check, py_compile and full
pre/postformatter AST equality after the header assertion addition.
007 finish prepare,008 finish close,009 scoped git diff --check,010 final
whole-checkout/source/metadata/output/AST/task/budget validation are required
sequentially; their actual retained receipts govern final acceptance.
Close verifies 1022 original files plus one new guide,429 old task rows preserved
except b20 checkbox plus one unchecked b21 row; all unrelated bytes unchanged.
Skips, budget and blockers above apply. Broad development objective incomplete.
