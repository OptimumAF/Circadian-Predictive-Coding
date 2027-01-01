# Exceptions in the derived report register

Use the paths below as lookup keys in the [derived report inventory](derived-reports.md).
Each starts under `artifacts/runs/`. Keep any second occurrence of that prefix
inside a snapshot path. The [frozen register](../constraints/published-run-environments-2026-10-06.publications.json)
lists individual files. A byte match establishes identity only. A copied
record, a repeat and a failed publication each retain their own path and
status. None adds a new seed. Missing terminal counts remain unknown.

## P6.10 outcome costs — exclude the first publication

The [first publication](p610-outcome-cost-presentation.md#repaired-revision-same-gates-and-budgets-preserved-timeout)
wrote an audit at 232.5041207000031 seconds. The supervisor killed and reaped
the child at 240.0129469000094 seconds against the 240-second cap. The claim
remained. Final binding checks did not finish, and neither a repeat nor an
independent readback ran for that revision.

| Registered path | Interpretation |
| --- | --- |
| `p610-outcome-costs/outcome-costs.request.json` | Partial attempt |
| `p610-outcome-costs/outcome-costs.result.json` | Exclude even when its digest matches an accepted result |
| `p610-outcome-costs/outcome-costs.audit.json` | The recorded completed status preceded the timeout |
| `p610-outcome-costs-validation-timeout.json` | Supervisor timeout |
| `p610-outcome-costs-timeout-preservation.json` | Binds the five partial parts and eleven snapshots |

Only three of the five partial parts have individual inventory rows. The
Markdown and outstanding claim remain part of the preservation history.
The [acceptance audit](p610-original-acceptance-audit.md#preserved-limits-failures-and-historical-flags)
distinguishes the two later publications and two independent readbacks
under the same cap. Use `p610-outcome-costs-v2/outcome-costs.result.json`
and `p610-outcome-costs-v2-repeat/outcome-costs.result.json` for that pair.
The pure presentation pair has a different validation scope. The initial
presentation fixture failure and type error are also recorded in the
[presentation guide](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/67859fc67160d29f51ba839ca7387ff97592ae69/docs/p610-outcome-cost-presentation.md#L117-L119).

## P6.7 pilot and precision gates

The [pilot failures](p67-pilot-variability.md#preserved-failures) occurred
before the relevant derivation. The [closing log](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/67859fc67160d29f51ba839ca7387ff97592ae69/docs/development-log.md#L56615-L56722)
separates them from later document checks.

| Registered paths | Outcome |
| --- | --- |
| `p67-pilot-tests-operation.json`, `p67-pilot-static-checks.json`, `p67-pilot-first-attempt-preservation.json` | A nonexistent sentinel broke one test and a duplicate fixture import broke mypy. The v2 fixture corrected both. |
| `p67-pilot-audit-operation-v2.json`, `p67-pilot-audit-first-attempt-preservation.json` | The producer check retained a v1 path and failed before dispatch. The v2 and v3 audit attempts together used 70.0921196 of 180 seconds. |
| `p67-pilot-closing-preflight-failure.json` | The old fixture receipt pointed at a since-corrected test. The preflight stopped before the worker. |
| `p67-pilot-handoff-operation.json`, `p67-pilot-closing-failed-attempt/p67-pilot-handoff-operation.json` | The old proof required the pre-edit architecture document. The subsequent check bound historical and current documents separately. |
| `p67-pilot-handoff-operation-v3.json`, `p67-pilot-closing-table-attempt/p67-pilot-handoff-operation-v3.json` | The observer counted 244 raw table lines against 240 nonseparator lines. All four extra lines were separators. |
| `p67-pilot-handoff-validation-v4.json` | The corrected closing check covered both counts. All closing attempts used 161.9133563 of 180 seconds in total. |
| `p67-precision-static-operation.json`, `p67-precision-static-validation.json`, `p67-precision-first-attempt-preservation.json` | All 155 tests passed before an unused import failed Ruff. The two static attempts used 3.3953418 of 180 seconds. |

For example, `p67-precision-first-attempt/artifacts/runs/p67-precision-static-validation.json`
preserves the first static check. The [precision guide](p67-precision-feasibility.md)
records the v2 checks and retains the prospective limit on what the calculation
can authorize. No additional final evaluation follows from a passed gate.

## P6.12 source and fixture failures

- [Development findings](p612-development-findings.md) retain
  `p612-development-findings-new-checks.json` (one mistaken source-pin expectation)
  and `p612-development-findings-static-checks.json` (seven fixture type errors).
  The [first snapshot](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/67859fc67160d29f51ba839ca7387ff97592ae69/docs/development-log.md#L55243-L55258) includes
  `p612-development-findings-attempt-v1-source/src/config/p612_development_inputs.json`.
  The corrected v2 checks used the captured snapshot for drift detection.
- [Confirmation activity](p612-confirmation-activity.md#acceptance-evidence) retains
  `p612-confirmation-activity-source-preflight-failure.json` (nonexistent test path)
  and `p612-confirmation-activity-source-dependency-failure.json` (missing matrix
  imports in the source map). Neither reached fixtures or derivation. The
  [corrected freeze](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/67859fc67160d29f51ba839ca7387ff97592ae69/docs/development-log.md#L55421-L55429) included the whole original
  matrix map. The two later derivations had separate 180-second limits.

## Corrections that did not repeat an experiment

The [matrix](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/67859fc67160d29f51ba839ca7387ff97592ae69/docs/development-log.md#L53512-L53519) and
[retention](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/67859fc67160d29f51ba839ca7387ff97592ae69/docs/development-log.md#L54202-L54210) correctness receipts changed
recorded command quoting and argument order, respectively. Keep the original
and v2 metadata. The [resource checkout reconciliation](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/67859fc67160d29f51ba839ca7387ff97592ae69/docs/development-log.md#L53970-L54024)
checked unchanged source identities after the checkout advanced.
Rejected replay work still counts toward the
[resource ledger](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/67859fc67160d29f51ba839ca7387ff97592ae69/docs/p610-resource-inventory.md#L60-L64), including 46 rejected
executions among 15,210 optimizer calls. An algorithm rejecting an update
does not imply that its reporting process failed.

## Publication lookup

Match the full path in `paths.csv` to read its `publication` label. The 22
failed paths and five timeout paths include preservation records and copies.
Count each path once, even when another row has the same digest. Keep the
source snapshots and the passing precision tests separate from the failed
checks they accompanied.

| Registered path | Publication |
| --- | --- |
| `artifacts/runs/p610-outcome-costs-timeout-preservation.json` | timeout |
| `artifacts/runs/p610-outcome-costs-validation-timeout.json` | timeout |
| `artifacts/runs/p610-outcome-costs/outcome-costs.audit.json` | timeout |
| `artifacts/runs/p610-outcome-costs/outcome-costs.request.json` | timeout |
| `artifacts/runs/p610-outcome-costs/outcome-costs.result.json` | timeout |
| `artifacts/runs/p612-confirmation-activity-source-dependency-failure.json` | failed |
| `artifacts/runs/p612-confirmation-activity-source-preflight-failure.json` | failed |
| `artifacts/runs/p612-development-findings-new-checks.json` | failed |
| `artifacts/runs/p612-development-findings-static-checks.json` | failed |
| `artifacts/runs/p67-pilot-audit-first-attempt-preservation.json` | failed |
| `artifacts/runs/p67-pilot-audit-first-attempt/p67-pilot-audit-operation-v2.json` | failed |
| `artifacts/runs/p67-pilot-audit-operation-v2.json` | failed |
| `artifacts/runs/p67-pilot-closing-failed-attempt/p67-pilot-handoff-operation.json` | failed |
| `artifacts/runs/p67-pilot-closing-preflight-failure.json` | failed |
| `artifacts/runs/p67-pilot-closing-table-attempt/p67-pilot-handoff-operation-v3.json` | failed |
| `artifacts/runs/p67-pilot-first-attempt-preservation.json` | failed |
| `artifacts/runs/p67-pilot-first-attempt/artifacts/runs/p67-pilot-static-checks.json` | failed |
| `artifacts/runs/p67-pilot-first-attempt/artifacts/runs/p67-pilot-tests-operation.json` | failed |
| `artifacts/runs/p67-pilot-handoff-operation-v3.json` | failed |
| `artifacts/runs/p67-pilot-handoff-operation.json` | failed |
| `artifacts/runs/p67-pilot-static-checks.json` | failed |
| `artifacts/runs/p67-pilot-tests-operation.json` | failed |
| `artifacts/runs/p67-precision-first-attempt-preservation.json` | failed |
| `artifacts/runs/p67-precision-first-attempt/artifacts/runs/p67-precision-static-operation.json` | failed |
| `artifacts/runs/p67-precision-first-attempt/artifacts/runs/p67-precision-static-validation.json` | failed |
| `artifacts/runs/p67-precision-static-operation.json` | failed |
| `artifacts/runs/p67-precision-static-validation.json` | failed |
