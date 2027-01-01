"""Map the admitted derived-report register to publication roles without opening saved bodies."""

from collections import defaultdict
import re
from typing import Any

Plan = dict[str, tuple[int, str, str, str]]
_ROOT = "artifacts/runs/"
_OBSERVATION = "saved_result_or_observation"
_JOURNAL = "saved_journal_assertions"
_AUDIT = "saved_audit_with_possible_upstream_assertions"
_REQUEST = "saved_request_declaration"

# Pin names, order and roles independently of the supplied stream plan. These
# are the eleven Partial original_paths groups at 67859fc6, in records order.
# A nested artifacts/runs/ is a literal snapshot component, never a new root.
_OUTCOME_COSTS = "derived-outcome-costs"
_RESOURCES = "derived-resources"
_RETENTION_COSTS = "derived-retention-costs"
_COST_JOIN = "derived-cost-join"
_CONFIRMATION_REPORT = "derived-confirmation-report"
_CONFIRMATION_ACTIVITY = "derived-confirmation-activity"
_CONFIRMATION_FINDINGS = "derived-confirmation-findings"
_DEVELOPMENT_FINDINGS = "derived-development-findings"
_PILOT_VARIABILITY = "derived-pilot-variability"
_PRECISION_FEASIBILITY = "derived-precision-feasibility"
_MATRIX = "derived-matrix"
_MEMBERS = {
    _ROOT + "p610-outcome-cost-input-inspection.json": (_OUTCOME_COSTS, _OBSERVATION),
    _ROOT + "p610-outcome-cost-presentation-correctness-validation.json": (
        _OUTCOME_COSTS,
        _OBSERVATION,
    ),
    _ROOT + "p610-outcome-cost-presentation-handoff-validation.json": (
        _OUTCOME_COSTS,
        _OBSERVATION,
    ),
    _ROOT + "p610-outcome-cost-presentation-source.json": (_OUTCOME_COSTS, _OBSERVATION),
    _ROOT + "p610-outcome-cost-presentation-validation.json": (_OUTCOME_COSTS, _OBSERVATION),
    _ROOT + "p610-outcome-cost-pure-repeat/outcome-costs.result.json": (
        _OUTCOME_COSTS,
        _OBSERVATION,
    ),
    _ROOT + "p610-outcome-cost-pure/outcome-costs.result.json": (_OUTCOME_COSTS, _OBSERVATION),
    _ROOT + "p610-outcome-costs-correctness-validation.json": (_OUTCOME_COSTS, _OBSERVATION),
    _ROOT + "p610-outcome-costs-source.json": (_OUTCOME_COSTS, _OBSERVATION),
    _ROOT + "p610-outcome-costs-timeout-preservation.json": (_OUTCOME_COSTS, _OBSERVATION),
    _ROOT + "p610-outcome-costs-v2-correctness-validation.json": (_OUTCOME_COSTS, _OBSERVATION),
    _ROOT + "p610-outcome-costs-v2-handoff-validation.json": (_OUTCOME_COSTS, _OBSERVATION),
    _ROOT + "p610-outcome-costs-v2-repeat/independent-readback.trace.jsonl": (
        _OUTCOME_COSTS,
        _JOURNAL,
    ),
    _ROOT + "p610-outcome-costs-v2-repeat/outcome-costs.audit.json": (_OUTCOME_COSTS, _AUDIT),
    _ROOT + "p610-outcome-costs-v2-repeat/outcome-costs.request.json": (_OUTCOME_COSTS, _REQUEST),
    _ROOT + "p610-outcome-costs-v2-repeat/outcome-costs.result.json": (
        _OUTCOME_COSTS,
        _OBSERVATION,
    ),
    _ROOT + "p610-outcome-costs-v2-repeat/publication.trace.jsonl": (_OUTCOME_COSTS, _JOURNAL),
    _ROOT + "p610-outcome-costs-v2-source.json": (_OUTCOME_COSTS, _OBSERVATION),
    _ROOT + "p610-outcome-costs-v2-validation.json": (_OUTCOME_COSTS, _OBSERVATION),
    _ROOT + "p610-outcome-costs-v2/independent-readback.trace.jsonl": (_OUTCOME_COSTS, _JOURNAL),
    _ROOT + "p610-outcome-costs-v2/outcome-costs.audit.json": (_OUTCOME_COSTS, _AUDIT),
    _ROOT + "p610-outcome-costs-v2/outcome-costs.request.json": (_OUTCOME_COSTS, _REQUEST),
    _ROOT + "p610-outcome-costs-v2/outcome-costs.result.json": (_OUTCOME_COSTS, _OBSERVATION),
    _ROOT + "p610-outcome-costs-v2/publication.trace.jsonl": (_OUTCOME_COSTS, _JOURNAL),
    _ROOT + "p610-outcome-costs-validation-timeout.json": (_OUTCOME_COSTS, _OBSERVATION),
    _ROOT + "p610-outcome-costs/outcome-costs.audit.json": (_OUTCOME_COSTS, _AUDIT),
    _ROOT + "p610-outcome-costs/outcome-costs.request.json": (_OUTCOME_COSTS, _REQUEST),
    _ROOT + "p610-outcome-costs/outcome-costs.result.json": (_OUTCOME_COSTS, _OBSERVATION),
    _ROOT + "p610-resource-inventory-checkout-reconciliation.json": (_RESOURCES, _OBSERVATION),
    _ROOT + "p610-resource-inventory-correctness-validation.json": (_RESOURCES, _OBSERVATION),
    _ROOT + "p610-resource-inventory-handoff-validation.json": (_RESOURCES, _OBSERVATION),
    _ROOT + "p610-resource-inventory-repeat/resource-inventory.audit.json": (_RESOURCES, _AUDIT),
    _ROOT + "p610-resource-inventory-repeat/resource-inventory.request.json": (
        _RESOURCES,
        _REQUEST,
    ),
    _ROOT + "p610-resource-inventory-repeat/resource-inventory.result.json": (
        _RESOURCES,
        _OBSERVATION,
    ),
    _ROOT + "p610-resource-inventory-source.json": (_RESOURCES, _OBSERVATION),
    _ROOT + "p610-resource-inventory-validation.json": (_RESOURCES, _OBSERVATION),
    _ROOT + "p610-resource-inventory/resource-inventory.audit.json": (_RESOURCES, _AUDIT),
    _ROOT + "p610-resource-inventory/resource-inventory.request.json": (_RESOURCES, _REQUEST),
    _ROOT + "p610-resource-inventory/resource-inventory.result.json": (_RESOURCES, _OBSERVATION),
    _ROOT + "p610-retention-costs-correctness-validation-v2.json": (_RETENTION_COSTS, _OBSERVATION),
    _ROOT + "p610-retention-costs-correctness-validation.json": (_RETENTION_COSTS, _OBSERVATION),
    _ROOT + "p610-retention-costs-handoff-validation.json": (_RETENTION_COSTS, _OBSERVATION),
    _ROOT + "p610-retention-costs-repeat/retention-costs.audit.json": (_RETENTION_COSTS, _AUDIT),
    _ROOT + "p610-retention-costs-repeat/retention-costs.request.json": (
        _RETENTION_COSTS,
        _REQUEST,
    ),
    _ROOT + "p610-retention-costs-repeat/retention-costs.result.json": (
        _RETENTION_COSTS,
        _OBSERVATION,
    ),
    _ROOT + "p610-retention-costs-source.json": (_RETENTION_COSTS, _OBSERVATION),
    _ROOT + "p610-retention-costs-validation.json": (_RETENTION_COSTS, _OBSERVATION),
    _ROOT + "p610-retention-costs/retention-costs.audit.json": (_RETENTION_COSTS, _AUDIT),
    _ROOT + "p610-retention-costs/retention-costs.request.json": (_RETENTION_COSTS, _REQUEST),
    _ROOT + "p610-retention-costs/retention-costs.result.json": (_RETENTION_COSTS, _OBSERVATION),
    _ROOT + "p611-confirmation-cost-handoff-validation.json": (_COST_JOIN, _OBSERVATION),
    _ROOT + "p611-confirmation-cost-source.json": (_COST_JOIN, _OBSERVATION),
    _ROOT + "p611-confirmation-cost-validation.json": (_COST_JOIN, _OBSERVATION),
    _ROOT + "p611-confirmation-costs-repeat.json": (_COST_JOIN, _OBSERVATION),
    _ROOT + "p611-confirmation-costs.json": (_COST_JOIN, _OBSERVATION),
    _ROOT + "p611-confirmation-report-cost-input.json": (_CONFIRMATION_REPORT, _OBSERVATION),
    _ROOT + "p611-confirmation-report-handoff-validation.json": (
        _CONFIRMATION_REPORT,
        _OBSERVATION,
    ),
    _ROOT + "p611-confirmation-report-repeat/confirmation-report.audit.json": (
        _CONFIRMATION_REPORT,
        _AUDIT,
    ),
    _ROOT + "p611-confirmation-report-repeat/confirmation-report.request.json": (
        _CONFIRMATION_REPORT,
        _REQUEST,
    ),
    _ROOT + "p611-confirmation-report-repeat/confirmation-report.result.json": (
        _CONFIRMATION_REPORT,
        _OBSERVATION,
    ),
    _ROOT + "p611-confirmation-report-source.json": (_CONFIRMATION_REPORT, _OBSERVATION),
    _ROOT + "p611-confirmation-report-validation.json": (_CONFIRMATION_REPORT, _OBSERVATION),
    _ROOT + "p611-confirmation-report/confirmation-report.audit.json": (
        _CONFIRMATION_REPORT,
        _AUDIT,
    ),
    _ROOT + "p611-confirmation-report/confirmation-report.request.json": (
        _CONFIRMATION_REPORT,
        _REQUEST,
    ),
    _ROOT + "p611-confirmation-report/confirmation-report.result.json": (
        _CONFIRMATION_REPORT,
        _OBSERVATION,
    ),
    _ROOT + "p612-confirmation-activity-actual-validation.json": (
        _CONFIRMATION_ACTIVITY,
        _OBSERVATION,
    ),
    _ROOT + "p612-confirmation-activity-handoff-validation.json": (
        _CONFIRMATION_ACTIVITY,
        _OBSERVATION,
    ),
    _ROOT + "p612-confirmation-activity-new-checks.json": (_CONFIRMATION_ACTIVITY, _OBSERVATION),
    _ROOT + "p612-confirmation-activity-original-b2a-acceptance-audit.json": (
        _CONFIRMATION_ACTIVITY,
        _AUDIT,
    ),
    _ROOT + "p612-confirmation-activity-related-checks.json": (
        _CONFIRMATION_ACTIVITY,
        _OBSERVATION,
    ),
    _ROOT + "p612-confirmation-activity-repeat.operation.json": (
        _CONFIRMATION_ACTIVITY,
        _OBSERVATION,
    ),
    _ROOT + "p612-confirmation-activity-repeat.result.json": (_CONFIRMATION_ACTIVITY, _OBSERVATION),
    _ROOT + "p612-confirmation-activity-source-dependency-failure.json": (
        _CONFIRMATION_ACTIVITY,
        _OBSERVATION,
    ),
    _ROOT + "p612-confirmation-activity-source-preflight-failure.json": (
        _CONFIRMATION_ACTIVITY,
        _OBSERVATION,
    ),
    _ROOT + "p612-confirmation-activity-source.json": (_CONFIRMATION_ACTIVITY, _OBSERVATION),
    _ROOT + "p612-confirmation-activity-static-checks.json": (_CONFIRMATION_ACTIVITY, _OBSERVATION),
    _ROOT + "p612-confirmation-activity.operation.json": (_CONFIRMATION_ACTIVITY, _OBSERVATION),
    _ROOT + "p612-confirmation-activity.result.json": (_CONFIRMATION_ACTIVITY, _OBSERVATION),
    _ROOT + "p612-confirmation-findings-acceptance-audit.json": (_CONFIRMATION_FINDINGS, _AUDIT),
    _ROOT + "p612-confirmation-findings-handoff-validation.json": (
        _CONFIRMATION_FINDINGS,
        _OBSERVATION,
    ),
    _ROOT + "p612-confirmation-findings-new-checks.json": (_CONFIRMATION_FINDINGS, _OBSERVATION),
    _ROOT + "p612-confirmation-findings-pure/findings.result.json": (
        _CONFIRMATION_FINDINGS,
        _OBSERVATION,
    ),
    _ROOT + "p612-confirmation-findings-pure/operation.json": (
        _CONFIRMATION_FINDINGS,
        _OBSERVATION,
    ),
    _ROOT + "p612-confirmation-findings-related-checks.json": (
        _CONFIRMATION_FINDINGS,
        _OBSERVATION,
    ),
    _ROOT + "p612-confirmation-findings-repeat-pure/findings.result.json": (
        _CONFIRMATION_FINDINGS,
        _OBSERVATION,
    ),
    _ROOT + "p612-confirmation-findings-repeat-pure/operation.json": (
        _CONFIRMATION_FINDINGS,
        _OBSERVATION,
    ),
    _ROOT + "p612-confirmation-findings-source.json": (_CONFIRMATION_FINDINGS, _OBSERVATION),
    _ROOT + "p612-confirmation-findings-static-checks.json": (_CONFIRMATION_FINDINGS, _OBSERVATION),
    _ROOT + "p612-confirmation-findings-validation.json": (_CONFIRMATION_FINDINGS, _OBSERVATION),
    _ROOT + "p612-development-findings-actual-validation.json": (
        _DEVELOPMENT_FINDINGS,
        _OBSERVATION,
    ),
    _ROOT + "p612-development-findings-attempt-v1-source/src/config/p612_development_inputs.json": (
        _DEVELOPMENT_FINDINGS,
        _OBSERVATION,
    ),
    _ROOT + "p612-development-findings-handoff-validation.json": (
        _DEVELOPMENT_FINDINGS,
        _OBSERVATION,
    ),
    _ROOT + "p612-development-findings-new-checks-v2.json": (_DEVELOPMENT_FINDINGS, _OBSERVATION),
    _ROOT + "p612-development-findings-new-checks.json": (_DEVELOPMENT_FINDINGS, _OBSERVATION),
    _ROOT + "p612-development-findings-original-b1-acceptance-audit.json": (
        _DEVELOPMENT_FINDINGS,
        _AUDIT,
    ),
    _ROOT + "p612-development-findings-related-checks-v2.json": (
        _DEVELOPMENT_FINDINGS,
        _OBSERVATION,
    ),
    _ROOT + "p612-development-findings-repeat.operation.json": (
        _DEVELOPMENT_FINDINGS,
        _OBSERVATION,
    ),
    _ROOT + "p612-development-findings-repeat.result.json": (_DEVELOPMENT_FINDINGS, _OBSERVATION),
    _ROOT + "p612-development-findings-source-v2.json": (_DEVELOPMENT_FINDINGS, _OBSERVATION),
    _ROOT + "p612-development-findings-source.json": (_DEVELOPMENT_FINDINGS, _OBSERVATION),
    _ROOT + "p612-development-findings-static-checks-v2.json": (
        _DEVELOPMENT_FINDINGS,
        _OBSERVATION,
    ),
    _ROOT + "p612-development-findings-static-checks.json": (_DEVELOPMENT_FINDINGS, _OBSERVATION),
    _ROOT + "p612-development-findings.operation.json": (_DEVELOPMENT_FINDINGS, _OBSERVATION),
    _ROOT + "p612-development-findings.result.json": (_DEVELOPMENT_FINDINGS, _OBSERVATION),
    _ROOT + "p67-pilot-actual-validation.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-audit-first-attempt-preservation.json": (_PILOT_VARIABILITY, _AUDIT),
    _ROOT + "p67-pilot-audit-first-attempt/p67-pilot-audit-operation-v2.json": (
        _PILOT_VARIABILITY,
        _AUDIT,
    ),
    _ROOT + "p67-pilot-audit-first-attempt/p67-pilot-source-v2.json": (
        _PILOT_VARIABILITY,
        _OBSERVATION,
    ),
    _ROOT + "p67-pilot-audit-operation-v2.json": (_PILOT_VARIABILITY, _AUDIT),
    _ROOT + "p67-pilot-audit-operation-v3.json": (_PILOT_VARIABILITY, _AUDIT),
    _ROOT + "p67-pilot-closing-failed-attempt/p67-pilot-handoff-operation.json": (
        _PILOT_VARIABILITY,
        _OBSERVATION,
    ),
    _ROOT + "p67-pilot-closing-failed-attempt/p67-pilot-handoff-source.json": (
        _PILOT_VARIABILITY,
        _OBSERVATION,
    ),
    _ROOT + "p67-pilot-closing-preflight-failure.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-closing-table-attempt/p67-pilot-handoff-operation-v3.json": (
        _PILOT_VARIABILITY,
        _OBSERVATION,
    ),
    _ROOT + "p67-pilot-closing-table-attempt/p67-pilot-handoff-source-v3.json": (
        _PILOT_VARIABILITY,
        _OBSERVATION,
    ),
    _ROOT + "p67-pilot-closing-table-repair.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-document-binding-repair.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-document-change.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-entry-operation.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-entry.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-first-attempt-preservation.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-first-attempt/artifacts/runs/p67-pilot-source.json": (
        _PILOT_VARIABILITY,
        _OBSERVATION,
    ),
    _ROOT + "p67-pilot-first-attempt/artifacts/runs/p67-pilot-static-checks.json": (
        _PILOT_VARIABILITY,
        _OBSERVATION,
    ),
    _ROOT + "p67-pilot-first-attempt/artifacts/runs/p67-pilot-tests-operation.json": (
        _PILOT_VARIABILITY,
        _OBSERVATION,
    ),
    _ROOT + "p67-pilot-freeze-operation-v2.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-freeze-operation-v3.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-freeze-operation.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-handoff-final-log-append.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-handoff-operation-v3.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-handoff-operation-v4.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-handoff-operation.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-handoff-source-v3.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-handoff-source-v4.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-handoff-source.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-handoff-validation-v4.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-report-readback.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-source-v2.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-source-v3.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-source.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-static-checks-v2.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-static-checks.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-tests-operation-v2.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-tests-operation.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-variability-repeat.result.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-pilot-variability.result.json": (_PILOT_VARIABILITY, _OBSERVATION),
    _ROOT + "p67-precision-audit-operation-v2.json": (_PRECISION_FEASIBILITY, _AUDIT),
    _ROOT + "p67-precision-audit-validation-v2.json": (_PRECISION_FEASIBILITY, _AUDIT),
    _ROOT + "p67-precision-document-change.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-document-operation.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-feasibility-repeat.result.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-feasibility.result.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-final-append-operation.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-first-attempt-preservation.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-first-attempt/artifacts/runs/p67-precision-freeze-operation.json": (
        _PRECISION_FEASIBILITY,
        _OBSERVATION,
    ),
    _ROOT + "p67-precision-first-attempt/artifacts/runs/p67-precision-prospective-contract.json": (
        _PRECISION_FEASIBILITY,
        _OBSERVATION,
    ),
    _ROOT + "p67-precision-first-attempt/artifacts/runs/p67-precision-source.json": (
        _PRECISION_FEASIBILITY,
        _OBSERVATION,
    ),
    _ROOT + "p67-precision-first-attempt/artifacts/runs/p67-precision-static-operation.json": (
        _PRECISION_FEASIBILITY,
        _OBSERVATION,
    ),
    _ROOT + "p67-precision-first-attempt/artifacts/runs/p67-precision-static-validation.json": (
        _PRECISION_FEASIBILITY,
        _OBSERVATION,
    ),
    _ROOT + "p67-precision-first-attempt/artifacts/runs/p67-precision-tests-operation.json": (
        _PRECISION_FEASIBILITY,
        _OBSERVATION,
    ),
    _ROOT + "p67-precision-first-attempt/artifacts/runs/p67-precision-tests-validation.json": (
        _PRECISION_FEASIBILITY,
        _OBSERVATION,
    ),
    _ROOT + "p67-precision-freeze-operation-v2.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-freeze-operation.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-handoff-final-log-append.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-handoff-operation.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-handoff-source.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-handoff-validation.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-prospective-contract.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-readback-operation-v2.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-readback-validation-v2.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-source-v2.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-source.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-static-operation-v2.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-static-operation.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-static-validation-v2.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-static-validation.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-tests-operation-v2.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-tests-operation.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-tests-validation-v2.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p67-precision-tests-validation.json": (_PRECISION_FEASIBILITY, _OBSERVATION),
    _ROOT + "p69-confirmation-matrix-correctness-validation-v2.json": (_MATRIX, _OBSERVATION),
    _ROOT + "p69-confirmation-matrix-correctness-validation.json": (_MATRIX, _OBSERVATION),
    _ROOT + "p69-confirmation-matrix-handoff-validation.json": (_MATRIX, _OBSERVATION),
    _ROOT + "p69-confirmation-matrix-repeat/confirmation-matrix.audit.json": (_MATRIX, _AUDIT),
    _ROOT + "p69-confirmation-matrix-repeat/confirmation-matrix.request.json": (_MATRIX, _REQUEST),
    _ROOT + "p69-confirmation-matrix-repeat/confirmation-matrix.result.json": (
        _MATRIX,
        _OBSERVATION,
    ),
    _ROOT + "p69-confirmation-matrix-source.json": (_MATRIX, _OBSERVATION),
    _ROOT + "p69-confirmation-matrix-validation.json": (_MATRIX, _OBSERVATION),
    _ROOT + "p69-confirmation-matrix/confirmation-matrix.audit.json": (_MATRIX, _AUDIT),
    _ROOT + "p69-confirmation-matrix/confirmation-matrix.request.json": (_MATRIX, _REQUEST),
    _ROOT + "p69-confirmation-matrix/confirmation-matrix.result.json": (_MATRIX, _OBSERVATION),
}

# The guides name these pairs explicitly. A timeout result or pure
# reconstruction may have the same bytes but cannot stand in for either path.
_PRIMARY = {
    "artifacts/runs/p610-outcome-costs-v2/outcome-costs.result.json": "artifacts/runs/p610-outcome-costs-v2-repeat/outcome-costs.result.json",
    "artifacts/runs/p610-resource-inventory/resource-inventory.result.json": "artifacts/runs/p610-resource-inventory-repeat/resource-inventory.result.json",
    "artifacts/runs/p610-retention-costs/retention-costs.result.json": "artifacts/runs/p610-retention-costs-repeat/retention-costs.result.json",
    "artifacts/runs/p611-confirmation-costs.json": "artifacts/runs/p611-confirmation-costs-repeat.json",
    "artifacts/runs/p611-confirmation-report/confirmation-report.result.json": "artifacts/runs/p611-confirmation-report-repeat/confirmation-report.result.json",
    "artifacts/runs/p612-confirmation-activity.result.json": "artifacts/runs/p612-confirmation-activity-repeat.result.json",
    "artifacts/runs/p612-confirmation-findings-pure/findings.result.json": "artifacts/runs/p612-confirmation-findings-repeat-pure/findings.result.json",
    "artifacts/runs/p612-development-findings.result.json": "artifacts/runs/p612-development-findings-repeat.result.json",
    "artifacts/runs/p67-pilot-variability.result.json": "artifacts/runs/p67-pilot-variability-repeat.result.json",
    "artifacts/runs/p67-precision-feasibility.result.json": "artifacts/runs/p67-precision-feasibility-repeat.result.json",
    "artifacts/runs/p69-confirmation-matrix/confirmation-matrix.result.json": "artifacts/runs/p69-confirmation-matrix-repeat/confirmation-matrix.result.json",
}

# Preserve each affected registered path, including copied failure receipts.
# Corrected metadata, source snapshots and successful later checks retain
# their own support status. See docs/derived-report-exceptions.md.
_EXCEPTIONS = {
    _ROOT + "p612-confirmation-activity-source-dependency-failure.json": "failed",
    _ROOT + "p612-confirmation-activity-source-preflight-failure.json": "failed",
    _ROOT + "p612-development-findings-new-checks.json": "failed",
    _ROOT + "p612-development-findings-static-checks.json": "failed",
    _ROOT + "p67-pilot-audit-first-attempt-preservation.json": "failed",
    _ROOT + "p67-pilot-audit-first-attempt/p67-pilot-audit-operation-v2.json": "failed",
    _ROOT + "p67-pilot-audit-operation-v2.json": "failed",
    _ROOT + "p67-pilot-closing-failed-attempt/p67-pilot-handoff-operation.json": "failed",
    _ROOT + "p67-pilot-closing-preflight-failure.json": "failed",
    _ROOT + "p67-pilot-closing-table-attempt/p67-pilot-handoff-operation-v3.json": "failed",
    _ROOT + "p67-pilot-first-attempt-preservation.json": "failed",
    _ROOT + "p67-pilot-first-attempt/artifacts/runs/p67-pilot-static-checks.json": "failed",
    _ROOT + "p67-pilot-first-attempt/artifacts/runs/p67-pilot-tests-operation.json": "failed",
    _ROOT + "p67-pilot-handoff-operation-v3.json": "failed",
    _ROOT + "p67-pilot-handoff-operation.json": "failed",
    _ROOT + "p67-pilot-static-checks.json": "failed",
    _ROOT + "p67-pilot-tests-operation.json": "failed",
    _ROOT + "p67-precision-first-attempt-preservation.json": "failed",
    _ROOT
    + "p67-precision-first-attempt/artifacts/runs/p67-precision-static-operation.json": "failed",
    _ROOT
    + "p67-precision-first-attempt/artifacts/runs/p67-precision-static-validation.json": "failed",
    _ROOT + "p67-precision-static-operation.json": "failed",
    _ROOT + "p67-precision-static-validation.json": "failed",
    _ROOT + "p610-outcome-costs-timeout-preservation.json": "timeout",
    _ROOT + "p610-outcome-costs-validation-timeout.json": "timeout",
    _ROOT + "p610-outcome-costs/outcome-costs.audit.json": "timeout",
    _ROOT + "p610-outcome-costs/outcome-costs.request.json": "timeout",
    _ROOT + "p610-outcome-costs/outcome-costs.result.json": "timeout",
}

_ROLES = {_AUDIT: "audit", _JOURNAL: "journal", _REQUEST: "request", _OBSERVATION: "support"}


def _identities(plan: Plan) -> dict[str, list[str]]:
    if type(plan) is not dict or tuple(plan) != tuple(_MEMBERS):
        raise ValueError("derived report membership or register order changed")
    sizes: dict[str, int] = {}
    matches: dict[str, list[str]] = defaultdict(list)
    for path, pin in plan.items():
        if type(pin) is not tuple or len(pin) != 4:
            raise ValueError("invalid derived report identity tuple")
        size, digest, family, origin = pin
        if (
            type(size) is not int
            or size <= 0
            or type(digest) is not str
            or re.fullmatch("[0-9a-f]{64}", digest) is None
            or type(family) is not str
            or type(origin) is not str
            or (family, origin) != _MEMBERS[path]
            or sizes.setdefault(digest, size) != size
        ):
            raise ValueError("inconsistent saved identity or report membership")
        matches[digest].append(path)
    return matches


def project(plan: Plan) -> list[dict[str, Any]]:
    """Retain original file order and every other path of equal length and digest."""
    matches = _identities(plan)
    published = {}
    for accepted, repeat in _PRIMARY.items():
        if plan[accepted] != plan[repeat]:
            raise ValueError("published result and repeat identities differ")
        published[accepted] = "accepted"
        published[repeat] = "repeat"

    rows = []
    for path, (size, digest, family, origin) in plan.items():
        primary = path in published
        role = _ROLES[origin]
        if primary or path.endswith(".result.json"):
            role = "result"
        rows.append(
            {
                "path": path,
                "bytes": size,
                "sha256": digest,
                "family": family,
                "origin_kind": origin,
                "role": role,
                "publication": published.get(path, _EXCEPTIONS.get(path, "support")),
                "primary": primary,
                "matching_paths": [other for other in matches[digest] if other != path],
            }
        )
    return rows
