"""Map the admitted derived-report register to publication roles without opening saved bodies."""

from collections import defaultdict
from hashlib import sha256
import json
import re
from typing import Any

Plan = dict[str, tuple[int, str, str, str]]
_ROOT = "artifacts/runs/"
_OBSERVATION = "saved_result_or_observation"
_JOURNAL = "saved_journal_assertions"
_AUDIT = "saved_audit_with_possible_upstream_assertions"
_REQUEST = "saved_request_declaration"

# Ordered [path, family, origin_kind] triples from the eleven groups of
# register blob 5e60a55791f8ad21e1687b1468428e2687cb29c2. Keep the order
# independently pinned without duplicating the entire file list here.
_MEMBERS_SHA256 = "38eb144dcacea120171449fefedce3db06b89052c1cd275cc925b92acd85def5"


def _membership(members: dict[str, tuple[str, str]]) -> str:
    rows = [(path, family, origin) for path, (family, origin) in members.items()]
    return sha256(json.dumps(rows, separators=(",", ":")).encode("ascii")).hexdigest()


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
    if type(plan) is not dict:
        raise ValueError("derived report membership or register order changed")
    members: dict[str, tuple[str, str]] = {}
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
            or type(path) is not str
            or sizes.setdefault(digest, size) != size
        ):
            raise ValueError("inconsistent saved identity or report membership")
        members[path] = family, origin
        matches[digest].append(path)
    if _membership(members) != _MEMBERS_SHA256:
        raise ValueError("derived report membership or register order changed")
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
