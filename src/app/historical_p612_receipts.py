"""Bind P6.12 support receipts to register rows without opening primary results."""

from __future__ import annotations

from hashlib import sha256
import re
from typing import Any

from src.app.historical_factor_work import _decode
from src.app.historical_p612_links import verify_links

Row = dict[str, Any]
Plan = dict[str, tuple[int, str]]

# Public register positions 65..103, including preserved failures and the v1 snapshot.
MEMBERS = (
    "p612-confirmation-activity-actual-validation.json",
    "p612-confirmation-activity-handoff-validation.json",
    "p612-confirmation-activity-new-checks.json",
    "p612-confirmation-activity-original-b2a-acceptance-audit.json",
    "p612-confirmation-activity-related-checks.json",
    "p612-confirmation-activity-repeat.operation.json",
    "p612-confirmation-activity-repeat.result.json",
    "p612-confirmation-activity-source-dependency-failure.json",
    "p612-confirmation-activity-source-preflight-failure.json",
    "p612-confirmation-activity-source.json",
    "p612-confirmation-activity-static-checks.json",
    "p612-confirmation-activity.operation.json",
    "p612-confirmation-activity.result.json",
    "p612-confirmation-findings-acceptance-audit.json",
    "p612-confirmation-findings-handoff-validation.json",
    "p612-confirmation-findings-new-checks.json",
    "p612-confirmation-findings-pure/findings.result.json",
    "p612-confirmation-findings-pure/operation.json",
    "p612-confirmation-findings-related-checks.json",
    "p612-confirmation-findings-repeat-pure/findings.result.json",
    "p612-confirmation-findings-repeat-pure/operation.json",
    "p612-confirmation-findings-source.json",
    "p612-confirmation-findings-static-checks.json",
    "p612-confirmation-findings-validation.json",
    "p612-development-findings-actual-validation.json",
    "p612-development-findings-attempt-v1-source/src/config/p612_development_inputs.json",
    "p612-development-findings-handoff-validation.json",
    "p612-development-findings-new-checks-v2.json",
    "p612-development-findings-new-checks.json",
    "p612-development-findings-original-b1-acceptance-audit.json",
    "p612-development-findings-related-checks-v2.json",
    "p612-development-findings-repeat.operation.json",
    "p612-development-findings-repeat.result.json",
    "p612-development-findings-source-v2.json",
    "p612-development-findings-source.json",
    "p612-development-findings-static-checks-v2.json",
    "p612-development-findings-static-checks.json",
    "p612-development-findings.operation.json",
    "p612-development-findings.result.json",
)
_RETAINED = tuple(name for name in MEMBERS if not name.endswith(".result.json"))

# Family, original/repeat (operation, result), validation, acceptance, handoff, worker clock, cap.
_GROUPS = (
    ("derived-confirmation-findings", ((82, 81), (85, 84)), 88, 78, 79, "elapsed_seconds", 120),
    (
        "derived-development-findings",
        ((102, 103), (96, 97)),
        89,
        94,
        91,
        "validation_elapsed_seconds",
        120,
    ),
    (
        "derived-confirmation-activity",
        ((76, 77), (70, 71)),
        65,
        68,
        66,
        "worker_elapsed_seconds",
        180,
    ),
)


def _admit(pins: Plan, bodies: dict[str, bytes]) -> dict[int, Row]:
    if (
        type(pins) is not dict
        or tuple(pins) != MEMBERS
        or type(bodies) is not dict
        or bodies.keys() != set(_RETAINED)
        or any(type(key) is not str for key in (*pins, *bodies))
    ):
        raise ValueError("P6.12 support selection differs")
    ids: dict[int, Row] = {}
    total = 0
    for index, name in enumerate(MEMBERS, 65):
        pin = pins[name]
        if (
            type(pin) is not tuple
            or len(pin) != 2
            or type(pin[0]) is not int
            or not 0 < pin[0] <= 43_831_409
            or type(pin[1]) is not str
            or not re.fullmatch("[0-9a-f]{64}", pin[1])
        ):
            raise ValueError("invalid P6.12 identity")
        size, digest = pin
        ids[index] = {"byte_count": size, "sha256": digest}
        if name in bodies:
            raw = bodies[name]
            total += size
            if (
                type(raw) is not bytes
                or len(raw) != size
                or size > 118_250
                or total > 659_236
                or sha256(raw).hexdigest() != digest
            ):
                raise ValueError("P6.12 support bytes differ")
    return ids


def build_rows(pins: Plan, bodies: dict[str, bytes]) -> list[Row]:
    """Return only public operation fields after the complete support join succeeds."""
    ids = _admit(pins, bodies)
    try:
        records = {i: _decode(bodies[name]) for i, name in enumerate(MEMBERS, 65) if name in bodies}
        verify_links(ids, records)
    except (ValueError, TypeError, LookupError, AttributeError, OverflowError, RecursionError):
        raise ValueError("invalid P6.12 support records") from None

    rows: list[Row] = []
    for family, pair, validation, acceptance, handoff, clock, cap in _GROUPS:
        (op_a, result_a), (op_b, result_b) = pair
        if ids[result_a] != ids[result_b] or ids[op_a]["sha256"] == ids[op_b]["sha256"]:
            raise ValueError("P6.12 repeat identity mismatch")
        limit = "budget_seconds" if clock == "elapsed_seconds" else "hard_operation_budget_seconds"
        for attempt, (op, result) in zip(("original", "repeat"), pair, strict=True):
            elapsed = records[op].get(clock, -1)
            budget = records[op].get(limit, -1)
            if (
                type(elapsed) not in (int, float)
                or type(budget) not in (int, float)
                or not 0 <= elapsed < budget <= cap
            ):
                raise ValueError("invalid P6.12 operation timing")
            rows.append(
                {
                    "family": family,
                    "attempt": attempt,
                    "operation_row": op,
                    "result_row": result,
                    "validation_row": validation,
                    "acceptance_row": acceptance,
                    "handoff_row": handoff,
                    "worker_seconds": elapsed,
                    "operation_sha256": ids[op]["sha256"],
                    "result_sha256": ids[result]["sha256"],
                }
            )
    return rows
