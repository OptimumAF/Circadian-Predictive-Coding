"""In-memory matrix controls with invented literal records and no study inputs."""

from typing import Any

import pytest

import src.app.historical_matrix_rows as saved

Row = dict[str, Any]
ORDER = (("a_after_a", "a", "a"), ("a_after_b", "b", "a"), ("b_after_b", "b", "b"))
ZERO_BASE = {("schedule", 233, "pc_12_no_sleep"), ("parent", 373, "pc_13_off")}
# Literal endpoint counts/fractions, final mean, signed forgetting, retention, transfer and sign.
Pattern = tuple[
    tuple[int, int, int], tuple[float, float, float], float, float, float | None, float, str
]
GAIN: Pattern = ((10, 20, 30), (0.25, 0.5, 0.75), 0.625, -0.25, 2.0, 0.25, "positive")
LOSS: Pattern = ((20, 10, 30), (0.5, 0.25, 0.75), 0.5, 0.25, 0.5, -0.25, "negative")
LEVEL: Pattern = ((20, 20, 30), (0.5, 0.5, 0.75), 0.625, 0.0, 1.0, -0.0, "zero")
UNDEFINED: Pattern = ((0, 20, 30), (0.0, 0.5, 0.75), 0.625, -0.5, None, 0.5, "positive")


def _row(index: int, family: str, seed: int, arm: str, pattern: Pattern) -> Row:
    counts, fractions, mean, forgetting, ratio, transfer, direction = pattern
    endpoints: list[Row] = []
    slots: list[Row] = []
    metrics: Row = {}
    for offset, (name, checkpoint, phase) in enumerate(ORDER):
        pointer = f"/endpoint_evaluations/{3 * index + offset}"
        # The two A stages share a role. Shared seed labels also cross family boundaries.
        record = dict(
            family=family,
            seed=seed,
            arm=arm,
            endpoint=name,
            checkpoint=checkpoint,
            phase=phase,
            role_sha256=f"{seed:062x}{phase}{phase}",
            example_count=40,
            result=dict(correct_count=counts[offset], failure=None),
        )
        endpoints.append(dict(pointer=pointer, record=record))
        slots.append(
            dict(
                value=fractions[offset],
                status="measured",
                reason=None,
                endpoint_pointer=pointer,
            )
        )
        metrics[name] = dict(value=fractions[offset], reason=None)
    metrics.update(
        final_mean_task_accuracy=dict(value=mean, reason=None),
        signed_forgetting_a=dict(value=forgetting, reason=None),
        retention_ratio_a=dict(value=ratio, reason="zero_a_after_a" if ratio is None else None),
    )
    absent = dict(
        status="unmeasured",
        value=None,
        reason="not_declared_before_task_b_arrival",
        endpoint_pointer=None,
    )
    return dict(
        family=family,
        seed=seed,
        arm=arm,
        score_role="independent_confirmation_final_test",
        original_cell_failure=None,
        accuracy_matrix=[[slots[0], absent], [slots[1], slots[2]]],
        metrics=metrics,
        backward_transfer_a=dict(
            value=transfer,
            direction=direction,
            reason=None,
            interpretation="descriptive_a_after_b_minus_a_after_a_same_stored_roles",
        ),
        forward_transfer_b=dict(
            value=None,
            reason="b_after_a_and_untrained_reference_not_declared",
        ),
        endpoints=endpoints,
    )


def _matrix(change: str = "") -> Row:
    # Two reserved zero-base locations also use a positive illustration. No observations inferred.
    patterns = iter([GAIN] * 239 + [LOSS] * 87 + [LEVEL] * 232)
    rows: list[Row] = []
    for family, (seeds, arms) in saved.FAMILIES.items():
        for seed in seeds:
            for arm in arms:
                pattern = UNDEFINED if (family, seed, arm) in ZERO_BASE else next(patterns)
                if change == "direction-total" and len(rows) == 0:
                    pattern = LOSS
                if change == "moved-null":
                    if len(rows) == 0:
                        pattern = UNDEFINED
                    elif pattern is UNDEFINED and family == "schedule":
                        pattern = GAIN
                rows.append(_row(len(rows), family, seed, arm, pattern))
    assert len(rows) == 560
    assert next(patterns, None) is None
    return {"rows": rows}


def test_full_grid_preserves_unmeasured_slots_losses_and_undefined_ratios() -> None:
    matrix = _matrix()
    saved.validate_rows(matrix)
    rows = matrix["rows"]
    assert rows[0]["metrics"]["retention_ratio_a"]["value"] == 2.0
    assert rows[0]["accuracy_matrix"][0][1]["value"] is None
    assert rows[0]["forward_transfer_b"]["value"] is None
    assert rows[239]["backward_transfer_a"]["value"] == -0.25
    assert rows[-1]["endpoints"][-1]["pointer"] == "/endpoint_evaluations/1679"
    assert {
        (row["family"], row["seed"], row["arm"])
        for row in rows
        if row["metrics"]["retention_ratio_a"]["value"] is None
    } == ZERO_BASE


@pytest.mark.parametrize(
    "change",
    [
        "truncated",
        "order",
        "moved-null",
        "direction-total",
        "float-seed",
        "wrong-arm",
        "scope",
        "failed-cell",
        "record-pointer",
        "slot-pointer",
        "checkpoint",
        "task",
        "endpoint-name",
        "cross-family-role",
        "float-count",
        "failed-endpoint",
        "unknown-value",
        "unknown-reason",
        "forward",
        "endpoint-metric",
        "forgetting",
        "clipped",
        "transfer-sign",
    ],
)
def test_reject_missing_mislabeled_or_inconsistent_matrix_facts(change: str) -> None:
    matrix = _matrix(change)
    rows = matrix["rows"]
    last = rows[-1]
    item = last["endpoints"][-1]
    record = item["record"]
    if change == "truncated":
        rows.pop()
    elif change == "order":
        rows[-2], rows[-1] = rows[-1], rows[-2]
    elif change == "float-seed":
        last["seed"] = float(last["seed"])
    elif change == "wrong-arm":
        record["arm"] = rows[-2]["arm"]
    elif change == "scope":
        last["score_role"] = "development"
    elif change == "failed-cell":
        last["original_cell_failure"] = {"code": "unavailable"}
    elif change == "record-pointer":
        item["pointer"] = "/endpoint_evaluations/1678"
    elif change == "slot-pointer":
        last["accuracy_matrix"][1][0]["endpoint_pointer"] = item["pointer"]
    elif change == "checkpoint":
        record["checkpoint"] = "a"
    elif change == "task":
        record["phase"] = "a"
    elif change == "endpoint-name":
        record["endpoint"] = "b_after_a"
    elif change == "cross-family-role":
        # Rebind every B entry for the first replay seed. Replay stays locally consistent.
        for row in rows[30:38]:
            row["endpoints"][2]["record"]["role_sha256"] = "e" * 64
    elif change == "float-count":
        record["result"]["correct_count"] = 30.0
    elif change == "failed-endpoint":
        record["result"]["failure"] = {"code": "unavailable"}
    elif change == "unknown-value":
        last["accuracy_matrix"][0][1]["value"] = 0.0
    elif change == "unknown-reason":
        last["accuracy_matrix"][0][1]["reason"] = "failed"
    elif change == "forward":
        last["forward_transfer_b"]["value"] = 0.0
    elif change == "endpoint-metric":
        last["metrics"]["b_after_b"]["value"] = 0.5
    elif change == "forgetting":
        rows[239]["metrics"]["signed_forgetting_a"]["value"] = -0.25
    elif change == "clipped":
        rows[0]["metrics"]["retention_ratio_a"]["value"] = 1.0
    elif change == "transfer-sign":
        rows[239]["backward_transfer_a"]["direction"] = "positive"
    with pytest.raises(ValueError):
        saved.validate_rows(matrix)
