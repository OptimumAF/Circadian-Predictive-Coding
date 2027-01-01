"""Literal activity declarations on the fixed label grid, with invented outcomes."""

from typing import Any

import pytest

from src.app.historical_activity_cells import project_cells
from src.app.historical_matrix_rows import FAMILIES

Row = dict[str, Any]
OWN = "recorded_own_transactions"
ABSENT = "no_individual_transaction_record_not_zero_activity"


def _cell(family: str, seed: int, arm: str, index: int) -> Row:
    # A saved clock and a list of individual transactions answer different questions.
    scope, attempts = OWN, 0
    accepted = rolled_back = skipped = 0
    if family in ("gating", "replay"):
        scope = ABSENT
        attempts = 6 if arm in ("circadian_off", "circadian_on") else 0
        facts: Row = {"sleep_attempts": attempts}
    elif family == "sleep":
        event = None
        if arm in FAMILIES["sleep"][1][2:7]:
            attempts = 1
            accepted, rolled_back = (0, 1) if arm == "gating_reset" else (1, 0)
            event = {"outcome": "rolled_back" if rolled_back else "accepted"}
        facts = {"sleep": event}
    elif family == "schedule":
        if arm == "neutral_periodic":
            attempts, accepted, rolled_back, skipped = 2, 1, 1, 22
        elif arm.startswith("neutral_"):
            skipped = 24
        else:
            scope = ABSENT
        facts = {
            "sleep_attempts": attempts,
            "controller_accepted_events": 1 if arm.endswith("_periodic") else 0,
        }
    else:
        if arm in FAMILIES["combined"][1][6:15] or arm in FAMILIES["parent"][1][3:6]:
            skipped = 24
        facts = {"own_sleep_attempts": 0}
    counts: Row = {"accepted": accepted, "rolled_back": rolled_back, "skipped": skipped}
    return {
        "family": family,
        "seed": seed,
        "arm": arm,
        "recorded_transaction_outcomes": counts if scope == OWN else dict.fromkeys(counts),
        "transaction_scope": scope,
        "original_method_facts": facts,
        "original_work_and_capacity_fields": {
            "sleep_attempts": {
                "value": attempts,
                "unit": "sleep_attempts",
                "scope": "individual_arm_original_training",
                "status": "derived",
                "reason": "derived_from_original_recorded_cost_facts",
                "source_pointers": [f"/cost_references/projection/cells/{index}/method_facts"],
            }
        },
        "activity_references": [],
    }


def _grid() -> Row:
    cells: list[Row] = []
    decisions: list[Row] = []
    context = 0
    for family, (seeds, arms) in FAMILIES.items():
        for seed in seeds:
            start = len(cells)
            for arm in arms:
                cells.append(_cell(family, seed, arm, len(cells)))
            if family == "sleep":
                slots = arms[2:7]
            elif family == "schedule":
                slots = arms[2:9:3]
            elif family == "combined":
                slots = arms[6:15]
            elif family == "parent":
                slots = arms[3:6]
            else:
                slots = ()
            base = f"/cost_references/projection/seed_contexts/{context}/legacy_train_context"
            for epoch in range(1 if family == "sleep" else 24):
                for slot, arm in enumerate(slots):
                    index = start + arms.index(arm)
                    owner, outcome = arm, "skipped"
                    pointer = f"{base}/opportunities/{epoch}/decisions/{slot}"
                    if family == "sleep":
                        outcome = "rolled_back" if arm == "gating_reset" else "accepted"
                        pointer = f"/cost_references/projection/cells/{index}/method_facts/sleep"
                    if family == "schedule":
                        owner = arm.removeprefix("neutral_")
                        if owner == "periodic" and epoch in (3, 7):
                            outcome = "accepted" if epoch == 3 else "rolled_back"
                    cells[index]["activity_references"].append(pointer)
                    decisions.append(
                        dict(
                            family=family,
                            seed=seed,
                            owner=owner,
                            outcome=outcome,
                            source_pointer=pointer,
                        )
                    )
            context += 1
    return {"cells": cells, "decisions": decisions}


def test_should_keep_absence_measured_zeros_and_single_controller_ownership_distinct() -> None:
    data = _grid()
    rows = project_cells(data)
    assert len(rows) == 560
    assert rows[35] == dict(
        family="replay",
        seed=101,
        arm="circadian_on",
        transaction_scope=ABSENT,
        sleep_attempts=6,
        recorded_transaction_outcomes=dict.fromkeys(("accepted", "rolled_back", "skipped")),
        decision_indices=[],
    )
    assert rows[110]["recorded_transaction_outcomes"] == dict(accepted=0, rolled_back=0, skipped=0)
    assert rows[112]["decision_indices"] == [0]
    assert rows[116]["recorded_transaction_outcomes"]["rolled_back"] == 1
    assert rows[200]["decision_indices"] == rows[201]["decision_indices"] == []
    assert rows[201]["recorded_transaction_outcomes"]["accepted"] is None
    assert rows[202] == dict(
        family="schedule",
        seed=199,
        arm="neutral_periodic",
        transaction_scope=OWN,
        sleep_attempts=2,
        recorded_transaction_outcomes=dict(accepted=1, rolled_back=1, skipped=22),
        decision_indices=list(range(50, 122, 3)),
    )
    assert rows[316]["decision_indices"] == list(range(770, 986, 9))
    assert rows[483]["decision_indices"] == list(range(2930, 3002, 3))
    assert rows[-1]["arm"] == "pc_13_off"
    rows[202]["recorded_transaction_outcomes"]["accepted"] = 77
    assert data["cells"][202]["recorded_transaction_outcomes"]["accepted"] == 1


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate-cell",
        "absent-zero",
        "recorded-null",
        "bad-scope",
        "bool-count",
        "counter-kind",
        "own-attempts",
        "controller-reference",
        "reordered",
        "foreign-pointer",
        "sleep-outcome",
        "same-attempt-different-outcome",
        "counter-pointer",
    ],
)
def test_should_refuse_changed_owner_references_or_counter_facts(fault: str) -> None:
    grid = _grid()
    cells, decisions = grid["cells"], grid["decisions"]
    controller = cells[202]
    attempts = controller["original_work_and_capacity_fields"]["sleep_attempts"]
    if fault == "duplicate-cell":
        cells[-1] = cells[-2]
    elif fault == "absent-zero":
        cells[35]["recorded_transaction_outcomes"]["accepted"] = 0
    elif fault == "recorded-null":
        cells[110]["recorded_transaction_outcomes"]["skipped"] = None
    elif fault == "bad-scope":
        cells[200]["transaction_scope"] = OWN
    elif fault == "bool-count":
        controller["recorded_transaction_outcomes"]["accepted"] = True
    elif fault == "counter-kind":
        attempts["value"] = 2.0
    elif fault == "own-attempts":
        cells[483]["original_method_facts"]["own_sleep_attempts"] = 1
    elif fault == "controller-reference":
        cells[201]["activity_references"] = controller["activity_references"].copy()
    elif fault == "reordered":
        controller["activity_references"].reverse()
    elif fault == "foreign-pointer":
        decisions[50]["source_pointer"] = decisions[51]["source_pointer"]
    elif fault == "sleep-outcome":
        cells[116]["original_method_facts"]["sleep"]["outcome"] = "accepted"
    elif fault == "same-attempt-different-outcome":
        decisions[59]["outcome"] = "rolled_back"
    else:
        attempts["source_pointers"] = ["/cost_references/projection/cells/201/method_facts"]
    with pytest.raises(ValueError):
        project_cells(grid)
