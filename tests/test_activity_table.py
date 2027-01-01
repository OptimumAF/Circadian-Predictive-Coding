"""Tiny invented public cells for the activity table. No ledger admission or scientific IO."""

from copy import deepcopy
from typing import Any

from scripts.activity_table import render


_Cell = dict[str, Any]
_RECORDED = "recorded_own_transactions"
_ABSENT = "no_individual_transaction_record_not_zero_activity"
_HEADER = (
    "| Family | Arm | Decision scope | Seeds | Recorded | Absent | Sleep attempts | "
    "Accepted | Rolled back | Skipped |\n"
    "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
)


def _cell(
    family: str,
    seed: int,
    arm: str,
    attempts: int,
    outcomes: tuple[int, int, int] | None = None,
    indices: tuple[int, ...] = (),
) -> _Cell:
    accepted, rolled_back, skipped = outcomes if outcomes is not None else (None, None, None)
    return {
        "family": family,
        "seed": seed,
        "arm": arm,
        "transaction_scope": _ABSENT if outcomes is None else _RECORDED,
        "sleep_attempts": attempts,
        "recorded_transaction_outcomes": {
            "accepted": accepted,
            "rolled_back": rolled_back,
            "skipped": skipped,
        },
        "decision_indices": list(indices),
    }


def test_should_keep_original_counters_without_inventing_replay_commits() -> None:
    cells = [
        _cell("replay", 101, "pc_off", 0),
        _cell("replay", 101, "circadian_on", 6),
        _cell("replay", 103, "pc_off", 0),
        _cell("replay", 103, "circadian_on", 6),
    ]
    assert render({"cells": cells}) == (
        _HEADER
        + "| replay | pc_off | counter only | 2 | 0 | 2 | 0 | unmeasured | unmeasured | unmeasured |\n"
        + "| replay | circadian_on | counter only | 2 | 0 | 2 | 12 | unmeasured | unmeasured | unmeasured |\n"
    )


def test_should_charge_only_the_neutral_controller_and_keep_wide_controls_distinct() -> None:
    cells = [
        _cell("schedule", 199, "backprop_periodic", 0),
        _cell("schedule", 199, "pc_periodic", 0),
        _cell("schedule", 199, "neutral_periodic", 6, (5, 1, 18), tuple(range(0, 72, 3))),
        _cell("schedule", 199, "backprop_12_no_sleep", 0),
        _cell("schedule", 211, "backprop_periodic", 0),
        _cell("schedule", 211, "pc_periodic", 0),
        _cell("schedule", 211, "neutral_periodic", 6, (4, 2, 18), tuple(range(72, 144, 3))),
        _cell("schedule", 211, "backprop_12_no_sleep", 0),
    ]
    assert render({"cells": cells}) == (
        _HEADER
        + "| schedule | backprop_periodic | matched follower | 2 | 0 | 2 | 0 | unmeasured | unmeasured | unmeasured |\n"
        + "| schedule | pc_periodic | matched follower | 2 | 0 | 2 | 0 | unmeasured | unmeasured | unmeasured |\n"
        + "| schedule | neutral_periodic | neutral controller | 2 | 2 | 0 | 12 | 9 | 3 | 36 |\n"
        + "| schedule | backprop_12_no_sleep | wide control | 2 | 0 | 2 | 0 | unmeasured | unmeasured | unmeasured |\n"
    )


def test_should_distinguish_an_empty_record_from_skips_and_rollback_in_stored_order() -> None:
    cells = [
        _cell("combined", 277, "neutral_full_replay", 0, (0, 0, 0)),
        _cell("combined", 277, "full", 6, (4, 2, 18), tuple(range(0, 216, 9))),
        _cell("combined", 277, "minus_schedule", 0, (0, 0, 24), tuple(range(4, 216, 9))),
    ]
    assert render({"cells": cells}) == (
        _HEADER
        + "| combined | neutral_full_replay | arm record | 1 | 1 | 0 | 0 | 0 | 0 | 0 |\n"
        + "| combined | full | arm record | 1 | 1 | 0 | 6 | 4 | 2 | 18 |\n"
        + "| combined | minus_schedule | arm record | 1 | 1 | 0 | 0 | 0 | 0 | 24 |\n"
    )


def test_should_keep_identically_named_arms_separate_between_families() -> None:
    cells = [
        _cell("replay", 101, "pc_off", 0),
        _cell("combined", 277, "pc_off", 0, (0, 0, 0)),
    ]
    assert render({"cells": cells}) == (
        _HEADER
        + "| replay | pc_off | counter only | 1 | 0 | 1 | 0 | unmeasured | unmeasured | unmeasured |\n"
        + "| combined | pc_off | arm record | 1 | 1 | 0 | 0 | 0 | 0 | 0 |\n"
    )


def test_should_leave_the_projection_unchanged_and_omit_event_details() -> None:
    view = {
        "cells": [
            _cell("gating", 101, "chemical_gating", 0),
            _cell("sleep", 151, "structure_only", 1, (0, 1, 0), (0,)),
        ],
        "decisions": [{"reason": "inert_guard_detail"}],
        "replay_offers": [{"ordinal": 123456}],
    }
    original = deepcopy(view)
    text = render(view)
    assert view == original
    assert text == render(original)
    assert text == (
        _HEADER
        + "| gating | chemical_gating | counter only | 1 | 0 | 1 | 0 | unmeasured | unmeasured | unmeasured |\n"
        + "| sleep | structure_only | arm record | 1 | 1 | 0 | 1 | 0 | 1 | 0 |\n"
    )
