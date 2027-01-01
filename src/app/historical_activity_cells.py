"""Bind pinned historical activity cells to their own decisions and saved clocks."""

from typing import Any

from src.app.historical_matrix_rows import FAMILIES

_Row = dict[str, Any]
_Key = tuple[str, int, str]
_OWN = "recorded_own_transactions"
_ABSENT = "no_individual_transaction_record_not_zero_activity"
_OUTCOMES = ("accepted", "rolled_back", "skipped")
_CELLS = tuple(
    (family, seed, arm)
    for family, (seeds, arms) in FAMILIES.items()
    for seed in seeds
    for arm in arms
)


def _index_decisions(decisions: list[_Row]) -> dict[_Key, list[int]]:
    """A schedule policy has one controller even when several followers use it."""
    links: dict[_Key, list[int]] = {}
    pointers: set[str] = set()
    for index, decision in enumerate(decisions):
        family, seed, owner = decision["family"], decision["seed"], decision["owner"]
        pointer = decision["source_pointer"]
        if (
            type(seed) is not int
            or not isinstance(owner, str)
            or not isinstance(pointer, str)
            or not pointer.startswith("/")
            or pointer in pointers
            or decision["outcome"] not in _OUTCOMES
        ):
            raise ValueError("invalid activity decision or duplicate reference")
        pointers.add(pointer)
        arm = f"neutral_{owner}" if family == "schedule" else owner
        links.setdefault((family, seed, arm), []).append(index)
    return links


def _check_attempts(cell: _Row, index: int, family: str, arm: str, outcomes: list[str]) -> int:
    """A counter can survive even when no individual transaction record was saved."""
    facts = cell["original_method_facts"]
    if family == "sleep":
        event = facts["sleep"]
        active = arm in FAMILIES["sleep"][1][2:7]
        if active:
            if outcomes not in (["accepted"], ["rolled_back"]) or event["outcome"] != outcomes[0]:
                raise ValueError("sleep transaction disagrees with original method facts")
        elif event is not None:
            raise ValueError("unexpected sleep transaction on control")
        attempts = int(active)
    elif family in ("combined", "parent"):
        attempts = facts["own_sleep_attempts"]
    else:
        attempts = facts["sleep_attempts"]
        if family in ("gating", "replay"):
            expected = 6 if arm in ("circadian_off", "circadian_on") else 0
            if attempts != expected:
                raise ValueError("unexpected counter-only activity")
        elif not arm.startswith("neutral_") and attempts != 0:
            raise ValueError("shared controller work charged to follower")

    counter = cell["original_work_and_capacity_fields"]["sleep_attempts"]
    expected_counter = {
        "value": attempts,
        "unit": "sleep_attempts",
        "scope": "individual_arm_original_training",
        "status": "derived",
        "reason": "derived_from_original_recorded_cost_facts",
        "source_pointers": [f"/cost_references/projection/cells/{index}/method_facts"],
    }
    if (
        type(attempts) is not int
        or type(counter["value"]) is not int
        or counter != expected_counter
    ):
        raise ValueError("invalid original sleep attempt counter")
    return attempts


def _project(cell: _Row, index: int, key: _Key, indices: list[int], decisions: list[_Row]) -> _Row:
    family, seed, arm = key
    if type(cell["seed"]) is not int or (cell["family"], cell["seed"], cell["arm"]) != key:
        raise ValueError("unexpected activity cell identity or order")
    if cell["activity_references"] != [decisions[i]["source_pointer"] for i in indices]:
        raise ValueError("activity references disagree with ordered owner decisions")

    recorded = family in ("sleep", "combined", "parent") or (
        family == "schedule" and arm.startswith("neutral_")
    )
    scope = _OWN if recorded else _ABSENT
    if cell["transaction_scope"] != scope or (indices and not recorded):
        raise ValueError("invalid transaction scope")
    outcomes = [decisions[i]["outcome"] for i in indices]
    counts = {name: outcomes.count(name) if recorded else None for name in _OUTCOMES}
    saved = cell["recorded_transaction_outcomes"]
    if saved != counts or any(type(saved[name]) is not type(counts[name]) for name in counts):
        raise ValueError("inconsistent transaction outcomes")
    attempts = _check_attempts(cell, index, family, arm, outcomes)
    if recorded and attempts != outcomes.count("accepted") + outcomes.count("rolled_back"):
        raise ValueError("individual attempt and transaction counts disagree")

    return {
        "family": family,
        "seed": seed,
        "arm": arm,
        "transaction_scope": scope,
        "sleep_attempts": attempts,
        "recorded_transaction_outcomes": counts,
        "decision_indices": indices,
    }


def project_cells(data: _Row) -> list[_Row]:
    """Join an admitted, ordered decision ledger to every original cell exactly once."""
    try:
        cells, decisions = data["cells"], data["decisions"]
        if not isinstance(decisions, list):
            raise ValueError("invalid activity decision list")
        if not isinstance(cells, list) or len(cells) != len(_CELLS):
            raise ValueError("invalid activity cell or decision grid")
        links = _index_decisions(decisions)
        rows = [
            _project(cell, index, key, links.pop(key, []), decisions)
            for index, (key, cell) in enumerate(zip(_CELLS, cells, strict=True))
        ]
        if links:
            raise ValueError("unbound activity decision owner")
        return rows
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("malformed activity cell declaration") from error
