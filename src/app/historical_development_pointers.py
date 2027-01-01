"""Join admitted P6.12 development cells to both stored score layouts without scoring."""

import json
from typing import Any

from src.app.historical_development_rows import _COUNTS

_Row = dict[str, Any]
_COMMON = {"a_after_a", "a_after_b", "b_after_b", "final_mean_task_accuracy"}
_CELL = {"family", "seed", "arm", "scores", "result_pointer"}


def _addresses(binding: _Row, family: int, position: int, pilot: bool) -> _Row:
    role = (
        f"/seed_results/{position}/source_role"
        if pilot
        else f"/train_facts/seed_results/{position}/role"
    )
    addresses = {
        "setting_pointer": (
            f"/original_inputs/original_scope/manifest/families/{family}/development_manifest_json"
        ),
        "original_bundle": 2 * family,
        "repeat_bundle": 2 * family + 1,
        "role_counts_pointer": f"{role}_counts",
        "role_hashes_pointer": f"{role}_hashes",
    }
    if any(
        type(binding[key]) is not type(value) or binding[key] != value
        for key, value in addresses.items()
    ):
        raise ValueError("development binding address differs")
    return addresses


def _methods(result: _Row, position: int, seed: int, pilot: bool, width: int) -> list[_Row]:
    rows = result["seed_results" if pilot else "scored_seeds"]
    if type(rows) is not list or len(rows) != 3:
        raise ValueError("incomplete saved development seeds")
    record = rows[position]
    methods = record["methods" if pilot else "arms"]
    if (
        type(record["seed"]) is not int
        or record["seed"] != seed
        or type(methods) is not list
        or len(methods) != width
    ):
        raise ValueError("saved development seed or arm count differs")
    return methods


def _match(method: _Row, arm: str, scores: _Row, pilot: bool) -> None:
    if method["method" if pilot else "name"] != arm:
        raise ValueError("saved development arm differs")
    observed = method["development"] if pilot else {k: v for k, v in method.items() if k != "name"}
    # The pilot arithmetic tolerance cannot substitute for literal stored equality.
    # Preserve integer vs float, signed zero and null in either result copy.
    if type(observed) is not dict or json.dumps(
        observed, sort_keys=True, allow_nan=False
    ) != json.dumps(scores, sort_keys=True, allow_nan=False):
        raise ValueError("saved development score declaration differs")


def _check_cell(
    cell: _Row, family: str, seed: int, arm: str, pointer: str, fields: set[str]
) -> None:
    if (
        type(cell) is not dict
        or cell.keys() != _CELL
        or cell["family"] != family
        or type(cell["seed"]) is not int
        or cell["seed"] != seed
        or cell["arm"] != arm
        or cell["result_pointer"] != pointer
        or type(cell["scores"]) is not dict
        or cell["scores"].keys() != fields
    ):
        raise ValueError("development cell address or score scope differs")


def _seed_rows(
    cells: list[_Row], start: int, family: str, group: int, position: int, binding: _Row
) -> list[_Row]:
    width = _COUNTS[family][0]
    pilot = family in ("gating", "replay")
    addresses = _addresses(binding, group, position, pilot)
    seed = binding["seed"]
    arms = binding["arms"]
    if (
        type(seed) is not int
        or seed <= 0
        or type(arms) is not list
        or len(arms) != width
        or any(type(arm) is not str or not arm.strip() for arm in arms)
        or len(set(arms)) != width
    ):
        raise ValueError("invalid development seed or arm declaration")
    original = _methods(binding["original_result"], position, seed, pilot, width)
    repeat = _methods(binding["repeat_result"], position, seed, pilot, width)
    fields = _COMMON | (
        {"signed_forgetting"}
        if family == "gating"
        else {"signed_forgetting_a", "retention_ratio_a"}
    )
    rows = []
    for slot, arm in enumerate(arms):
        cell = cells[start + slot]
        pointer = (
            f"/seed_results/{position}/methods/{slot}/development"
            if pilot
            else f"/scored_seeds/{position}/arms/{slot}"
        )
        _check_cell(cell, family, seed, arm, pointer, fields)
        for method in (original[slot], repeat[slot]):
            _match(method, arm, cell["scores"], pilot)
        rows.append(
            dict(
                cell_index=start + slot,
                family=family,
                seed=seed,
                arm=arm,
                result_pointer=pointer,
                **addresses,
            )
        )
    return rows


def bind_cells(cells: list[_Row], bindings: dict[str, list[_Row]]) -> list[_Row]:
    """Check both result addresses for every admitted cell and return only public locators."""
    if (
        type(cells) is not list
        or len(cells) != 168
        or type(bindings) is not dict
        or tuple(bindings) != tuple(_COUNTS)
    ):
        raise ValueError("expected the six complete ordered development families")
    rows: list[_Row] = []
    try:
        for group, (family, seeds) in enumerate(bindings.items()):
            if type(seeds) is not list or len(seeds) != 3:
                raise ValueError("expected three development seed bindings")
            for position, binding in enumerate(seeds):
                rows.extend(_seed_rows(cells, len(rows), family, group, position, binding))
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError, RecursionError) as exc:
        raise ValueError("invalid historical development address") from exc
    return rows
