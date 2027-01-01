"""Join the two published confirmation views without estimating any paired outcomes."""

from hashlib import sha256
import json
import re
from typing import Any

from src.app.historical_factor_work import _canonical, _decode
from src.app.historical_interval_vectors import validate_vectors
from src.app.historical_intervals import (
    ANALYSIS_ID,
    CONTRACT_SHA256,
    DECLARATIONS,
    PINS,
    _digest,
)
from src.app.historical_matrix_rows import FAMILIES
from src.app.historical_paired_cells import cells

_Row = dict[str, Any]
_Cell = tuple[str, int, str]
INTERVAL_PIN = (654_082, "42f6945b8f9bf4652bf8a97e808898ec55d90eede180b5deafb2905444e703bb")
COST_PIN = (32_922, "24a491209a16c122b87cc545911f38421890d8e11c9180ba7650af60e40c0c31")
_WORK = (
    "wake_updates",
    "applied_replay_updates",
    "rejected_executed_replay_updates",
    "executed_optimizer_updates",
)


def _admit(raw: bytes, pin: tuple[int, str]) -> None:
    if type(raw) is not bytes or len(raw) != pin[0] or sha256(raw).hexdigest() != pin[1]:
        raise ValueError("paired cost input identity differs")


def _view(raw: bytes) -> _Row:
    view = _decode(raw)
    if view.keys() != {"pins", "scope", "analysis_contract", "replication", "coverage", "families"}:
        raise ValueError("unexpected interval projection fields")
    text = json.dumps(view, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if (text + "\n").encode("utf-8") != raw:
        raise ValueError("noncanonical interval projection")
    contract = view["analysis_contract"]
    if (
        _digest(contract) != CONTRACT_SHA256
        or contract["score_role"] != "independent_confirmation_final_test"
        or contract["comparison_sign"] != "left_minus_right"
    ):
        raise ValueError("confirmation contrast declaration differs")
    pins = {k: {"bytes": n, "sha256": h} for k, (n, h) in PINS.items()}
    # The whole derivative pin binds the endpoint digest. No endpoint records are needed.
    endpoints = view["scope"]["endpoints_sha256"]
    scope = {
        "historical_only": True,
        "outer_selection_scored": False,
        "new_training_or_final_source_access": False,
        "families_sha256": _digest(view["families"]),
        "endpoints_sha256": endpoints,
        "analysis_identity": ANALYSIS_ID,
        "analysis_contract_sha256": CONTRACT_SHA256,
        "cost_vector_identity": DECLARATIONS["cost_vector_identity"],
    }
    if (
        not re.fullmatch("[0-9a-f]{64}", endpoints)
        or _canonical(view["pins"]) != _canonical(pins)
        or _canonical(view["scope"]) != _canonical(scope)
        or _canonical(view["replication"]) != _canonical(DECLARATIONS["replication"])
    ):
        raise ValueError("confirmation scope or provenance differs")
    validate_vectors(
        {
            "analysis_contract": contract,
            "analysis": {"families": view["families"]},
            "coverage": view["coverage"],
        }
    )
    return view


def _bind(contract: _Row, ledger: dict[_Cell, _Row]) -> None:
    """Match the two producers' inventories independently of lookup insertion order."""
    index = context = 0
    for declaration, (family, (seeds, arms)) in zip(
        contract["families"], FAMILIES.items(), strict=True
    ):
        if (
            declaration["name"] != family
            or declaration["seeds"] != list(seeds)
            or declaration["arms"] != list(arms)
        ):
            raise ValueError("cost roster differs from the analysis contract")
        for seed in seeds:
            for arm in arms:
                key = (family, seed, arm)
                cell = ledger[key]
                if (
                    (cell["family"], cell["seed"], cell["arm"]) != key
                    or type(cell["seed"]) is not int
                    or type(cell["cell_index"]) is not int
                    or cell["cell_index"] != index
                    or type(cell["context_index"]) is not int
                    or cell["context_index"] != context
                ):
                    raise ValueError("wrong confirmation cost address")
                index += 1
            context += 1
    if len(ledger) != index:
        raise ValueError("unexpected cost cells")


def _limits(contrast: _Row) -> _Row:
    """Keep the saved simultaneous statements separate from marginal intervals."""
    result: _Row = {}
    for metric in contrast["metrics"]:
        if metric["primary_endpoint"]:
            name = metric["metric"]
            summary = metric["summary"]
            bounds = summary["simultaneous_interval"]
            result[f"{name}_status"] = summary["interval_status"]
            result[f"{name}_lower"] = None if bounds is None else bounds["lower"]
            result[f"{name}_upper"] = None if bounds is None else bounds["upper"]
    return result


def _join(view: _Row, ledger: dict[_Cell, _Row]) -> list[_Row]:
    rows: list[_Row] = []
    for family in view["families"]:
        name = family["name"]
        seeds, _ = FAMILIES[name]
        # validate_vectors checks that the final arm metric is retention and
        # that all observations in every saved vector follow the declared seeds.
        retention = {
            arm["name"]: arm["metrics"][-1]["summary"]["observations"] for arm in family["arms"]
        }
        for contrast in family["contrasts"]:
            left, right = contrast["left"], contrast["right"]
            if left == right:
                raise ValueError("self comparison")
            limits = _limits(contrast)
            for i, seed in enumerate(seeds):
                sides = {"left": ledger[name, seed, left], "right": ledger[name, seed, right]}
                row = {
                    "row": len(rows),
                    "family": name,
                    "seed": seed,
                    "left": left,
                    "right": right,
                    "left_cell_index": sides["left"]["cell_index"],
                    "right_cell_index": sides["right"]["cell_index"],
                }
                for side, cell in sides.items():
                    for key in _WORK:
                        row[f"{side}_{key}"] = cell[key]
                for metric in contrast["metrics"]:
                    observation = metric["summary"]["observations"][i]
                    row[f"difference_{metric['metric']}"] = observation["value"]
                row.update(limits)
                for side, cell in sides.items():
                    saved = retention[cell["arm"]][i]
                    row[f"{side}_retention_ratio_a"] = saved["value"]
                    row[f"{side}_retention_reason"] = saved["reason"]
                rows.append(row)
    return rows


def build_rows(intervals: bytes, costs: bytes) -> list[_Row]:
    """Copy each declared contrast in order, preserving family-local seed pairing."""
    _admit(intervals, INTERVAL_PIN)
    _admit(costs, COST_PIN)
    try:
        view = _view(intervals)
        ledger = cells(costs)
        _bind(view["analysis_contract"], ledger)
        return _join(view, ledger)
    except (LookupError, TypeError, AttributeError, OverflowError, RecursionError) as exc:
        raise ValueError("malformed paired cost projection") from exc
