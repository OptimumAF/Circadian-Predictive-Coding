"""Check the compact P6.11 cost vector without following any of its links."""

from __future__ import annotations

from hashlib import sha256
from typing import Any

from src.app.historical_cost_cells import project_cells
from src.app.historical_factor_work import _canonical, _decode
from src.app.historical_matrix_rows import FAMILIES
from src.app.historical_resources import _DECLARATIONS as _INVENTORY
from src.app.historical_resources import _TOTALS as TOTALS

_Row = dict[str, Any]
# The compact vector and the resource inventory reference the same b1 projection.
PIN = (1_608_771, "865112555b1323aeb873521053e51cc163b142ca82a6aa4a4d72aa08b01a3383")
_INPUTS = _INVENTORY["input_identities"]
DECLARATIONS: _Row = {
    "schema_id": "p611_confirmation_report_costs_v1",
    "training_result": {
        "sha256": "3d85c60627de63769d0f0fc0bf5ec781c77d50468673dab466d8bbe28089e547",
        "byte_count": 134554378,
    },
    "complete_context_files": [
        {
            "path": f"artifacts/runs/p611-confirmation-costs{suffix}.json",
            "identity": _INPUTS["cost_inspection"],
        }
        for suffix in ("", "-repeat")
    ],
    "full_projection_identity": _INPUTS["complete_cost_projection"],
    "base_source_map_sha256": "adc4da3da4a96bd6a9b941137862d34efcccce8751713c916f60fc328b01410f",
    "validation_scope": "bound_original_cost_values_and_complete_context_references_only_not_file_proof",
    "cost_interpretation": {
        "optimizer_updates": "wake_plus_applied_plus_rejected_executed_replay",
        "raw_method_facts": "original_fields_preserved_without_cross_family_unit_conversion",
        "checkpoint_capacity": "initial_after_a_after_b_actual_width_and_parameter_count",
        "shared_retained_storage": "seed_group_array_bytes_before_copies_not_per_arm_rss",
        "wall_and_rss": "whole_run_observations_only_no_invented_per_arm_allocation",
        "deterministic_repeat": "reproducibility_check_not_an_additional_seed_replication",
    },
}
_UPDATES = (
    "wake_updates",
    "applied_replay_updates",
    "rejected_executed_replay_updates",
    "executed_optimizer_updates",
)


def _same(left: object, right: object) -> None:
    if _canonical(left) != _canonical(right):
        raise ValueError("historical cost declaration differs")


def _check_work(work: _Row, rows: list[_Row], contexts: list[_Row]) -> None:
    if work.keys() != {"by_seed", "totals", "maximum_transient_width"}:
        raise ValueError("unexpected work fields")
    _same(work["totals"], TOTALS)
    _same(work["maximum_transient_width"], 14)
    by_seed = work["by_seed"]
    if type(by_seed) is not list:
        raise ValueError("expected ordered seed work")
    start = 0
    counts = {*TOTALS, "maximum_transient_width"}
    for index, (item, context) in enumerate(zip(by_seed, contexts, strict=True)):
        if item.keys() != counts | {"family", "seed"} or any(
            type(item[key]) is not int or item[key] < 0 for key in counts
        ):
            raise ValueError("invalid seed work")
        name, seed = context["family"], context["seed"]
        arms = FAMILIES[name][1]
        _same([item["family"], item["seed"], item["cells"]], [name, seed, len(arms)])
        group = rows[start : start + len(arms)]
        for cell, (row, arm) in enumerate(zip(group, arms, strict=True), start):
            _same(
                [row[k] for k in ("cell_index", "context_index", "family", "seed", "arm")],
                [cell, index, name, seed, arm],
            )
            for stage in ("initial", "after_a", "after_b"):
                if row[f"width_{stage}"] > item["maximum_transient_width"]:
                    raise ValueError("checkpoint exceeds recorded peak")
        for key in _UPDATES:
            _same(item[key], sum(row[key] for row in group))
        # Guards use two passes over 24 A or 12 B examples. Sleep is A only.
        attempts = item["guarded_attempts"]
        examples = item["guard_examples"]
        if (
            item["guard_evaluations"] != 2 * attempts
            or not 24 * attempts <= examples <= 48 * attempts
            or examples % 24
            or (name == "sleep" and examples != 48 * attempts)
        ):
            raise ValueError("inconsistent guard work")
        start += len(arms)
    _same(start, len(rows))
    _same({key: sum(item[key] for item in by_seed) for key in TOTALS}, TOTALS)
    _same(max(item["maximum_transient_width"] for item in by_seed), work["maximum_transient_width"])


def build_rows(raw: bytes) -> list[_Row]:
    """Bind exact original bytes, context order and work before exposing public rows."""
    size, digest = PIN
    if type(raw) is not bytes or len(raw) != size or sha256(raw).hexdigest() != digest:
        raise ValueError("historical cost input byte pin differs")
    try:
        value = _decode(raw)
        payload = {"cells", "context_references", "work"}
        _same({key: item for key, item in value.items() if key not in payload}, DECLARATIONS)
        order = ((name, seed) for name, (seeds, _) in FAMILIES.items() for seed in seeds)
        contexts = [
            {
                "family": name,
                "seed": seed,
                "json_pointer": f"/cost_references/projection/seed_contexts/{index}",
            }
            for index, (name, seed) in enumerate(order)
        ]
        _same(value["context_references"], contexts)
        if type(value["cells"]) is not list or len(value["cells"]) != TOTALS["cells"]:
            raise ValueError("incomplete cost input")
        rows = project_cells(value)
        _check_work(value["work"], rows, contexts)
        return rows
    except (ValueError, LookupError, TypeError, AttributeError, RecursionError, OverflowError):
        raise ValueError("invalid historical cost input") from None
