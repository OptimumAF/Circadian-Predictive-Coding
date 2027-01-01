"""Project the two byte-admitted P6.12b1 historical ledgers' common body in memory."""

from __future__ import annotations

from hashlib import sha256
import json
from typing import Any

from src.app.historical_development_costs import audit_costs
from src.app.historical_development_rows import validate_rows

_Row = dict[str, Any]
_FAMILIES = ["gating", "replay", "sleep", "schedule", "combined", "parent"]

# Fixed declarations from the accepted ledger schema. In particular, the scope flags
# describe the saved record and grant no new access to any prospective roles.
_COVERAGE = {
    "families": 6,
    "development_bundles": 12,
    "preflight_bundles": 8,
    "complete_bundle_files": 60,
    "cells": 168,
    "ordered_seed_pairs": 174,
    "original_stored_pairs": 162,
    "projected_pairs": 12,
    "family_seed_instances": 18,
    "distinct_source_seeds": 15,
}
_INTERPRETATION = {
    "evaluation_role": "original_outer_selection_development_not_independent_final_confirmation",
    "selection": "fixed_settings_all_arms_retained_no_score_based_candidate_selection_in_these_pilots",
    "metric_name": "final_mean_task_accuracy_describes_the_two_task_endpoint_not_the_data_role",
    "pairs": "original_left_minus_right_accuracy_fractions_no_new_metric_interval_or_hypothesis_vote",
    "replication": "three_original_seeds_per_family_gating_and_replay_share_sources_no_pooling_repeat_adds_no_replications",
    "history_scope": "six_complete_fixed_pilots_bound_by_original_confirmation_manifest_not_all_historical_tuning_campaigns",
}
_VALIDATION = {
    "unchanged_development_bundle_validations": 12,
    "unchanged_preflight_result_validations": 8,
    "complete_bundle_files": 60,
    "current_before_and_after_byte_source_bindings": True,
    "new_training_scoring_or_final_access": False,
    "fresh_confirmation_reader_authority": False,
}
_DECLARATIONS = {
    "schema_id": "p612_complete_fixed_development_ledger_v1",
    "validation_scope": "pure_complete_stored_development_declarations_only",
    "fresh_confirmation_reader_authority": False,
    "new_training_scoring_or_final_access": False,
    "original_p612_acceptance_complete": False,
}
_INPUT_KEYS = {
    "schema_id",
    "input_catalog",
    "original_scope",
    "scope_files",
    "source_sha256",
    "source_map_sha256",
    "development_bundles",
    "preflight_bundles",
    "validation_facts",
}


def _check_fields(actual: _Row, expected: _Row, label: str) -> None:
    # JSON counters and authority flags must not substitute for one another.
    if (
        type(actual) is not dict
        or actual.keys() != expected.keys()
        or any(
            type(actual[key]) is not type(value) or actual[key] != value
            for key, value in expected.items()
        )
    ):
        raise ValueError(f"historical development {label} differs")


def build_view(ledger: dict[str, Any]) -> dict[str, Any]:
    """Project admitted rows and process costs, omitting all raw bundle bodies."""
    if type(ledger) is not dict or ledger.keys() != _DECLARATIONS.keys() | {
        "original_inputs",
        "coverage",
        "interpretation",
        "cells",
        "paired_differences",
    }:
        raise ValueError("expected the complete historical development ledger")
    _check_fields({key: ledger[key] for key in _DECLARATIONS}, _DECLARATIONS, "role boundary")
    _check_fields(ledger["coverage"], _COVERAGE, "coverage")
    _check_fields(ledger["interpretation"], _INTERPRETATION, "interpretation")
    inputs = ledger["original_inputs"]
    if (
        type(inputs) is not dict
        or inputs.keys() != _INPUT_KEYS
        or inputs["schema_id"] != "p612_complete_current_development_inputs_v1"
    ):
        raise ValueError("expected the historical development input declaration")
    _check_fields(inputs["validation_facts"], _VALIDATION, "input validation scope")
    # Bind the source branches before any row projection. Readback can check exact
    # ordering and numeric types without decoding the large historical ledger again.
    branches = {
        key: sha256(
            json.dumps(ledger[key], sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
        ).hexdigest()
        for key in ("cells", "paired_differences", "coverage", "interpretation")
    }
    cells = ledger["cells"]
    pairs = ledger["paired_differences"]
    try:
        families = inputs["original_scope"]["manifest"]["families"]
        if (
            type(families) is not list
            or [family["name"] for family in families] != _FAMILIES
            or type(cells) is not list
            or len(cells) != _COVERAGE["cells"]
            or type(pairs) is not list
            or len(pairs) != _COVERAGE["ordered_seed_pairs"]
        ):
            raise ValueError("historical development order or row counts differ")
        validate_rows(cells, pairs, families)
        costs = audit_costs(inputs)
    except (AttributeError, IndexError, KeyError, OverflowError, TypeError) as exc:
        raise ValueError("malformed historical development ledger") from exc
    if type(costs) is not list or len(costs) != 20:
        raise ValueError("expected both worker audits for every historical stage")
    return {
        "schema_id": "p612_historical_development_ledger_view_v1",
        "cells": cells,
        "paired_differences": pairs,
        "coverage": ledger["coverage"],
        "interpretation": ledger["interpretation"],
        "costs": costs,
        "scope": {
            "source_branch_sha256": branches,
            "source_schema_id": ledger["schema_id"],
            "validation_scope": ledger["validation_scope"],
            "fresh_confirmation_reader_authority": False,
            "new_training_scoring_or_final_access": False,
            "original_p612_acceptance_complete": False,
            "historical_only": True,
            "independent_confirmation": False,
            "repeat_adds_replications": False,
            "intervals_reported": False,
        },
    }
