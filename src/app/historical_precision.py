"""Project the accepted P6.7 reports without invoking any scientific producer."""

from __future__ import annotations

from hashlib import sha256
import json
import re
from typing import Any

from src.app.historical_precision_vectors import validate_vectors

_Row = dict[str, Any]
_PILOT_NAME = "p67-pilot-variability.result.json"
_FEASIBILITY_NAME = "p67-precision-feasibility.result.json"
PINS = {
    "p67-pilot-variability.result.json": (
        317173,
        "c223c8f245804d71f15f708bca0a138c217ef11047dc314ad4a7584007d1ba03",
    ),
    "p67-pilot-variability-repeat.result.json": (
        317173,
        "c223c8f245804d71f15f708bca0a138c217ef11047dc314ad4a7584007d1ba03",
    ),
    "p67-precision-feasibility.result.json": (
        319140,
        "b10c760c54fb2d333715dc505ccfe4f44501766ede6c6ab4f1e2b6c73c2642fe",
    ),
    "p67-precision-feasibility-repeat.result.json": (
        319140,
        "b10c760c54fb2d333715dc505ccfe4f44501766ede6c6ab4f1e2b6c73c2642fe",
    ),
}
# Complete development ledger identity independently accepted for #1027.
_LEDGER: _Row = {
    "byte_count": 43_831_409,
    "sha256": "1e58fc0d835af4b01558524eb6fcdf6c713a5ed830fbbcedef3bda8937172f87",
}
_TRAIN_MANIFEST_SHA256 = "8d1ed66b33bbc1bf298cc60604c3741afa22bb4b7e0f6636efe166a52672951b"

# Historical declarations only. Distinguish the original scoring contract from
# the separate development role that supplied the retrospective observations.
_MANIFEST = {
    "protocol_id": "continual_mechanism_confirmation_scope_v1",
    "metric_contract_id": "phase6_two_task_accuracy_v1",
    "role_counts": [72, 24, 24, 36, 12, 12],
    "max_optimizer_updates": 16000,
    "wall_limit_seconds": 600,
    "max_process_rss_bytes": 536_870_912,
    "rss_interval_seconds": 0.005,
    "score_role": "independent_confirmation_final_test",
    "global_train_gate_required": True,
    "uncertainty_contract_required_before_scoring": True,
}
_ANALYSIS = {
    "contract_id": "continual_confirmation_seed_analysis_v1",
    "train_manifest_sha256": _TRAIN_MANIFEST_SHA256,
    "train_result_sha256": "3d85c60627de63769d0f0fc0bf5ec781c77d50468673dab466d8bbe28089e547",
    "metric_contract_id": "phase6_two_task_accuracy_v1",
    "score_role": "independent_confirmation_final_test",
    "primary_metrics": ["final_mean_task_accuracy", "signed_forgetting_a"],
    "secondary_metrics": ["a_after_a", "a_after_b", "b_after_b", "retention_ratio_a"],
    "sample_count": 10,
    "primary_statement_count": 116,
    "family_alpha": 0.05,
    "marginal_confidence_level": 0.95,
    "marginal_critical": 2.2621571627982053,
    "simultaneous_critical": 5.403490569214909,
    "zero_deviation_tolerance": 1e-12,
    "interval_method": "student_t_df9_bonferroni_116_model_based",
    "comparison_sign": "left_minus_right",
    "missing_policy": "retain_nulls_no_full_planned_mean_or_interval",
    "constant_policy": "retain_raw_sd_no_interval_at_declared_numeric_tolerance",
    "retention_policy": "descriptive_only_null_zero_denominator",
    "shared_seed_policy": "within_family_only_no_pooling_or_repeat_replications",
    "interval_assumptions": [
        "independent_source_seed_replications",
        "approximately_normal_seed_outcomes_or_differences",
        "complete_ten_seed_vector_with_nonzero_observed_dispersion",
    ],
}
_PRECISION = {
    "contract_id": "mechanism_confirmation_precision_feasibility_v1",
    "target_half_width": 0.05,
    "mean_family_alpha": 0.05,
    "pilot_variance_family_alpha": 0.05,
    "statement_count": 116,
    "pilot_seed_count": 3,
    "candidate_seed_count": 10,
    "mean_accuracy_difference_range": [-1.0, 1.0],
    "forgetting_difference_range": [-2.0, 2.0],
    "objective_rationale": "five_percentage_points_one_decision_in_twenty_two_original40_example_task_counts_same_objective_for_all_primary_pairs_independent_of_confirmation_outcomes",
    "count_policy": "candidate_ten_within_original_hard_budget_no_seed_selection_or_favorable_stopping",
    "normal_sensitivity_assumptions": [
        "exactly_normal_independent_three_seed_pilot_differences",
        "future_final_role_dispersion_equals_development_pilot_dispersion",
        "pilot_variance_and_future_mean_levels_separate_not_joint95_coverage",
        "fixed_original_df9_critical_scaling_only_not_new_historical_intervals",
    ],
    "bounded_mean_assumptions": [
        "independent_bounded_source_seed_replications_with_declared_pair_ranges",
        "simultaneous_future_mean_bound_uses_union_over_all116_no_cross_contrast_independence_required",
        "conservative_sufficient_count_not_a_necessary_count_or_optimal_method",
    ],
}
_COVERAGE = {
    "families": 6,
    "cells": 168,
    "original_seed_pairs": 174,
    "named_pairs": 58,
    "primary_vectors": 116,
    "pilot_observations": 348,
    "family_pilot_seed_instances": 18,
    "distinct_pilot_source_seeds": 15,
}
_INTERPRETATION = {
    "pilot_role": "original_outer_selection_development_not_independent_final_confirmation",
    "forecast": "pilot_SD_divided_by_sqrt_original_ten_count_conditional_on_equal_future_dispersion",
    "half_widths": "original_df9_116_statement_critical_scaling_not_measured_intervals_or_power",
    "limitations": "three_seed_variance_is_weak_role_dispersion_may_differ_constants_do_not_prove_precision",
    "replication": "within_family_only_no_pooling_shared_sources_or_repeat_replications",
    "decision": "no_precision_target_sample_count_decision_or_winner_original_justification_missing",
}
_BUDGET: _Row = {
    "families": [
        {"name": name, "cells_per_replication": arms, "maximum_updates_per_replication": updates}
        for name, arms, updates in (
            ("gating", 3, 72),
            ("replay", 8, 228),
            ("sleep", 9, 216),
            ("schedule", 11, 338),
            ("combined", 17, 516),
            ("parent", 8, 192),
        )
    ],
    "maximum_optimizer_updates": 16000,
    "maximum_complete_replications_per_family": 10,
    "candidate_replications_per_family": 10,
    "candidate_maximum_optimizer_updates": 15620,
    "wall_limit_seconds": 600,
    "max_process_rss_bytes": 536_870_912,
    "rss_interval_seconds": 0.005,
    "resource_status": "prospective_ceiling_not_new_time_or_memory_fit_measurement",
}

_FEASIBILITY_DECISION = "model_sensitivity_and_conservative_bounded_feasibility_only_not_necessary_counts_measured_intervals_power_or_prospective_execution_authority"


def _unique(pairs: list[tuple[str, Any]]) -> _Row:
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate historical precision field")
    return row


def _canonical(value: object) -> bytes:
    # Match the original compact declaration digest and preserve numeric JSON types.
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _decode(body: bytes) -> _Row:
    value = json.loads(body.decode("utf-8"), object_pairs_hook=_unique)
    if type(value) is not dict:
        raise ValueError("expected a historical precision object")
    _canonical(value)  # Also reject nonfinite literals and exponent overflow.
    return value


def _check(row: _Row, expected: _Row, section: str) -> None:
    if _canonical(row) != _canonical(expected):
        raise ValueError(f"historical precision {section} differs")


def _bindings(pilot: _Row) -> None:
    manifest = pilot["original_manifest"]
    analysis = pilot["original_analysis_contract"]
    if sha256(_canonical(manifest)).hexdigest() != _TRAIN_MANIFEST_SHA256:
        raise ValueError("historical confirmation manifest differs")
    families = manifest["families"]
    _check(manifest, {**_MANIFEST, "families": families}, "manifest")
    analysis_families = []
    for family, budget in zip(families, _BUDGET["families"], strict=True):
        arms = family["arms"]
        seeds = family["seeds"]
        pilot_seeds = family["development_seeds"]
        if (
            family["name"] != budget["name"]
            or type(arms) is not list
            or len(arms) != budget["cells_per_replication"]
            or any(type(arm) is not str or not arm for arm in arms)
            or len(set(arms)) != len(arms)
            or type(seeds) is not list
            or type(pilot_seeds) is not list
            or any(type(seed) is not int for seed in seeds + pilot_seeds)
            or len(seeds) != 10
            or len(set(seeds)) != 10
            or len(pilot_seeds) != 3
            or len(set(pilot_seeds)) != 3
            or set(seeds).intersection(pilot_seeds)
            or type(family["maximum_optimizer_updates"]) is not int
            or family["maximum_optimizer_updates"] != budget["maximum_updates_per_replication"] * 10
            or _canonical(family["expected_final_counts"]) != _canonical([40, 40])
        ):
            raise ValueError("original family work or replication roles differ")
        for left, right in family["contrasts"]:
            if left == right or left not in arms or right not in arms:
                raise ValueError("historical comparison refers to an invalid arm")
        analysis_families.append(
            {
                "name": family["name"],
                "arms": arms,
                "seeds": seeds,
                "contrasts": family["contrasts"],
                "final_counts": family["expected_final_counts"],
            }
        )
    _check(
        analysis,
        {
            **_ANALYSIS,
            "train_manifest_sha256": _TRAIN_MANIFEST_SHA256,
            "families": analysis_families,
        },
        "analysis role and methods",
    )
    bindings = pilot["input_bindings"]
    inputs = bindings["complete_development_inputs"]
    if (
        inputs.keys() != {"byte_count", "sha256"}
        or type(inputs["byte_count"]) is not int
        or not 0 < inputs["byte_count"] < _LEDGER["byte_count"]
        or not re.fullmatch("[a-f0-9]{64}", inputs["sha256"])
    ):
        raise ValueError("invalid historical development input identity")
    _check(
        bindings,
        {
            "complete_development_inputs": inputs,
            "complete_development_ledger": _LEDGER,
            "analysis_contract_sha256": sha256(_canonical(analysis)).hexdigest(),
        },
        "ledger bindings",
    )


def _declarations(pilot: _Row, feasibility: _Row) -> None:
    _bindings(pilot)
    size, digest = PINS[_PILOT_NAME]
    for record in pilot, feasibility:
        if type(record["vectors"]) is not list or len(record["vectors"]) != 116:
            raise ValueError("incomplete precision report statements")
    _check(
        pilot,
        {
            "schema_id": "p67_complete_retrospective_pilot_variability_v1",
            "input_bindings": pilot["input_bindings"],
            "original_manifest": pilot["original_manifest"],
            "original_analysis_contract": pilot["original_analysis_contract"],
            "vectors": pilot["vectors"],
            "coverage": _COVERAGE,
            "evidence_timing": "retrospective_after_original_confirmation",
            "prospective_sample_size_justification": False,
            "original_p67_acceptance_complete": False,
            "new_training_scoring_or_final_access": False,
            "interpretation": _INTERPRETATION,
        },
        "retrospective scope",
    )
    _check(
        feasibility,
        {
            "schema_id": "p67_complete_prospective_precision_feasibility_v1",
            "contract": _PRECISION,
            "complete_original_pilot_identity": {"byte_count": size, "sha256": digest},
            "original_input_bindings": pilot["input_bindings"],
            "coverage": _COVERAGE,
            "vectors": feasibility["vectors"],
            "work_budget": _BUDGET,
            "precision_objective_supported_by_all_bounds": False,
            "conditional_normal_sensitivity_target_met_count": 0,
            "conditional_normal_sensitivity_unresolved_count": 26,
            "interpretation": _FEASIBILITY_DECISION,
            "new_confirmation_authorized": False,
            "untouched_role_seed_binding_complete": False,
            "original_p67_acceptance_complete": False,
        },
        "fixed work and feasibility decision",
    )
    validate_vectors(pilot, feasibility)


def build_view(bodies: dict[str, bytes]) -> dict[str, Any]:
    """Admit all four pinned reports before interpreting either historical role."""
    if type(bodies) is not dict or bodies.keys() != PINS.keys():
        raise ValueError("expected both historical precision pairs")
    for name, (size, digest) in PINS.items():
        raw = bodies[name]
        if type(raw) is not bytes or len(raw) != size or sha256(raw).hexdigest() != digest:
            raise ValueError("historical precision byte pin differs")
    for name in (_PILOT_NAME, _FEASIBILITY_NAME):
        if bodies[name] != bodies[name.replace(".result.", "-repeat.result.")]:
            raise ValueError("historical precision repeat differs")
    try:
        pilot = _decode(bodies[_PILOT_NAME])
        feasibility = _decode(bodies[_FEASIBILITY_NAME])
        _declarations(pilot, feasibility)
    except (AttributeError, IndexError, KeyError, OverflowError, RecursionError, TypeError) as exc:
        raise ValueError("malformed historical precision declaration") from exc
    return {
        "pilot": pilot,
        "feasibility": feasibility,
        "pins": {name: {"bytes": size, "sha256": digest} for name, (size, digest) in PINS.items()},
        "scope": {
            "schema_id": "p67_historical_precision_view_v1",
            "historical_only": True,
            "new_confirmation_authorized": False,
            "repeat_adds_replications": False,
            "original_p67_acceptance_complete": False,
        },
    }
