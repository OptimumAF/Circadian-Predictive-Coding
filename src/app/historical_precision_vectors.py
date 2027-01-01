"""Reconcile saved P6.7 vector pairs without estimating dispersion or forecasting."""

import json
import math
from typing import Any

_Row = dict[str, Any]
_METRICS = ("final_mean_task_accuracy", "signed_forgetting_a")
# Original development seeds, ordered pair count and published unresolved count.
_FAMILIES = {
    "gating": ([41, 43, 59], 1, 1),
    "replay": ([41, 43, 59], 3, 1),
    "sleep": ([67, 71, 73], 3, 4),
    "schedule": ([79, 83, 89], 9, 10),
    "combined": ([263, 269, 271], 22, 6),
    "parent": ([347, 349, 353], 20, 4),
}
_TOLERANCE = 1e-12


def _same(actual: Any, expected: Any) -> None:
    # Distinguish nested booleans, rounded values and signed zeros.
    if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(
        expected, sort_keys=True, allow_nan=False
    ):
        raise ValueError("historical precision records differ")


def _number(value: Any) -> float:
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("invalid precision measurement")
    return value


def _summary(summary: _Row, seeds: list[int], bound: int) -> bool:
    values = []
    for row, seed in zip(summary["observations"], seeds, strict=True):
        value = _number(row["value"])
        if type(row["seed"]) is not int or row["seed"] != seed or row["reason"] is not None:
            raise ValueError("incomplete or out-of-order pilot observations")
        if not -bound <= value <= bound:
            raise ValueError("pilot difference outside original metric range")
        values.append(value)
    deviation = _number(summary["observed_sample_standard_deviation"])
    _same([summary["planned_seed_count"], summary["observed_seed_count"]], [3, 3])
    if (
        summary["interval_status"] != "descriptive_only"
        or summary["marginal_interval"] is not None
        or summary["simultaneous_interval"] is not None
        or _number(summary["observed_minimum"]) != min(values)
        or _number(summary["observed_maximum"]) != max(values)
        or _number(summary["mean"]) != _number(summary["observed_mean"])
        or _number(summary["standard_error"]) < 0
        or deviation < 0
    ):
        raise ValueError("invalid descriptive pilot summary")
    return deviation <= _TOLERANCE


def _precision(row: _Row, precision: _Row, seeds: list[int], metric: str) -> bool:
    projection = row["projection"]
    _same(precision["pilot"], projection)
    bound = 1 if metric == _METRICS[0] else 2
    spec = precision["spec"]
    _same(
        [
            spec["statement_count"],
            spec["candidate_seed_count"],
            projection["confirmation_seed_count"],
        ],
        [116, 10, 10],
    )
    if (
        spec["target_half_width"] != 0.05
        or spec["mean_family_alpha"] != 0.05
        or spec["pilot_variance_family_alpha"] != 0.05
        or _number(spec["lower_bound"]) != -bound
        or _number(spec["upper_bound"]) != bound
        or spec["simultaneous_critical"] != 5.403490569214909
        or spec["zero_deviation_tolerance"] != _TOLERANCE
        or projection["zero_deviation_tolerance"] != _TOLERANCE
    ):
        raise ValueError("changed historical precision specification")
    if (
        _number(precision["pilot_variance_lower_quantile"]) <= 0
        or _number(precision["bounded_mean_half_width"]) <= 0.05
        or type(precision["bounded_mean_required_seeds"]) is not int
        or precision["bounded_mean_required_seeds"] <= 10
        or precision["bounded_mean_target_met"] is not False
    ):
        raise ValueError("inconsistent bounded feasibility record")

    unresolved = _summary(projection["pilot_summary"], seeds, bound)
    widths = (
        projection["projected_standard_error"],
        row["projected_marginal_half_width"],
        row["projected_simultaneous_half_width"],
        precision["conditional_normal_sd_upper"],
        precision["conditional_normal_half_width"],
    )
    count = precision["minimum_seeds_at_fixed_critical"]
    met = precision["conditional_normal_target_met"]
    if unresolved:
        if projection["status"] != "zero_observed_variance" or any(
            value is not None for value in (*widths, count, met)
        ):
            raise ValueError("unresolved pilot must retain null forecasts")
    elif (
        projection["status"] != "conditional_projection"
        or any(_number(value) <= 0 for value in widths)
        or widths[-1] <= 0.05
        or type(count) is not int
        or count <= 10
        or met is not False
    ):
        raise ValueError("inconsistent conditional sensitivity record")
    return unresolved


def _provenance(family: str, seeds: list[int], pair_index: int) -> list[_Row]:
    stored = family not in ("gating", "replay")
    return [
        {
            "seed": seed,
            "origin": "original_stored_contrast"
            if stored
            else "projection_of_original_cells_and_prospective_pair",
            "result_pointer": f"/scored_seeds/{index}/contrasts/{pair_index}" if stored else None,
        }
        for index, seed in enumerate(seeds)
    ]


def _validate(pilot: _Row, feasibility: _Row) -> None:
    families = pilot["original_manifest"]["families"]
    vectors, plans = pilot["vectors"], feasibility["vectors"]
    if len(vectors) != 116 or len(plans) != 116:
        raise ValueError("incomplete primary vector coverage")
    index = 0
    for name, family in zip(_FAMILIES, families, strict=True):
        seeds, pair_count, unresolved = _FAMILIES[name]
        contrasts = family["contrasts"]
        _same(family["development_seeds"], seeds)
        if family["name"] != name or len(contrasts) != pair_count:
            raise ValueError("pilot family order or contrast count differs")
        seen = set()
        missing = 0
        for pair_index, pair in enumerate(contrasts):
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("invalid contrast shape")
            left, right = pair
            if (
                not all(isinstance(label, str) and label for label in (left, right))
                or left == right
                or (left, right) in seen
            ):
                raise ValueError("invalid or duplicate pilot contrast")
            seen.add((left, right))
            provenance = _provenance(name, seeds, pair_index)
            for metric in _METRICS:
                field = (
                    "signed_forgetting" if name == "gating" and metric == _METRICS[1] else metric
                )
                for row in (vectors[index], plans[index]):
                    if (
                        row["family"] != name
                        or row["left"] != left
                        or row["right"] != right
                        or row["primary_metric"] != metric
                        or row["original_metric_field"] != field
                    ):
                        raise ValueError("pilot contrast direction, order or metric differs")
                    _same(row["original_pair_provenance"], provenance)
                missing += _precision(vectors[index], plans[index]["precision"], seeds, metric)
                index += 1
        if missing != unresolved:
            raise ValueError("published unresolved count differs")


def validate_vectors(pilot: _Row, feasibility: _Row) -> None:
    """Check all ordered observations and forecast availability after whole-file binding."""
    try:
        _validate(pilot, feasibility)
    except (KeyError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError("malformed precision vector") from exc
