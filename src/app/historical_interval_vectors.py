"""Reconcile the saved P6.11 vectors and eligibility after whole-report admission.

The caller binds the frozen contract. Use its ordered declarations and the
saved summaries without estimating any effect, dispersion or interval.
"""

from collections import Counter
from math import isfinite
from typing import Any

_Row = dict[str, Any]
_Values = list[float | None]
_FORGET = "signed_forgetting_a"
_RATIO = "retention_ratio_a"
_ZERO_BASE = {("schedule", 233, "pc_12_no_sleep"), ("parent", 373, "pc_13_off")}
_PRIMARY = ("final_mean_task_accuracy", _FORGET)
_METRICS = ("a_after_a", "a_after_b", "b_after_b", *_PRIMARY)
_SUMMARY = {
    "observations",
    "planned_seed_count",
    "observed_seed_count",
    "observed_mean",
    "observed_sample_standard_deviation",
    "observed_minimum",
    "observed_maximum",
    "mean",
    "standard_error",
    "marginal_interval",
    "simultaneous_interval",
    "interval_status",
}


def _check(ok: bool, field: str) -> None:
    if not ok:
        raise ValueError(f"historical confirmation {field} differs")


def _fields(row: _Row, expected: set[str]) -> None:
    _check(type(row) is dict and row.keys() == expected, "published fields")


def _count(value: Any, expected: int) -> None:
    _check(type(value) is int and value == expected, "count or seed")


def _number(value: Any) -> float:
    _check(type(value) in (int, float) and isfinite(value), "finite value")
    return value


def _bounds(interval: _Row, mean: float, level: float, count: int) -> tuple[float, float]:
    _fields(interval, {"lower", "upper", "confidence_level", "statement_count"})
    _count(interval["statement_count"], count)
    _check(_number(interval["confidence_level"]) == level, "confidence level")
    lower, upper = _number(interval["lower"]), _number(interval["upper"])
    _check(lower < mean < upper, "interval order")
    return lower, upper


def _eligibility(
    summary: _Row, values: list[float], policy: _Row, metric: str, simultaneous: bool
) -> None:
    planned = policy["sample_count"]
    _count(summary["planned_seed_count"], planned)
    _count(summary["observed_seed_count"], len(values))
    _check(len(values) in (planned - 1, planned), "observed coverage")
    observed = _number(summary["observed_mean"])
    low = _number(summary["observed_minimum"])
    high = _number(summary["observed_maximum"])
    _check(low == min(values) and high == max(values), "observed range")
    sd = _number(summary["observed_sample_standard_deviation"])
    _check(sd >= 0 and (sd != 0 or low == high), "sample dispersion")
    if len(values) < planned:
        _check(summary["mean"] is None and summary["standard_error"] is None, "partial summary")
        status = "incomplete_observations"
    else:
        _check(_number(summary["mean"]) == observed, "complete mean")
        error = _number(summary["standard_error"])
        _check(error >= 0 and (error == 0) == (sd == 0), "standard error")
        if metric == _RATIO:
            status = "descriptive_only"
        elif sd <= policy["zero_deviation_tolerance"]:
            status = "zero_observed_variance"
        else:
            status = "estimated"
    _check(summary["interval_status"] == status, "interval status")
    marginal = summary["marginal_interval"]
    joint = summary["simultaneous_interval"]
    if status != "estimated":
        _check(marginal is None and joint is None, "ineligible intervals")
        return
    level = policy["marginal_confidence_level"]
    lo, hi = _bounds(marginal, observed, level, 1)
    if simultaneous:
        outer_lo, outer_hi = _bounds(joint, observed, level, policy["primary_statement_count"])
        _check(outer_lo <= lo and hi <= outer_hi, "nested intervals")
        _check(outer_lo <= 0 <= outer_hi, "published zero coverage")
    else:
        _check(joint is None, "interval scope")


def _vector(
    metric_row: _Row,
    metric: str,
    seeds: list[int],
    policy: _Row,
    paired: bool,
    counts: Counter[str],
    statuses: Counter[str],
) -> _Values:
    _fields(metric_row, {"metric", "primary_endpoint", "preferred_direction", "units", "summary"})
    primary = metric in _PRIMARY
    _check(
        metric_row["metric"] == metric
        and metric_row["primary_endpoint"] is primary
        and metric_row["preferred_direction"] == ("lower" if metric == _FORGET else "higher")
        and metric_row["units"] == ("ratio" if metric == _RATIO else "accuracy_fraction"),
        "metric role",
    )
    summary = metric_row["summary"]
    _fields(summary, _SUMMARY)
    observations = summary["observations"]
    _check(type(observations) is list, "observation list")
    values: _Values = []
    for row, seed in zip(observations, seeds, strict=True):
        _fields(row, {"seed", "value", "reason"})
        _count(row["seed"], seed)
        value = row["value"]
        if value is None:
            _check(metric == _RATIO and row["reason"] == "zero_a_after_a", "missing observation")
            counts["null_seed_observations"] += 1
        else:
            _check(row["reason"] is None, "numeric reason")
            _number(value)
            if metric == _RATIO:
                _check(value >= 0, "retention")
            elif metric == _FORGET:
                _check(-2 <= value <= 2 if paired else -1 <= value <= 1, "forgetting")
            else:
                _check((-1 if paired else 0) <= value <= 1, "accuracy")
            counts["negative_seed_observations"] += int(value < 0)
        values.append(value)
    joint = paired and primary
    _eligibility(summary, [v for v in values if v is not None], policy, metric, joint)
    counts["paired_vectors" if paired else "arm_vectors"] += 1
    counts["metric_vectors"] += 1
    counts["seed_observations"] += len(values)
    statuses[summary["interval_status"]] += 1
    if joint:
        counts["primary_contrast_statements"] += 1
        counts["available_simultaneous_primary_intervals"] += int(
            summary["simultaneous_interval"] is not None
        )
    return values


def _family(
    family: _Row, declared: _Row, policy: _Row, counts: Counter[str], statuses: Counter[str]
) -> None:
    _fields(family, {"name", "arms", "contrasts"})
    _check(family["name"] == declared["name"], "family order")
    _check(type(family["arms"]) is list and type(family["contrasts"]) is list, "group lists")
    seeds = declared["seeds"]
    _check(
        type(seeds) is list
        and len(seeds) == len(set(seeds)) == policy["sample_count"]
        and all(type(seed) is int for seed in seeds),
        "family seed declaration",
    )
    arms: dict[str, dict[str, _Values]] = {}
    for arm, name in zip(family["arms"], declared["arms"], strict=True):
        _fields(arm, {"name", "metrics"})
        _check(
            arm["name"] == name and name not in arms and type(arm["metrics"]) is list, "arm order"
        )
        arms[name] = {
            metric: _vector(row, metric, seeds, policy, False, counts, statuses)
            for row, metric in zip(arm["metrics"], (*_METRICS, _RATIO), strict=True)
        }
        for seed, base, ratio in zip(
            seeds, arms[name]["a_after_a"], arms[name][_RATIO], strict=True
        ):
            _check((base == 0) == (ratio is None), "zero-denominator observation")
            _check(
                ((family["name"], seed, name) in _ZERO_BASE) == (ratio is None),
                "published retention null",
            )
    for pair, (left, right) in zip(family["contrasts"], declared["contrasts"], strict=True):
        _fields(pair, {"left", "right", "metrics"})
        _check(
            (pair["left"], pair["right"]) == (left, right) and type(pair["metrics"]) is list,
            "paired order",
        )
        for row, metric in zip(pair["metrics"], _METRICS, strict=True):
            values = _vector(row, metric, seeds, policy, True, counts, statuses)
            # Check direction against the two saved operands, never re-estimate a difference.
            for a, b, value in zip(arms[left][metric], arms[right][metric], values, strict=True):
                if a is None or b is None or value is None:
                    raise ValueError("incomplete published contrast")
                _check((a > b) == (value > 0) and (a < b) == (value < 0), "paired direction")


def validate_vectors(report: _Row) -> None:
    """Validate ordered arm and contrast facts against an admitted stored contract."""
    try:
        policy = report["analysis_contract"]
        _check(policy["primary_metrics"] == list(_PRIMARY), "primary metric order")
        _count(policy["sample_count"], 10)
        _count(policy["primary_statement_count"], 116)
        _check(
            _number(policy["marginal_confidence_level"]) == 0.95
            and _number(policy["zero_deviation_tolerance"]) == 1e-12,
            "historical interval policy",
        )
        counts: Counter[str] = Counter()
        statuses: Counter[str] = Counter()
        families = report["analysis"]["families"]
        _check(type(families) is list and bool(families), "families")
        for family, declared in zip(families, policy["families"], strict=True):
            _family(family, declared, policy, counts, statuses)
        coverage = report["coverage"]
        for name in (
            "arm_vectors",
            "paired_vectors",
            "metric_vectors",
            "seed_observations",
            "primary_contrast_statements",
            "null_seed_observations",
            "negative_seed_observations",
            "available_simultaneous_primary_intervals",
        ):
            _count(coverage[name], counts[name])
        expected = coverage["interval_status_counts"]
        _fields(expected, set(statuses))
        for status, count in statuses.items():
            _count(expected[status], count)
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("malformed historical confirmation vectors") from exc
