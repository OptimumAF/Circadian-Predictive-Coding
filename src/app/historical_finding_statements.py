"""Bind the historical H1–H4 crosswalk to the already admitted P6.11 report."""

from __future__ import annotations

from collections import Counter
import math
from typing import Any

from src.app.historical_factor_work import _canonical

_Row = dict[str, Any]
# Within each family, follow the original contract stored in the admitted report.
_PAIRS = {"gating": 1, "replay": 3, "sleep": 3, "schedule": 9, "combined": 22, "parent": 20}
_METRICS = (
    "a_after_a",
    "a_after_b",
    "b_after_b",
    "final_mean_task_accuracy",
    "signed_forgetting_a",
)
_CLASSIFICATIONS = (
    "unresolved_zero_included",
    "interval_ineligible",
    "directional_left_favorable",
    "directional_left_unfavorable",
)
_MEMBERSHIP = {
    "gating": ["H1"],
    "replay": ["H3"],
    "schedule": ["H4"],
    "combined": ["H1", "H2", "H3", "H4"],
    "parent": ["H2"],
}
_SLEEP = {"structure_only": ["H2"], "homeostasis_only": ["H3"], "gating_reset": ["H1", "H3"]}
_SUMMARY_NUMBERS = {
    "observed_mean",
    "observed_sample_standard_deviation",
    "observed_minimum",
    "observed_maximum",
    "mean",
    "standard_error",
}
_SUMMARY = _SUMMARY_NUMBERS | {
    "observations",
    "planned_seed_count",
    "observed_seed_count",
    "marginal_interval",
    "simultaneous_interval",
    "interval_status",
}


def _require(ok: bool, label: str) -> None:
    if not ok:
        raise ValueError(f"historical findings {label} differs")


def _same(actual: object, expected: object, label: str) -> None:
    # Preserve integer vs boolean, exact float representations and signed zero.
    _require(_canonical(actual) == _canonical(expected), label)


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _interval(row: _Row, count: int) -> None:
    _require(
        row.keys() == {"lower", "upper", "confidence_level", "statement_count"}
        and type(row["statement_count"]) is int
        and row["statement_count"] == count
        and row["confidence_level"] == 0.95
        and _number(row["lower"])
        and _number(row["upper"])
        and row["lower"] <= row["upper"],
        "saved confidence bounds",
    )


def _stored_metric(row: _Row, name: str, seeds: list[int], primary: bool) -> None:
    """Keep public summaries closed to the original scalar fields."""
    _require(
        row.keys() == {"metric", "primary_endpoint", "preferred_direction", "units", "summary"}
        and row["primary_endpoint"] is primary
        and row["metric"] == name
        and row["preferred_direction"] == ("lower" if name == "signed_forgetting_a" else "higher")
        and row["units"] == "accuracy_fraction",
        "endpoint identity",
    )
    summary = row["summary"]
    _require(
        summary.keys() == _SUMMARY
        and type(summary["planned_seed_count"]) is int
        and summary["planned_seed_count"] == 10
        and type(summary["observed_seed_count"]) is int
        and summary["observed_seed_count"] == 10
        and all(_number(summary[key]) for key in _SUMMARY_NUMBERS)
        and type(summary["observations"]) is list,
        "saved summary",
    )
    for observation, seed in zip(summary["observations"], seeds, strict=True):
        _require(
            observation.keys() == {"seed", "value", "reason"}
            and type(observation["seed"]) is int
            and observation["seed"] == seed
            and _number(observation["value"])
            and observation["reason"] is None,
            "saved observation link",
        )
    marginal = summary["marginal_interval"]
    joint = summary["simultaneous_interval"]
    if summary["interval_status"] == "zero_observed_variance":
        _require(marginal is None and joint is None, "ineligible interval")
    else:
        _require(summary["interval_status"] == "estimated", "saved status")
        _interval(marginal, 1)
        if primary:
            _interval(joint, 116)
            # The two published reports have no directional primary classification.
            _require(joint["lower"] <= 0 <= joint["upper"], "declared zero inclusion")
        else:
            _require(joint is None, "secondary interval scope")


def _link(row: _Row, pair: _Row, name: str, family_index: int, pair_index: int, slot: int) -> None:
    metric = pair["metrics"][slot]
    left, right = pair["left"], pair["right"]
    links = _SLEEP[left] if name == "sleep" else _MEMBERSHIP[name]
    interval = metric["summary"]["simultaneous_interval"]
    _same(
        row,
        {
            "statement_id": "/".join((name, left, right, metric["metric"])),
            "family": name,
            "left": left,
            "right": right,
            "metric": metric["metric"],
            "preferred_direction": metric["preferred_direction"],
            "units": metric["units"],
            "summary": metric["summary"],
            "classification": "interval_ineligible"
            if interval is None
            else "unresolved_zero_included",
            "hypothesis_context": links,
            "attribution_scope": "full_system_or_control_context_not_isolated_mechanism"
            if name == "combined"
            else "declared_family_contrast_only",
            "secondary_endpoint_summaries": pair["metrics"][:3],
            "source_pointer": f"/analysis/families/{family_index}/contrasts/{pair_index}/metrics/{slot}",
        },
        "ordered statement, secondary metrics or interpretation",
    )


def _counts(rows: list[_Row]) -> _Row:
    stored = Counter(row["classification"] for row in rows)
    return {label: stored[label] for label in _CLASSIFICATIONS}


def _links(findings: _Row) -> None:
    report = findings["original_report"]
    statements = findings["primary_statements"]
    _require(type(statements) is list and len(statements) == 116, "statement coverage")
    records = iter(statements)
    planned = report["analysis_contract"]["families"]
    saved = report["analysis"]["families"]
    for family_index, (name, policy, family) in enumerate(zip(_PAIRS, planned, saved, strict=True)):
        seeds = policy["seeds"]
        declarations = policy["contrasts"]
        _require(
            family["name"] == policy["name"] == name
            and type(seeds) is list
            and len(seeds) == 10
            and all(type(seed) is int for seed in seeds)
            and len(set(seeds)) == 10
            and type(declarations) is list
            and len(declarations) == _PAIRS[name]
            and type(family["contrasts"]) is list,
            "family declaration",
        )
        seen = set()
        for pair_index, (arms, pair) in enumerate(
            zip(declarations, family["contrasts"], strict=True)
        ):
            left, right = pair["left"], pair["right"]
            _require(
                arms == [left, right]
                and type(left) is str
                and type(right) is str
                and bool(left)
                and bool(right)
                and left != right
                and (left, right) not in seen
                and type(pair["metrics"]) is list,
                "contrast direction or order",
            )
            seen.add((left, right))
            for slot, (key, metric) in enumerate(zip(_METRICS, pair["metrics"], strict=True)):
                _stored_metric(metric, key, seeds, slot >= 3)
                if slot >= 3:
                    _link(next(records), pair, name, family_index, pair_index, slot)
    counts = _counts(statements)
    _same(counts, dict(zip(_CLASSIFICATIONS, (105, 11, 0, 0), strict=True)), "historical labels")
    _same(findings["coverage"]["statement_classifications"], counts, "published counts")
    conclusions = findings["hypothesis_conclusions"]
    _require(type(conclusions) is list, "decision collection")
    for key, conclusion in zip(("H1", "H2", "H3", "H4"), conclusions, strict=True):
        members = [row for row in statements if key in row["hypothesis_context"]]
        _require(conclusion["hypothesis_id"] == key, "decision order")
        _same(
            conclusion["statement_ids"],
            [row["statement_id"] for row in members],
            "decision membership",
        )
        _same(conclusion["context_classification_counts"], _counts(members), "decision counts")


def validate_statements(findings: dict[str, Any]) -> None:
    """Verify exact saved links without executing the former reader or estimating intervals."""
    try:
        _links(findings)
    except (
        AttributeError,
        IndexError,
        KeyError,
        OverflowError,
        RecursionError,
        StopIteration,
        TypeError,
    ):
        raise ValueError("malformed historical statement declaration") from None
