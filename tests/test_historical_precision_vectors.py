"""Synthetic historical vector contracts. All estimates below are inert placeholders."""

from copy import deepcopy
from typing import Any

import pytest

import src.app.historical_precision_vectors as rows

Row = dict[str, Any]
ACCURACY = "final_mean_task_accuracy"
FORGETTING = "signed_forgetting_a"
# Family, development roles in order, contrast count and unavailable vector count.
SHAPES = (
    ("gating", [41, 43, 59], 1, 1),
    ("replay", [41, 43, 59], 3, 1),
    ("sleep", [67, 71, 73], 3, 4),
    ("schedule", [79, 83, 89], 9, 10),
    ("combined", [263, 269, 271], 22, 6),
    ("parent", [347, 349, 353], 20, 4),
)


def _projection(seeds: list[int], spread: float) -> Row:
    # Values are signed differences. Small nonzero dispersion must survive a null forecast.
    active = spread > 1e-12
    values = [-spread, 0.0, spread]
    return dict(
        confirmation_seed_count=10,
        zero_deviation_tolerance=1e-12,
        status="conditional_projection" if active else "zero_observed_variance",
        projected_standard_error=0.08 if active else None,
        pilot_summary=dict(
            observations=[
                dict(seed=seed, value=value, reason=None)
                for seed, value in zip(seeds, values, strict=True)
            ],
            planned_seed_count=3,
            observed_seed_count=3,
            observed_mean=0.0,
            observed_sample_standard_deviation=spread,
            observed_minimum=values[0],
            observed_maximum=values[2],
            mean=0.0,
            standard_error=0.14 if active else spread,
            interval_status="descriptive_only",
            marginal_interval=None,
            simultaneous_interval=None,
        ),
    )


def _precision(projection: Row, metric: str, active: bool) -> Row:
    limit = 1.0 if metric == ACCURACY else 2.0
    return dict(
        spec=dict(
            target_half_width=0.05,
            mean_family_alpha=0.05,
            pilot_variance_family_alpha=0.05,
            statement_count=116,
            lower_bound=-limit,
            upper_bound=limit,
            candidate_seed_count=10,
            simultaneous_critical=5.403490569214909,
            zero_deviation_tolerance=1e-12,
        ),
        pilot=deepcopy(projection),
        pilot_variance_lower_quantile=0.0004,
        conditional_normal_sd_upper=0.75 if active else None,
        conditional_normal_half_width=1.25 if active else None,
        minimum_seeds_at_fixed_critical=21 if active else None,
        conditional_normal_target_met=False if active else None,
        bounded_mean_half_width=1.5,
        bounded_mean_required_seeds=55,
        bounded_mean_target_met=False,
    )


def _reports() -> tuple[Row, Row]:
    families: list[Row] = []
    pilots: list[Row] = []
    budgets: list[Row] = []
    for name, seeds, count, unavailable in SHAPES:
        pairs = [[f"{name}_arm_{i}", f"{name}_control"] for i in range(count)]
        families.append(dict(name=name, development_seeds=list(seeds), contrasts=pairs))
        stored = name not in ("gating", "replay")
        for index, (left, right) in enumerate(pairs):
            for offset, metric in enumerate((ACCURACY, FORGETTING)):
                active = 2 * index + offset >= unavailable
                original = "signed_forgetting" if name == "gating" and offset else metric
                provenance = [
                    dict(
                        seed=seed,
                        origin="original_stored_contrast"
                        if stored
                        else "projection_of_original_cells_and_prospective_pair",
                        result_pointer=f"/scored_seeds/{slot}/contrasts/{index}"
                        if stored
                        else None,
                    )
                    for slot, seed in enumerate(seeds)
                ]
                identity = dict(
                    family=name,
                    left=left,
                    right=right,
                    primary_metric=metric,
                    original_metric_field=original,
                    original_pair_provenance=provenance,
                )
                residual = 1e-12 if name == "gating" else 0.0
                projection = _projection(seeds, 0.25 if active else residual)
                pilots.append(
                    dict(
                        **identity,
                        projection=projection,
                        projected_marginal_half_width=0.18 if active else None,
                        projected_simultaneous_half_width=0.43 if active else None,
                    )
                )
                budgets.append(
                    dict(**deepcopy(identity), precision=_precision(projection, metric, active))
                )
    assert len(pilots) == len(budgets) == 116
    return dict(original_manifest=dict(families=families), vectors=pilots), dict(vectors=budgets)


def test_accept_complete_pair_with_distinct_projected_and_unresolved_lanes() -> None:
    pilot, feasibility = _reports()
    rows.validate_vectors(pilot, feasibility)
    first, second = pilot["vectors"][:2]
    assert first["projection"]["pilot_summary"]["observed_sample_standard_deviation"] == 1e-12
    assert first["projected_marginal_half_width"] is None
    assert second["original_metric_field"] == "signed_forgetting"
    assert second["original_pair_provenance"][0]["result_pointer"] is None
    assert feasibility["vectors"][-1]["precision"]["conditional_normal_target_met"] is False


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "permuted",
        "orientation",
        "stored-name",
        "seed",
        "projected-path",
        "stored-path",
        "detached-raw",
        "origin",
    ],
)
def test_reject_wrong_identity_or_unlinked_second_report(fault: str) -> None:
    pilot, feasibility = _reports()
    first, second = pilot["vectors"], feasibility["vectors"]
    if fault == "missing":
        second.pop()
    elif fault == "permuted":
        for records in (first, second):
            records[-2], records[-1] = records[-1], records[-2]
    elif fault == "orientation":
        for records in (first, second):
            row = records[-1]
            row["left"], row["right"] = row["right"], row["left"]
    elif fault == "stored-name":
        for records in (first, second):
            records[1]["original_metric_field"] = FORGETTING
    elif fault == "seed":
        pilot["original_manifest"]["families"][0]["development_seeds"][0] = True
    elif fault == "projected-path":
        for records in (first, second):
            records[0]["original_pair_provenance"][0]["result_pointer"] = "/scored_seeds/0"
    elif fault == "stored-path":
        for records in (first, second):
            records[-1]["original_pair_provenance"][-1]["result_pointer"] = None
    elif fault == "detached-raw":
        summary = second[-1]["precision"]["pilot"]["pilot_summary"]
        summary["observations"][1]["value"] = 1e-15
    elif fault == "origin":
        second[-1]["original_pair_provenance"][0]["origin"] = "projected"
    with pytest.raises(ValueError):
        rows.validate_vectors(pilot, feasibility)


@pytest.mark.parametrize(
    ("index", "section", "field", "value"),
    [
        (-1, "summary", "observed_mean", 0.125),
        (-1, "summary", "observed_seed_count", 2),
        (-1, "summary", "observed_minimum", -2.5),
        (-1, "summary", "standard_error", float("inf")),
        (-1, "summary", "marginal_interval", {}),
        (0, "projection", "status", "conditional_projection"),
        (0, "projection", "projected_standard_error", 0.0),
        (-1, "projection", "confirmation_seed_count", 10.0),
        (-1, "projection", "zero_deviation_tolerance", 0.0),
        (-1, "raw", "reason", "unavailable"),
        (-1, "raw", "value", False),
        (-1, "raw", "seed", 41),
    ],
)
def test_reject_mutually_consistent_but_invalid_pilots(
    index: int, section: str, field: str, value: object
) -> None:
    pilot, feasibility = _reports()
    projection = pilot["vectors"][index]["projection"]
    summary = projection["pilot_summary"]
    target = {"projection": projection, "summary": summary, "raw": summary["observations"][1]}
    target[section][field] = value
    feasibility["vectors"][index]["precision"]["pilot"] = deepcopy(projection)
    with pytest.raises(ValueError):
        rows.validate_vectors(pilot, feasibility)


@pytest.mark.parametrize(
    ("index", "section", "field", "value"),
    [
        (0, "record", "projected_marginal_half_width", 0.0),
        (-1, "record", "projected_simultaneous_half_width", None),
        (0, "budget", "conditional_normal_target_met", False),
        (0, "budget", "minimum_seeds_at_fixed_critical", 17),
        (-1, "budget", "conditional_normal_half_width", 0.05),
        (-1, "budget", "bounded_mean_target_met", 0),
        (-1, "budget", "bounded_mean_required_seeds", 10),
        (-1, "budget", "pilot_variance_lower_quantile", float("nan")),
        (-1, "spec", "upper_bound", 1.0),
        (-1, "spec", "target_half_width", 0.051),
    ],
)
def test_reject_lost_nulls_changed_targets_and_false_budget_claims(
    index: int, section: str, field: str, value: object
) -> None:
    pilot, feasibility = _reports()
    budget = feasibility["vectors"][index]["precision"]
    target = {"record": pilot["vectors"][index], "budget": budget, "spec": budget["spec"]}
    target[section][field] = value
    with pytest.raises(ValueError):
        rows.validate_vectors(pilot, feasibility)
