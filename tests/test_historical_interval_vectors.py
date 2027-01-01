"""Miniature stored-record contracts using invented literal observations and intervals."""

from typing import Any

import pytest

import src.app.historical_interval_vectors as vectors

Row = dict[str, Any]
LEFT = "pc_12_no_sleep"
RIGHT = "pc_periodic"
SEEDS = [199, 211, 223, 227, 229, 233, 239, 241, 251, 257]
MEAN = "final_mean_task_accuracy"
LOSS = "signed_forgetting_a"
RATIO = "retention_ratio_a"
METRICS = ("a_after_a", "a_after_b", "b_after_b", MEAN, LOSS)


def _interval(lower: float, upper: float, statements: int = 1) -> Row:
    return dict(lower=lower, upper=upper, confidence_level=0.95, statement_count=statements)


def _flat(value: float) -> Row:
    return dict(
        observations=[dict(seed=seed, value=value, reason=None) for seed in SEEDS],
        planned_seed_count=10,
        observed_seed_count=10,
        observed_mean=value,
        observed_minimum=value,
        observed_maximum=value,
        observed_sample_standard_deviation=0.0,
        mean=value,
        standard_error=0.0,
        interval_status="zero_observed_variance",
        marginal_interval=None,
        simultaneous_interval=None,
    )


def _estimated(value: float, exception: float, mean: float, interval: Row) -> Row:
    # Store invented declarations literally, independent of the statistical producer.
    summary = _flat(value)
    summary["observations"][5]["value"] = exception
    summary.update(
        observed_mean=mean,
        observed_minimum=exception,
        observed_sample_standard_deviation=0.15,
        mean=mean,
        standard_error=0.05,
        marginal_interval=interval,
        interval_status="estimated",
    )
    return summary


def _metrics(summaries: list[Row], *, paired: bool = False) -> list[Row]:
    names = METRICS if paired else (*METRICS, RATIO)
    return [
        dict(
            metric=name,
            primary_endpoint=name in (MEAN, LOSS),
            preferred_direction="lower" if name == LOSS else "higher",
            units="ratio" if name == RATIO else "accuracy_fraction",
            summary=summary,
        )
        for name, summary in zip(names, summaries, strict=True)
    ]


@pytest.fixture
def report() -> Row:
    # The seam retains the 116-statement scope even with one pair in this stub.
    declaration = dict(
        name="schedule", seeds=list(SEEDS), arms=[LEFT, RIGHT], contrasts=[[LEFT, RIGHT]]
    )
    contract = dict(
        families=[declaration],
        sample_count=10,
        primary_metrics=[MEAN, LOSS],
        primary_statement_count=116,
        marginal_confidence_level=0.95,
        zero_deviation_tolerance=1e-12,
    )
    missing = _flat(1.5)
    missing["observations"][5].update(value=None, reason="zero_a_after_a")
    missing.update(
        observed_seed_count=9,
        mean=None,
        standard_error=None,
        interval_status="incomplete_observations",
    )
    complete = _flat(1.0)
    complete["interval_status"] = "descriptive_only"
    left = [
        _estimated(0.5, 0.0, 0.45, _interval(0.3, 0.6)),
        _flat(0.75),
        _flat(0.5),
        _flat(0.625),
        _estimated(-0.25, -0.75, -0.3, _interval(-0.4, -0.2)),
        missing,
    ]
    right = [_flat(0.5), _flat(0.5), _flat(0.5), _flat(0.5), _flat(0.0), complete]
    paired = [
        _estimated(0.0, -0.5, -0.05, _interval(-0.2, 0.1)),
        _flat(0.25),
        _flat(0.0),
        _flat(0.125),
        _estimated(-0.25, -0.75, -0.3, _interval(-0.4, -0.2)),
    ]
    # Distinguish a marginal exclusion from the simultaneous interval containing zero.
    paired[-1]["simultaneous_interval"] = _interval(-0.65, 0.05, 116)
    family = dict(
        name="schedule",
        arms=[dict(name=LEFT, metrics=_metrics(left)), dict(name=RIGHT, metrics=_metrics(right))],
        contrasts=[dict(left=LEFT, right=RIGHT, metrics=_metrics(paired, paired=True))],
    )
    return dict(
        analysis_contract=contract,
        analysis=dict(families=[family]),
        coverage=dict(
            arm_vectors=12,
            paired_vectors=5,
            metric_vectors=17,
            seed_observations=170,
            primary_contrast_statements=2,
            null_seed_observations=1,
            negative_seed_observations=21,
            available_simultaneous_primary_intervals=1,
            interval_status_counts=dict(
                estimated=4,
                zero_observed_variance=11,
                incomplete_observations=1,
                descriptive_only=1,
            ),
        ),
    )


def test_preserve_the_partial_ratio_and_both_primary_scopes(report: Row) -> None:
    vectors.validate_vectors(report)
    family = report["analysis"]["families"][0]
    ratio = family["arms"][0]["metrics"][-1]["summary"]
    assert ratio["observations"][5] == dict(seed=233, value=None, reason="zero_a_after_a")
    assert ratio["observed_mean"] == 1.5
    assert ratio["mean"] is ratio["standard_error"] is None
    stable, signed = family["contrasts"][0]["metrics"][-2:]
    assert stable["summary"]["interval_status"] == "zero_observed_variance"
    assert stable["summary"]["simultaneous_interval"] is None
    assert signed["summary"]["marginal_interval"] == _interval(-0.4, -0.2)
    assert signed["summary"]["simultaneous_interval"] == _interval(-0.65, 0.05, 116)


@pytest.mark.parametrize(
    "fault",
    [
        "arm-order",
        "pair-orientation",
        "metric-order",
        "late-seed",
        "missing-slot",
        "operand-sign",
        "reason",
        "denominator",
        "misplaced-null",
        "hidden-role",
    ],
)
def test_reject_wrong_routing_or_lost_observations(report: Row, fault: str) -> None:
    family = report["analysis"]["families"][0]
    arms, pair = family["arms"], family["contrasts"][0]
    metrics = arms[0]["metrics"]
    scores = pair["metrics"][-1]["summary"]["observations"]
    if fault == "arm-order":
        arms.reverse()
    elif fault == "pair-orientation":
        pair["left"], pair["right"] = pair["right"], pair["left"]
    elif fault == "metric-order":
        pair["metrics"].reverse()
    elif fault == "late-seed":
        scores[-1]["seed"] = SEEDS[0]
    elif fault == "missing-slot":
        scores.pop()
    elif fault == "operand-sign":
        # Carry the same values and range under different labels, preserving all counts.
        raw = pair["metrics"][0]["summary"]["observations"]
        raw[5]["value"], raw[0]["value"] = raw[0]["value"], raw[5]["value"]
    elif fault == "reason":
        metrics[-1]["summary"]["observations"][5]["reason"] = "absent"
    elif fault == "denominator":
        raw = metrics[0]["summary"]["observations"]
        raw[5]["value"], raw[0]["value"] = raw[0]["value"], raw[5]["value"]
    elif fault == "misplaced-null":
        report["analysis_contract"]["families"][0]["name"] = family["name"] = "toy"
    elif fault == "hidden-role":
        scores[-1]["raw_roles"] = "private"
    with pytest.raises(ValueError):
        vectors.validate_vectors(report)


@pytest.mark.parametrize(
    "fault",
    [
        "population",
        "status-total",
        "joint-count",
        "availability",
        "marginal-only",
        "not-nested",
        "excludes-zero",
        "collapsed",
        "variance",
        "descriptive",
        "partial",
        "marginal-count",
        "nonfinite",
    ],
)
def test_reject_false_eligibility_or_interval_scope(report: Row, fault: str) -> None:
    family = report["analysis"]["families"][0]
    pair = family["contrasts"][0]["metrics"]
    arm = family["arms"][0]["metrics"]
    signed = pair[-1]["summary"]
    if fault == "population":
        report["coverage"]["negative_seed_observations"] = 20
    elif fault == "status-total":
        report["coverage"]["interval_status_counts"]["estimated"] = 5
    elif fault == "joint-count":
        signed["simultaneous_interval"]["statement_count"] = 2
    elif fault == "availability":
        report["coverage"]["available_simultaneous_primary_intervals"] = True
    elif fault == "marginal-only":
        signed["simultaneous_interval"] = None
    elif fault == "not-nested":
        signed["simultaneous_interval"]["lower"] = -0.35
    elif fault == "excludes-zero":
        signed["simultaneous_interval"]["upper"] = -0.1
    elif fault == "collapsed":
        signed["marginal_interval"]["upper"] = -0.3
    elif fault == "variance":
        pair[-2]["summary"]["simultaneous_interval"] = _interval(-0.5, 0.5, 116)
    elif fault == "descriptive":
        family["arms"][1]["metrics"][-1]["summary"]["marginal_interval"] = _interval(0.8, 1.2)
    elif fault == "partial":
        arm[-1]["summary"]["mean"] = 1.5
    elif fault == "marginal-count":
        arm[0]["summary"]["marginal_interval"]["statement_count"] = True
    elif fault == "nonfinite":
        signed["standard_error"] = float("inf")
    with pytest.raises(ValueError):
        vectors.validate_vectors(report)
