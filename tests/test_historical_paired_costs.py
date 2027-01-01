"""Invented two-family join with shared seed labels, no files."""

from hashlib import sha256
import json
from math import copysign
from typing import Any

import pytest

from src.app import historical_intervals as source
from src.app import historical_paired_costs as pairs

Row = dict[str, Any]
Ledger = dict[tuple[str, int, str], Row]
SEEDS = (201, 202, 203, 204, 205, 233, 240, 241, 242, 243)
LEFT, RIGHT = "pc_12_no_sleep", "reference"
MEAN, LOSS = "final_mean_task_accuracy", "signed_forgetting_a"
RATIO = "retention_ratio_a"
METRICS = ("a_after_a", "a_after_b", "b_after_b", MEAN, LOSS)
COSTS = b"invented-cost-port"
PLAN = {"schedule": (SEEDS, (RIGHT, LEFT)), "replay": (SEEDS, (LEFT, RIGHT))}


def _pin(raw: bytes) -> tuple[int, str]:
    return len(raw), sha256(raw).hexdigest()


def _digest(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _vector(name: str, value: float, kind: str = "flat") -> Row:
    summary: Row = dict(
        observations=[dict(seed=seed, value=value, reason=None) for seed in SEEDS],
        planned_seed_count=10,
        observed_seed_count=10,
        observed_mean=value,
        observed_minimum=value,
        observed_maximum=value,
        observed_sample_standard_deviation=0.0,
        mean=value,
        standard_error=0.0,
        interval_status="descriptive_only" if name == RATIO else "zero_observed_variance",
        marginal_interval=None,
        simultaneous_interval=None,
    )
    if kind == "partial":
        summary["observations"][5].update(value=None, reason="zero_a_after_a")
        summary.update(
            observed_seed_count=9,
            mean=None,
            standard_error=None,
            interval_status="incomplete_observations",
        )
    if kind in {"start", "loss", "contrast"}:
        exception, mean, lower, upper = {
            "start": (0.0, 0.45, 0.32, 0.58),
            "loss": (-0.75, -0.3, -0.45, -0.15),
            "contrast": (-0.5, -0.05, -0.18, 0.08),
        }[kind]
        summary["observations"][5]["value"] = exception
        summary.update(
            mean=mean,
            observed_mean=mean,
            observed_minimum=exception,
            standard_error=0.05,
            observed_sample_standard_deviation=0.15,
            interval_status="estimated",
            marginal_interval=dict(
                lower=lower, upper=upper, confidence_level=0.95, statement_count=1
            ),
        )
    return dict(
        metric=name,
        primary_endpoint=name in (MEAN, LOSS),
        preferred_direction="lower" if name == LOSS else "higher",
        units="ratio" if name == RATIO else "accuracy_fraction",
        summary=summary,
    )


def _family(name: str) -> Row:
    stable = [_vector(key, 0.0 if key == LOSS else 0.5) for key in METRICS]
    stable.append(_vector(RATIO, 1.0))
    changed = [
        _vector(METRICS[0], 0.5, "start"),
        _vector("a_after_b", 0.75),
        _vector("b_after_b", 0.5),
        _vector(MEAN, 0.625),
        _vector(LOSS, -0.25, "loss"),
        _vector(RATIO, 1.5, "partial"),
    ]
    contrast = [
        _vector("a_after_a", 0.0, "contrast"),
        _vector("a_after_b", 0.25),
        _vector("b_after_b", -0.0),
        _vector(MEAN, 0.125),
        _vector(LOSS, -0.25, "loss"),
    ]
    contrast[-1]["summary"]["simultaneous_interval"] = dict(
        lower=-0.7, upper=0.1, confidence_level=0.95, statement_count=116
    )
    if name == "schedule":
        arms = [dict(name=RIGHT, metrics=stable), dict(name=LEFT, metrics=changed)]
        record = dict(left=LEFT, right=RIGHT, metrics=contrast)
    else:
        arms = [dict(name=LEFT, metrics=stable), dict(name=RIGHT, metrics=stable)]
        record = dict(left=RIGHT, right=LEFT, metrics=[_vector(key, 0.0) for key in METRICS])
    return dict(name=name, arms=arms, contrasts=[record])


@pytest.fixture
def view(monkeypatch: pytest.MonkeyPatch) -> Row:
    families = [_family(name) for name in PLAN]
    contract = dict(
        comparison_sign="left_minus_right",
        score_role="independent_confirmation_final_test",
        families=[
            dict(name="schedule", seeds=list(SEEDS), arms=[RIGHT, LEFT], contrasts=[[LEFT, RIGHT]]),
            dict(name="replay", seeds=list(SEEDS), arms=[LEFT, RIGHT], contrasts=[[RIGHT, LEFT]]),
        ],
        sample_count=10,
        primary_metrics=[MEAN, LOSS],
        primary_statement_count=116,
        marginal_confidence_level=0.95,
        zero_deviation_tolerance=1e-12,
    )
    monkeypatch.setattr(pairs, "FAMILIES", PLAN)
    monkeypatch.setattr(pairs, "CONTRACT_SHA256", _digest(contract))
    return dict(
        pins={k: {"bytes": n, "sha256": h} for k, (n, h) in source.PINS.items()},
        scope=dict(
            historical_only=True,
            outer_selection_scored=False,
            new_training_or_final_source_access=False,
            families_sha256=_digest(families),
            endpoints_sha256="b" * 64,
            analysis_identity=source.ANALYSIS_ID.copy(),
            analysis_contract_sha256=_digest(contract),
            cost_vector_identity=source.DECLARATIONS["cost_vector_identity"].copy(),
        ),
        analysis_contract=contract,
        replication=source.DECLARATIONS["replication"].copy(),
        coverage=dict(
            arm_vectors=24,
            paired_vectors=10,
            metric_vectors=34,
            seed_observations=340,
            primary_contrast_statements=4,
            null_seed_observations=1,
            negative_seed_observations=21,
            available_simultaneous_primary_intervals=1,
            interval_status_counts=dict(
                estimated=4,
                zero_observed_variance=26,
                incomplete_observations=1,
                descriptive_only=3,
            ),
        ),
        families=families,
    )


@pytest.fixture
def ledger(monkeypatch: pytest.MonkeyPatch) -> Ledger:
    saved: Ledger = {}
    for family, (seeds, arms) in PLAN.items():
        for seed in seeds:
            for arm in arms:
                i = len(saved)
                saved[family, seed, arm] = dict(
                    cell_index=i,
                    context_index=i // 2,
                    family=family,
                    seed=seed,
                    arm=arm,
                    wake_updates=24,
                    applied_replay_updates=4 if arm == LEFT else 0,
                    rejected_executed_replay_updates=2 if arm == LEFT else 0,
                    executed_optimizer_updates=30 if arm == LEFT else 24,
                )

    def admitted(raw: bytes) -> Ledger:
        assert raw == COSTS
        return dict(reversed(list(saved.items())))

    monkeypatch.setattr(pairs, "cells", admitted)
    monkeypatch.setattr(pairs, "COST_PIN", _pin(COSTS))
    return saved


def _body(monkeypatch: pytest.MonkeyPatch, view: Row) -> bytes:
    encoded = json.dumps(view, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    raw = (encoded + "\n").encode("utf-8")
    assert len(raw) < 256 * 1024
    monkeypatch.setattr(pairs, "INTERVAL_PIN", _pin(raw))
    return raw


def test_preserve_orientation_cost_and_null(
    monkeypatch: pytest.MonkeyPatch, view: Row, ledger: Ledger
) -> None:
    rows = pairs.build_rows(_body(monkeypatch, view), COSTS)
    assert [r["row"] for r in rows] == list(range(20))
    assert [(r["family"], r["seed"]) for r in rows] == [
        (name, seed) for name in ("schedule", "replay") for seed in SEEDS
    ]
    row = rows[5]
    assert (row["left"], row["right"]) == (LEFT, RIGHT)
    assert (row["left_cell_index"], row["right_cell_index"]) == (11, 10)
    assert row["left_rejected_executed_replay_updates"] == 2
    assert row["left_executed_optimizer_updates"] == 30
    assert row["right_executed_optimizer_updates"] == 24
    assert [row["difference_" + metric] for metric in METRICS] == [-0.5, 0.25, -0.0, 0.125, -0.75]
    assert row[f"{MEAN}_status"] == "zero_observed_variance"
    assert row[f"{MEAN}_lower"] is row[f"{MEAN}_upper"] is None
    assert row[f"{LOSS}_status"] == "estimated"
    assert (row[f"{LOSS}_lower"], row[f"{LOSS}_upper"]) == (-0.7, 0.1)
    assert row["left_retention_ratio_a"] is None
    assert row["left_retention_reason"] == "zero_a_after_a"
    assert row["right_retention_ratio_a"] == 1.0
    assert copysign(1.0, rows[5]["difference_b_after_b"]) == -1.0
    assert rows[0]["left_retention_ratio_a"] == 1.5
    assert rows[0]["difference_signed_forgetting_a"] == -0.25
    assert rows[15]["left_cell_index"] == 31
    assert rows[15]["left"] == RIGHT and rows[15]["right"] == LEFT


@pytest.mark.parametrize("damaged", ["intervals", "costs"])
def test_each_outer_pin_is_mandatory(
    monkeypatch: pytest.MonkeyPatch, view: Row, ledger: Ledger, damaged: str
) -> None:
    body = _body(monkeypatch, view)
    costs = COSTS
    if damaged == "intervals":
        body = body[:-1] + b" "
    else:
        costs = b"!" + costs[1:]
    with pytest.raises(ValueError):
        pairs.build_rows(body, costs)


@pytest.mark.parametrize("fault", ["roles", "order", "policy", "observation", "reason", "scope"])
def test_refuse_resealed_projection_drift(
    monkeypatch: pytest.MonkeyPatch, view: Row, ledger: Ledger, fault: str
) -> None:
    family = view["families"][0]
    contract = view["analysis_contract"]
    if fault == "roles":
        view["scope"]["outer_selection_scored"] = True
    elif fault == "order":
        family["contrasts"][0].update(left=RIGHT, right=LEFT)
    elif fault == "policy":
        contract["comparison_sign"] = "right_minus_left"
        view["scope"]["analysis_contract_sha256"] = _digest(contract)
        monkeypatch.setattr(pairs, "CONTRACT_SHA256", _digest(contract))
    elif fault == "observation":
        family["contrasts"][0]["metrics"][0]["summary"]["observations"][-1]["seed"] = 233
    elif fault == "reason":
        family["arms"][1]["metrics"][-1]["summary"]["observations"][5]["reason"] = None
    else:
        end = family["contrasts"][0]["metrics"][-1]["summary"]
        end["simultaneous_interval"]["statement_count"] = 1
    view["scope"]["families_sha256"] = _digest(view["families"])
    with pytest.raises(ValueError):
        pairs.build_rows(_body(monkeypatch, view), COSTS)


@pytest.mark.parametrize("fault", ["missing", "extra", "wrong-family"])
def test_refuse_wrong_cost_membership(
    monkeypatch: pytest.MonkeyPatch, view: Row, ledger: Ledger, fault: str
) -> None:
    key = ("replay", 243, LEFT)
    if fault == "missing":
        del ledger[key]
    elif fault == "extra":
        ledger["extra", 243, LEFT] = dict(ledger[key], family="extra", cell_index=40)
    else:
        ledger[key]["family"] = "schedule"
    with pytest.raises(ValueError):
        pairs.build_rows(_body(monkeypatch, view), COSTS)
