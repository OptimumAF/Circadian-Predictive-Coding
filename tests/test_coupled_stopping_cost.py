"""Scripted updates and held-out prediction substitutes for the #723 schedule."""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_coupled_stopping_cost as study
from src.core.coupled_inference import CoupledInferenceDiagnostics


def record(n, reason="max_steps"):
    return CoupledInferenceDiagnostics(reason, n, n, n + 1, n + 1, n, 1.0, 0.9, 0.01, False)


@pytest.fixture
def scripted(monkeypatch):
    # Test data are deliberately disjoint from the registered streams.
    monkeypatch.setattr(study, "SEEDS", ((2, 501, 502), (3, 503, 504), (4, 505, 506)))
    observed = SimpleNamespace(updates=[], scores=[], fail=None, peak=100)

    class Model:
        def __init__(self, method, initial):
            self.method = method
            self.params = initial
            self.calls = 0

        def snapshot_parameters(self):
            return self.params

        def train_epoch(self, x, y, rate, cap, latent, *, inference_policy):
            assert not x.flags.writeable and not y.flags.writeable
            assert x.shape == (8, 2) and y.shape == (8, 1)
            assert rate == 0.03 and latent == 0.2
            assert inference_policy.min_steps == 2 and inference_policy.gradient_tolerance is None
            self.calls += 1
            observed.updates.append(x.tobytes())
            if observed.fail == "training" and len(observed.updates) == 4:
                raise ValueError("lost step")
            if observed.fail == "parity" and self.method == "neutral_cpc" and self.calls == 5:
                return SimpleNamespace(inference=replace(record(cap), final_energy=0.7))
            if inference_policy.relative_energy_tolerance is not None:
                assert inference_policy.relative_energy_tolerance == 0.001 and cap == 6
                return SimpleNamespace(inference=record(3, "relative_energy_tolerance"))
            return SimpleNamespace(inference=record(cap))

    def predict(params, x):
        assert len(observed.updates) == 486 and not x.flags.writeable and x.shape == (64, 2)
        observed.scores.append(x.tobytes())
        if observed.fail == "final" and len(observed.scores) == 216:
            raise ValueError("lost last score")
        return np.full((64, 1), 0.5)

    sampler = study.ProcessRssSampler
    monkeypatch.setattr(
        study, "ProcessRssSampler", lambda: sampler(read_rss_bytes=lambda: observed.peak)
    )
    monkeypatch.setattr(study.dense, "_new_model", Model)
    monkeypatch.setattr(study, "predict_coupled", predict)
    return observed


def test_matched_exposure_rotated_order_and_all_updates_before_scoring(scripted):
    report = study.run()
    assert report["status"] == "complete", report.get("reason")
    assert len(json.dumps(report, allow_nan=False)) < study.LIMITS.storage_bytes
    assert len(scripted.scores) == 216 and len(set(scripted.scores)) == 6
    assert len(set(scripted.updates)) == 54 and set(scripted.updates).isdisjoint(scripted.scores)
    for i in range(3):
        rows = report["runs"][9 * i : 9 * i + 9]
        assert len({r["initial"] for r in rows}) == 1
        assert rows[0]["mode"] == study.MODES[i]
        x = scripted.updates[i * 162 : (i + 1) * 162]
        assert x == x[:18] * 9
        for r in rows:
            assert r["attempts"] == r["returns"] == len(r["trajectory"]) == 18
            assert r["score_attempts"] == r["score_returns"] == 8
            assert [s["after"] for s in r["scores"]] == [0, 6, 12, 18]
            expected = {"fixed2": 2, "fixed6": 6, "residual": 3}[r["mode"]]
            assert [d["accepted_steps"] for d in r["updates"]] == [expected] * 18


@pytest.mark.parametrize("failure", ["training", "parity", "final", "memory"])
def test_no_scores_for_partial_work(scripted, failure):
    scripted.fail = failure
    if failure == "memory":
        scripted.peak = study.LIMITS.process_memory_bytes + 1
    report = study.run()
    assert report["status"] == "incomplete" and report["reason"]
    assert all("scores" not in r for r in report["runs"])
    if failure == "training":
        assert report["runs"][0]["attempts"] == 4 and report["runs"][0]["returns"] == 3
    if failure == "memory":
        assert not scripted.updates
    if failure == "parity":
        assert "parity" in report["reason"]
    if failure == "final":
        last = report["runs"][-1]
        assert last["score_attempts"] == 8 and last["score_returns"] == 7
    else:
        assert not scripted.scores


@pytest.mark.parametrize(
    "bad",
    [
        record(1, "relative_energy_tolerance"),
        record(5),
        record(7),
        replace(record(6), energy_evaluations=6),
        replace(record(6), final_energy=1.1),
        replace(record(6), final_gradient_inf_norm=float("nan")),
    ],
)
def test_refuse_invalid_ledger(bad):
    with pytest.raises(ValueError):
        study._check(bad, "residual", 6)


def test_distinguish_cap_convergence_and_rejected_proposals():
    study._check(record(6), "residual", 6)
    study._check(record(6, "relative_energy_tolerance"), "residual", 6)
    with pytest.raises(ValueError):
        study._check(record(2, "relative_energy_tolerance"), "fixed2", 2)
    for reason, evals, comparisons in (
        ("nonfinite_candidate", 1, 0),
        ("energy_increase", 2, 1),
        ("numerical_failure", 2, 0),
    ):
        rejected = replace(
            record(0, reason),
            used_fallback=True,
            attempted_steps=1,
            energy_evaluations=evals,
            energy_comparisons=comparisons,
            final_energy=1.0,
        )
        study._check(rejected, "residual", 6)
