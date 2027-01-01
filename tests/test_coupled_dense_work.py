"""Protocol and failure tests. Fake learners never run the comparative pilot."""

from dataclasses import replace

import numpy as np
import pytest

from scripts import run_coupled_dense_work as study


def test_phase_budget_counts_repeated_rows_and_the_initial_latent_pass(monkeypatch):
    info = study.describe()
    assert info["limits"]["training_updates"] == 387
    assert info["topology"] == (2, 12, 8, 1)
    assert info["schedule"]["bp_work"] == (3, 3, 3, 3, 3, 4)
    for arm, ledger in info["phase_work"].items():
        assert ledger["dense_macs"] == (34560 if arm == "bp" else 109440)
        assert ledger["rows"] == (152 if arm == "bp_work" else 48)
        assert ledger["latent_steps"] == (0 if arm.startswith("bp") else 24)
        assert ledger["evaluations"] == {"bp": 12, "bp_work": 38}.get(arm, 36)
    monkeypatch.setattr(study, "INFERENCE", 3)
    with pytest.raises(ValueError, match="unmatched"):
        study.describe()


@pytest.fixture
def fake(monkeypatch):
    # Keep the pilot's final data out of engineering checks.
    monkeypatch.setattr(study, "SEEDS", (2, 3, 4))
    monkeypatch.setattr(study, "TRAIN", 38011)
    monkeypatch.setattr(study, "FINAL", 38012)
    updates = []
    calls = []

    class Fake:
        def __init__(self, arm, params):
            self.arm = arm
            self.params = params

        def snapshot_parameters(self):
            return self.params

        def train_epoch(self, x, y, rate, *args):
            assert not x.flags.writeable and not y.flags.writeable
            assert x.shape == (8, 2) and y.shape == (8, 1)
            updates.append((self.arm, x.tobytes()))

    def predict(params, x):
        assert len(updates) == 387
        assert x.shape == (64, 2) and not x.flags.writeable
        calls.append(x.tobytes())
        return np.full((64, 1), 0.5)

    monkeypatch.setattr(study, "_new_model", Fake)
    monkeypatch.setattr(study, "predict_coupled", predict)
    # In-process suite RSS can include unrelated frameworks.
    monkeypatch.setattr(
        study,
        "ProcessRssSampler",
        lambda cls=study.ProcessRssSampler: cls(read_rss_bytes=lambda: 100),
    )
    return updates, calls


def test_exposure_order_and_all_training_before_any_score(fake):
    updates, calls = fake
    result = study.run()
    assert result["status"] == "complete"
    assert len(calls) == 120 and len(set(calls)) == 2
    assert len(result["runs"]) == 15
    shared = [x for a, x in updates if a == "pc"][:18]
    assert len(set(shared)) == 18 and set(shared).isdisjoint(calls)
    for arm in study.ARMS:
        assert [x for a, x in updates if a == arm] == [
            x for i, x in enumerate(shared) for _ in range(study.schedule(arm)[i % 6])
        ] * 3
    for row in result["runs"]:
        assert row["score_attempts"] == row["score_returns"] == 8
        for checkpoint in row["checkpoints"]:
            assert set(checkpoint) == set(study.work(row["arm"], 0)) | {"scores"}
            assert set(checkpoint["scores"]) == {"A", "B"}
            assert all(set(m) == {"bce", "accuracy"} for m in checkpoint["scores"].values())
        assert [r["dense_macs"] for r in row["checkpoints"]] == [
            n * (34560 if row["arm"] == "bp" else 109440) for n in range(4)
        ]


@pytest.mark.parametrize(
    ("fault", "reason", "returns"),
    [
        ("forward", "lost forward", 119),
        ("metric", "lost metric", 120),
        ("clock", "clock expired", 120),
        ("rss", "RSS exceeded", 120),
    ],
)
def test_late_failure_keeps_paid_work_but_withholds_every_checkpoint(
    fake, monkeypatch, fault, reason, returns
):
    updates, calls = fake

    if fault == "forward":
        predict = study.predict_coupled

        def predict_until_last(params, x):
            if len(calls) == 119:
                raise RuntimeError("lost forward")
            return predict(params, x)

        monkeypatch.setattr(study, "predict_coupled", predict_until_last)
    elif fault == "metric":
        score = study.probability_scores

        def score_until_last(predictions, targets):
            if len(calls) == 120:
                raise ValueError("lost metric")
            return score(predictions, targets)

        monkeypatch.setattr(study, "probability_scores", score_until_last)
    elif fault == "clock":
        monkeypatch.setattr(study, "monotonic", lambda: 61.0 if len(calls) == 120 else 0.0)
    else:
        sampler = study.ProcessRssSampler()
        sampler.read_rss_bytes = lambda: (
            study.LIMITS.process_memory_bytes + 1 if len(calls) == 120 else 100
        )
        monkeypatch.setattr(study, "ProcessRssSampler", lambda: sampler)

    report = study.run()
    assert report["status"] == "incomplete" and reason in report["reason"]
    assert report["process_rss"]["sample_count"] >= 1
    assert report["elapsed_seconds"] >= 0
    rows = report["runs"]
    assert len(rows) == 15
    assert sum(row["attempted"] for row in rows) == len(updates) == 387
    assert sum(row["score_attempts"] for row in rows) == 120
    assert sum(row["score_returns"] for row in rows) == len(calls) == returns
    for row in rows:
        assert row["completed"] == row["attempted"] == row["work"]["updates"]
        assert row["score_attempts"] == 8
        assert row["score_returns"] == (returns - 112 if row is rows[-1] else 8)
        phase_updates = sum(study.schedule(row["arm"]))
        assert row["checkpoints"] == [study.work(row["arm"], n * phase_updates) for n in range(4)]
        assert len(row["trajectory"]) == 1 + row["completed"]


def test_partial_work_charged_with_no_final_scores(fake, monkeypatch):
    factory = study._new_model

    def stop(self, *args):
        raise RuntimeError("lost update")

    monkeypatch.setattr(factory, "train_epoch", stop)
    report = study.run()
    assert report["status"] == "incomplete" and "lost update" in report["reason"]
    row = report["runs"][0]
    assert row["attempted"] == 1 and row["work"]["updates"] == 0
    assert all(r["status"] == "not_run" for r in report["runs"][1:])
    assert not fake[1]


def test_neutral_drift_blocks_all_scoring(fake, monkeypatch):
    def change(self, *args):
        if self.arm == "neutral_cpc":
            self.params = replace(self.params, output_bias=self.params.output_bias + 1)

    monkeypatch.setattr(study._new_model, "train_epoch", change)
    report = study.run()
    assert report["status"] == "incomplete" and "neutral parity" in report["reason"]
    assert not fake[1]


def test_final_role_cannot_enter_training():
    training, heldout = study.build_stream("recurring", training_rng=38011, heldout_rng=38012)
    initial = study.CoupledPredictiveCodingNetwork(2, study.HIDDEN, 0).snapshot_parameters()
    with pytest.raises(ValueError, match="training partition"):
        study._train({"arm": "pc"}, initial, training[:-1] + heldout[:1], lambda: None)


def test_memory_refusal_stops_before_training(fake, monkeypatch):
    monkeypatch.setattr(study, "LIMITS", replace(study.LIMITS, process_memory_bytes=99))
    result = study.run()
    assert result["status"] == "incomplete" and "RSS" in result["reason"]
    assert fake == ([], [])
