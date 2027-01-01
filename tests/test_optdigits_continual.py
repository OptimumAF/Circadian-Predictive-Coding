"""Literal source and protocol controls without fitting on the UCI data."""

import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from scripted_process_memory import scripted_rss_sampler
from scripts import run_optdigits_continual as demo
from src.app.coupled_attribution import ScoreCalls, WakeCalls
from src.core.learner_ports import TrainingDiagnostic
from src.infra import optdigits_stream as source


def _literal_rows():
    rows = np.zeros((1321, 65), dtype=np.uint8)
    for index in range(1320):
        rows[index, :4] = (16, index % 16, index // 16 % 16, index // 256)
        rows[index, -1] = index % 10
    rows[-1] = rows[0]
    return rows


def test_should_split_disjoint_roles_and_keep_the_exact_phase_transform():
    rows = _literal_rows()
    result = source._split_rows(rows)
    assert result.raw_duplicate_rows == 1
    assert [batch.context for batch in result.training] == ["A"] * 12 + ["B"] * 12 + [
        "A_return"
    ] * 12
    train_ids = []
    for index, batch in enumerate(result.training):
        ids = [int(row.split(":")[1]) for row in batch.row_ids]
        train_ids.extend(ids)
        assert set(ids) == set(range(index * 30, (index + 1) * 30))
        assert batch.role == "train" and batch.num_classes == 10
        assert sorted(batch.targets[:, 0]) == [digit for digit in range(10) for _ in range(3)]
        expected = rows[ids, :64].astype(np.float64) / 16
        if batch.context == "B":
            expected = np.roll(expected.reshape(-1, 8, 8), 2, axis=2).reshape(-1, 64)
        np.testing.assert_array_equal(batch.features, expected)
    assert set(train_ids) == set(range(1080))
    dev_a, dev_b = result.development
    assert set(dev_a.indices) == set(range(1080, 1200))
    assert set(dev_b.indices) == set(range(1200, 1320))
    assert np.bincount(dev_a.targets[:, 0].astype(int)).tolist() == [12] * 10
    assert np.bincount(dev_b.targets[:, 0].astype(int)).tolist() == [12] * 10
    assert [batch.row_ids for batch in result.training] == [
        batch.row_ids for batch in source._split_rows(rows).training
    ]


def test_should_refuse_transformed_pixels_that_duplicate_train_in_development():
    rows = _literal_rows()
    rows[1200, :64] = np.roll(rows[0, :64].reshape(8, 8), -2, axis=1).ravel()
    with pytest.raises(ValueError, match="development pixels duplicate"):
        source._split_rows(rows)


def test_should_refuse_test_source_and_unpinned_training_bytes(tmp_path, monkeypatch):
    test_file = tmp_path / "optdigits.tes"
    with pytest.raises(ValueError, match="optdigits.tra path"):
        source.read_optdigits_stream(test_file)
    path = tmp_path / "optdigits.tra"
    path.write_bytes(b"fake")
    monkeypatch.setattr(source, "SOURCE_BYTES", 4)
    monkeypatch.setattr(source, "_parse_rows", lambda raw: pytest.fail("failed pin reached parser"))
    with pytest.raises(ValueError, match="bytes differ"):
        source.read_optdigits_stream(path)


def test_should_validate_pixel_and_class_fields_before_array_construction(monkeypatch):
    monkeypatch.setattr(source, "SOURCE_ROWS", 1)
    line = b"0," * 64 + b"9\n"
    assert source._parse_rows(line).tolist() == [[0] * 64 + [9]]
    for bad_line in (b"17," + line[2:], line[:-2] + b"10\n", b"-1," + line[2:]):
        with pytest.raises(ValueError, match="row 0"):
            source._parse_rows(bad_line)


def test_should_describe_without_data_and_refuse_overwriting_existing_output(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(demo, "run", lambda *_: pytest.fail("entered run"))
    assert demo.main(["--describe"]) == 0
    protocol = json.loads(capsys.readouterr().out)
    assert protocol["training"] == dict(updates=36, rows=1080, rows_per_batch=30)
    assert protocol["development"] == dict(calls=8, rows=960, after_training_only=True)
    assert protocol["official_test_opened"] is False
    assert protocol["final_calls"] == protocol["probe_calls"] == 0
    path = tmp_path / "prior.json"
    path.write_text("prior")
    with pytest.raises(FileExistsError):
        demo.main(["--source", "unopened.tra", "--output", str(path)])
    assert path.read_text() == "prior"


def _literal_command(monkeypatch, tmp_path, fault):
    """Use the public runner and the real delayed stream with only invented inputs."""
    data = source._split_rows(_literal_rows())
    stages: list[int | str] = []

    class LiteralLearner:
        def __init__(self, policy):
            self.policy = policy
            self.updates = 0
            self.rows = 0

        def snapshot_state(self):
            return SimpleNamespace(
                completed_updates=self.updates, training_examples=self.rows, mistake_updates=0
            )

        def restore_state(self, state):
            self.updates = state.completed_updates
            self.rows = state.training_examples

        def fork(self):
            learner = LiteralLearner(self.policy)
            learner.restore_state(self.snapshot_state())
            return learner

        def train_batch(self, features, targets):
            original = data.training[self.updates]
            np.testing.assert_array_equal(features, original.features)
            np.testing.assert_array_equal(targets, original.targets)
            if fault == "train" and self.updates == 3:
                raise RuntimeError("lost fit return")
            self.updates += 1
            self.rows += len(features)
            return TrainingDiagnostic("literal", 0.0)

        def predict(self, features):
            pytest.fail("the learner path cannot score or predict before stream sealing")

    class ObservedStream(demo.AttributionStream):
        def __init__(
            self,
            learner,
            training,
            heldout,
            *,
            checkpoint_updates,
            label_delay,
            budget,
            training_only,
            actor,
        ):
            assert training is data.training and heldout == () and training_only is True
            assert label_delay == 2 and checkpoint_updates == (0, 12, 24, 36)
            super().__init__(
                learner,
                training,
                heldout,
                checkpoint_updates=checkpoint_updates,
                label_delay=label_delay,
                budget=budget,
                training_only=training_only,
                actor=actor,
            )

        def run_until(self, completed_updates: int, *, wake_calls: WakeCalls | None = None) -> None:
            super().run_until(completed_updates, wake_calls=wake_calls)
            stages.append(completed_updates)

        def finish(
            self,
            *,
            score_progress: dict[str, Any] | None = None,
            score_calls: ScoreCalls | None = None,
        ) -> dict[str, Any]:
            report = super().finish(score_progress=score_progress, score_calls=score_calls)
            if fault == "bad_receipt":
                report["applied_updates"][4]["arrived_at"] -= 1
            stages.append("finished")
            return report

    def predict(state, features):
        assert stages[:4] == [12, 24, 36, "finished"] and fault != "bad_receipt"
        if fault == "dev" and len(stages) == 5:
            raise RuntimeError("lost prediction return")
        stages.append(state.completed_updates)
        return np.full((len(features), 10), 0.1, dtype=np.float64)

    monkeypatch.setattr(demo, "read_optdigits_stream", lambda path: data)
    monkeypatch.setattr(demo, "PerceptronLearner", LiteralLearner)
    monkeypatch.setattr(demo, "AttributionStream", ObservedStream)
    monkeypatch.setattr(demo, "predict_perceptron", predict)
    monkeypatch.setattr(demo, "ProcessRssSampler", scripted_rss_sampler)
    if fault == "late_stop":
        before_final = demo.ToyBudgetSession.before_final

        def stop_after_charge(self):
            before_final(self)
            if self.updates_completed == 4:
                raise RuntimeError("paid stop")

        monkeypatch.setattr(demo.ToyBudgetSession, "before_final", stop_after_charge)
    if fault == "rss_exit":
        sampler = type(scripted_rss_sampler(interval_seconds=0.02))
        exit_memory = sampler.__exit__

        def failed_exit(self, *args):
            exit_memory(self, *args)
            raise RuntimeError("RSS failed after scoring")

        monkeypatch.setattr(sampler, "__exit__", failed_exit)
    if fault == "nonfinite":
        monkeypatch.setattr(demo, "probability_scores", lambda *args: dict(accuracy=float("nan")))
    path = tmp_path / "only.json"
    code = demo.main(["--source", "invented.tra", "--output", str(path)])
    assert code == (0 if fault == "none" else 1)
    assert 0 < path.stat().st_size <= demo.MAX_REPORT_BYTES
    result = json.loads(path.read_text(encoding="utf-8"), parse_constant=pytest.fail)
    return result, stages


@pytest.mark.parametrize(
    ("fault", "returned", "reason"),
    [("train", 3, "lost fit return"), ("late_stop", 4, "paid stop")],
)
def test_should_distinguish_attempts_returns_charges_and_stream_updates(
    monkeypatch, tmp_path, fault, returned, reason
):
    result, stages = _literal_command(monkeypatch, tmp_path, fault)
    assert reason in result["reason"]
    assert not stages and result["stream"] is None
    work = result["work"]
    assert work["training_calls_attempted"] == 4
    assert work["training_rows_attempted"] == 120
    assert work["training_calls_completed"] == work["charged_training_updates"] == returned
    assert work["training_rows_completed"] == returned * 30
    assert work["stream_completed_updates"] == 3
    assert work["development_calls_attempted"] == 0


def test_should_keep_attempted_development_rows_on_failed_prediction(monkeypatch, tmp_path):
    result, _ = _literal_command(monkeypatch, tmp_path, "dev")
    assert "lost prediction return" in result["reason"]
    work = result["work"]
    assert work["training_rows_completed"] == 1080
    assert work["development_calls_attempted"] == 2
    assert work["development_rows_attempted"] == 240
    assert work["development_calls_completed"] == 1
    assert work["development_rows_completed"] == 120
    assert len(result["development"]) == 1


def test_should_refuse_success_if_final_sampler_read_fails(monkeypatch, tmp_path):
    result, _ = _literal_command(monkeypatch, tmp_path, "rss_exit")
    assert "RSS failed after scoring" in result["reason"]
    assert result["work"]["development_rows_completed"] == demo.DEV_ROWS
    assert result["status"] == "incomplete" and result["stream"] is not None


def test_should_drop_invalid_scores_and_keep_the_work(monkeypatch, tmp_path):
    result, _ = _literal_command(monkeypatch, tmp_path, "nonfinite")
    assert "JSON" in result["reason"] and "ValueError" in result["output_error"]
    assert "accuracy_deltas" not in result and "development" not in result
    assert result["work"]["development_calls_completed"] == 8
    assert result["work"]["training_rows_attempted"] == 1080
    assert result["elapsed_seconds"] >= 0 and result["process_rss"]["peak_bytes"] > 0


@pytest.mark.parametrize("bad_receipt", [False, True])
def test_should_score_only_after_live_stream_finishes_with_exact_delayed_receipts(
    monkeypatch, tmp_path, bad_receipt
):
    result, stages = _literal_command(
        monkeypatch, tmp_path, "bad_receipt" if bad_receipt else "none"
    )
    assert result["work"]["training_calls_attempted"] == 36
    assert result["work"]["training_calls_completed"] == 36
    assert (
        result["work"]["training_rows_attempted"]
        == result["work"]["training_rows_completed"]
        == 1080
    )
    assert result["work"]["charged_training_updates"] == 36
    assert result["work"]["charged_replay_rows"] == 0
    if bad_receipt:
        assert result["status"] == "incomplete" and "causal sequence" in result["reason"]
        assert result["work"]["development_calls_attempted"] == 0
        assert result["development"] == []
    else:
        assert result["status"] == "complete" and stages[4:] == [0, 0, 12, 12, 24, 24, 36, 36]
        assert result["work"]["development_rows_completed"] == 960
        assert result["source_unchanged"] and result["actor_unchanged"]
        assert set(result["accuracy_deltas"].values()) == {0.0}


def test_should_record_unavailable_rss_before_reading_the_source(tmp_path, monkeypatch):
    monkeypatch.setattr(
        demo,
        "ProcessRssSampler",
        scripted_rss_sampler,
    )
    original = type(scripted_rss_sampler(interval_seconds=0.02))
    monkeypatch.setattr(original, "sample", lambda _: None)
    monkeypatch.setattr(demo, "read_optdigits_stream", lambda _: pytest.fail("unadmitted reader"))
    path = tmp_path / "unavailable.json"
    assert demo.main(["--source", "invented.tra", "--output", str(path)]) == 1
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["status"] == "incomplete" and "RSS" in report["reason"]
    assert report["process_rss"] is None
    assert report["work"]["charged_training_updates"] == 0
    assert report["work"]["training_calls_attempted"] == 0
    assert "stream_completed_updates" not in report["work"]


@pytest.mark.parametrize("failure", ["start", "stop"])
def test_should_retain_sampler_failure_and_preserve_stage_evidence(tmp_path, monkeypatch, failure):
    def broken_sampler(**kwargs):
        if failure == "start":
            raise RuntimeError("sampler start failed")
        return scripted_rss_sampler(**kwargs)

    def reject_source(path):
        if failure == "start":
            pytest.fail("unadmitted reader")
        raise ValueError("literal source refusal")

    owner = type(scripted_rss_sampler(interval_seconds=0.02))
    original_exit = owner.__exit__

    def fail_on_stop(self, *args):
        original_exit(self, *args)
        raise RuntimeError("sampler stop failed")

    monkeypatch.setattr(demo, "read_optdigits_stream", reject_source)
    monkeypatch.setattr(demo, "ProcessRssSampler", broken_sampler)
    monkeypatch.setattr(owner, "__exit__", fail_on_stop)
    path = tmp_path / "one.json"
    assert demo.main(["--source", "invented.tra", "--output", str(path)]) == 1
    report = json.loads(path.read_text(encoding="utf8"))
    assert report["status"] == "incomplete"
    assert f"sampler {failure} failed" in report["reason"]
    assert report["work"]["training_calls_attempted"] == 0
    assert report["work"]["development_calls_attempted"] == 0
    if failure == "stop":
        assert "literal source refusal" in report["reason"]
        assert report["work"]["charged_training_updates"] == 0


@pytest.mark.parametrize("bad_field", ["x" * 262145, object()], ids=["oversized", "unsupported"])
def test_should_retain_prior_failure_and_costs_on_report_refusal(tmp_path, monkeypatch, bad_field):
    previous = dict(
        status="incomplete",
        reason="initial failure",
        work=dict(training_calls_attempted=1),
        stream=bad_field,
    )
    monkeypatch.setattr(demo, "run", lambda *_: previous)
    target = tmp_path / "only.json"
    args = ["--source", "invented.tra", "--output", str(target)]
    assert demo.main(args) == 1
    raw = target.read_bytes()
    assert len(raw) <= demo.MAX_REPORT_BYTES
    report = json.loads(raw)
    assert report["protocol"] == demo.describe()
    assert report["work"] == previous["work"]
    expected = "256 KiB" if isinstance(bad_field, str) else "TypeError"
    assert expected in report["output_error"]
    assert report["status"] == "incomplete" and "initial failure" in report["reason"]
    assert "accuracy_deltas" not in report and "stream" not in report
    with pytest.raises(FileExistsError):
        demo.main(args)
    assert target.read_bytes() == raw


def test_should_mark_invalid_telemetry_unknown_without_erasing_paid_counts(tmp_path, monkeypatch):
    previous = dict(
        status="incomplete",
        reason="observation failed",
        work={"training_calls_attempted": 3, "charged_training_updates": object()},
        elapsed_seconds=float("inf"),
        process_rss={"peak_bytes": float("nan"), "sample_count": 4},
    )
    monkeypatch.setattr(demo, "run", lambda *_: previous)
    path = tmp_path / "failure.json"
    assert demo.main(["--source", "invented.tra", "--output", str(path)]) == 1
    result = json.loads(path.read_bytes(), parse_constant=pytest.fail)
    assert result["reason"] == "observation failed"
    assert result["elapsed_seconds"] is None
    assert result["work"] == {"training_calls_attempted": 3, "charged_training_updates": None}
    assert result["process_rss"] == {"peak_bytes": None, "sample_count": 4}


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        True,
        -1,
        1 << 20000,
        float("inf"),
        float("nan"),
        "private" * 50000,
        object(),
    ],
    ids=["missing", "boolean", "negative", "huge", "infinite", "nan", "oversize", "unsupported"],
)
def test_should_bound_every_failure_field_without_losing_known_charges(
    tmp_path, monkeypatch, invalid
):
    report = dict(
        status="complete",
        reason=invalid,
        stream=object(),
        work={
            object(): "private key",
            "training_calls_attempted": 7,
            "development_rows_attempted": invalid,
            "private_extra": "private work",
            "private" * 50000: "unbounded",
        },
        process_rss={"start_bytes": 1024, "peak_bytes": invalid, "private": "private telemetry"},
        elapsed_seconds=invalid,
    )
    monkeypatch.setattr(demo, "run", lambda *args: report)
    path = tmp_path / "broken.json"
    assert demo.main(["--source", "invented.tra", "--output", str(path)]) == 1
    raw = path.read_bytes()
    assert 0 < len(raw) <= demo.MAX_REPORT_BYTES and b"private" not in raw
    result = json.loads(raw, parse_constant=pytest.fail)
    assert result["status"] == "incomplete" and type(result["reason"]) is str
    assert result["work"] == {"training_calls_attempted": 7, "development_rows_attempted": None}
    assert result["process_rss"] == {"start_bytes": 1024, "peak_bytes": None}
    assert result["elapsed_seconds"] is None


@pytest.mark.parametrize("key", ["work", "process_rss"])
def test_should_refuse_untrusted_cost_containers(monkeypatch, tmp_path, key):
    class Private(dict):
        def items(self):
            pytest.fail("a private dictionary callback ran inside the fallback")

    report = dict(status="complete", reason=object(), work={}, process_rss=None)
    report[key] = Private()
    monkeypatch.setattr(demo, "run", lambda *_: report)
    path = tmp_path / "unsupported.json"
    assert demo.main(["--source", "invented.tra", "--output", str(path)]) == 1
    result = json.loads(path.read_bytes())
    assert result["status"] == "incomplete" and result[key] is None


@pytest.mark.parametrize(
    "peak,elapsed",
    [
        (object(), 0.1),
        ("bad sample", 0.1),
        (True, 0.1),
        (float("nan"), 0.1),
        (0, float("inf")),
        (1, -0.1),
        (1, object()),
        (1, 1 << 20000),
    ],
    ids=[
        "opaque-peak",
        "string-peak",
        "bool-peak",
        "nan-peak",
        "inf-time",
        "negative-time",
        "opaque-time",
        "huge-time",
    ],
)
def test_should_refuse_invalid_terminal_costs_before_comparing_limits(
    monkeypatch, tmp_path, peak, elapsed
):
    def scripted_measurement(path, report):
        report.update(status="complete", process_rss={"peak_bytes": peak})
        report["work"]["training_calls_attempted"] = 1

    readings = iter([0.0, elapsed])
    monkeypatch.setattr(demo, "monotonic", lambda: next(readings))
    monkeypatch.setattr(demo, "_run_measured", scripted_measurement)
    result = demo.run(tmp_path / "invented.tra")
    assert result["status"] == "incomplete" and "resource" in result["reason"]
    assert result["work"]["training_calls_attempted"] == 1
    status, raw = demo._receipt(result)
    output = json.loads(raw, parse_constant=pytest.fail)
    assert status == output["status"] == "incomplete"
    assert len(raw) <= demo.MAX_REPORT_BYTES
    assert output["process_rss"]["peak_bytes"] is None or output["elapsed_seconds"] is None


@pytest.mark.parametrize("length", [1027, 1028])
def test_should_keep_only_bounded_plain_reasons_and_permitted_scalars(length):
    previous = "\U0001f4c0" * length
    status, raw = demo._receipt(
        {
            "status": "incomplete",
            "reason": previous,
            "stream": object(),
            "work": {
                "charged_training_updates": (1 << 63) - 1,
                "charged_replay_rows": 1 << 63,
                "training_rows_completed": 30.0,
                "stream_completed_updates": 0,
            },
            "process_rss": {
                "pid": 46,
                "sample_count": 1,
                "start_bytes": 1792,
                "peak_bytes": demo.MAX_RSS + 1,
                "interval_seconds": 0.02,
            },
            "elapsed_seconds": 47.0,
        }
    )
    assert status == "incomplete" and len(raw) <= demo.MAX_REPORT_BYTES
    output = json.loads(raw, parse_constant=pytest.fail)
    assert (previous == output["reason"]) == (length == 1027)
    assert output["work"] == dict(
        charged_training_updates=(1 << 63) - 1,
        charged_replay_rows=None,
        training_rows_completed=None,
        stream_completed_updates=0,
    )
    assert output["elapsed_seconds"] == 47.0
    assert output["process_rss"] == dict(
        pid=46, sample_count=1, start_bytes=1792, peak_bytes=demo.MAX_RSS + 1, interval_seconds=0.02
    )


def test_should_ignore_an_unusable_initial_clock_before_source_admission(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "monotonic", lambda: object())
    monkeypatch.setattr(demo, "_run_measured", lambda *_: pytest.fail("unadmitted stream opened"))
    report = demo.run(tmp_path / "invented.tra")
    assert report["status"] == "incomplete" and report["elapsed_seconds"] is None
    assert report["work"]["training_calls_attempted"] == 0
    assert "charged_training_updates" not in report["work"]
