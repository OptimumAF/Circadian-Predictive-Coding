"""Actual bounded files, precommit recovery and unchanged native continuation."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from scripts import run_coupled_checkpoint_files as demo
from src.adapters import coupled_checkpoint_prediction as serving
from src.core.coupled_energy import predict_coupled
from test_coupled_checkpoint_codec import BINDING, snapshot


def test_should_describe_without_io_or_native_models(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("description performed IO or model work")

    monkeypatch.setattr(demo, "_model", forbidden)
    monkeypatch.setattr(demo.Path, "mkdir", forbidden)
    monkeypatch.setattr(sys, "argv", ["checkpoint-files", "--describe"])
    demo.main()
    assert json.loads(capsys.readouterr().out) == demo.describe_example()
    assert demo.describe_example()["native_training_calls"] == 12
    assert demo.describe_example()["native_energy_evaluations"] == 48


def test_should_preserve_existing_directory_before_constructing_models(monkeypatch, tmp_path):
    marker = tmp_path / "unrelated.txt"
    marker.write_bytes(b"preserve user file")

    def forbidden(*args, **kwargs):
        raise AssertionError("existing directory allowed model construction")

    monkeypatch.setattr(demo, "_model", forbidden)
    with pytest.raises(FileExistsError):
        demo.run_example(tmp_path)
    assert marker.read_bytes() == b"preserve user file"
    assert list(tmp_path.iterdir()) == [marker]


@pytest.fixture
def prediction_input(tmp_path):
    def prepare(kind="active", values=None):
        model = snapshot(kind)
        raw = demo.CoupledCheckpointCodec().encode(model, binding=BINDING, limits=demo.LIMITS)
        checkpoint = tmp_path / "checkpoint.json"
        checkpoint.write_bytes(raw)
        features = tmp_path / "features.json"
        features.write_text(
            json.dumps([[0.2, -0.3, 0.1], [-0.4, 0.6, -0.2]] if values is None else values),
            encoding="utf8",
        )
        digest = sha256(raw).hexdigest()
        arguments = [
            "checkpoint-files",
            "--predict",
            str(checkpoint),
            "--features",
            str(features),
            "--checkpoint-sha256",
            digest,
            "--source-sha256",
            BINDING.source_sha256,
            "--policy-sha256",
            BINDING.policy_sha256,
        ]
        return model, raw, checkpoint, features, arguments

    return prepare


@pytest.mark.parametrize("kind", ["pc", "active"])
def test_predicts_bound_checkpoint_without_constructing_training_owner(
    prediction_input, monkeypatch, capsys, kind
):
    model, raw, checkpoint, features, arguments = prediction_input(kind)
    expected = predict_coupled(model.parameters, np.array(json.loads(features.read_bytes())))
    monkeypatch.setattr(demo, "_model", lambda *a: pytest.fail("training owner constructed"))
    monkeypatch.setattr(demo, "_train", lambda *a: pytest.fail("unexpected training"))
    monkeypatch.setattr(sys, "argv", arguments)
    demo.main()
    result = json.loads(capsys.readouterr().out)
    assert result["checkpoint_sha256"] == sha256(raw).hexdigest()
    assert result["rows"] == 2 and result["forward_calls"] == 1
    assert result["forward_nanoseconds"] >= 0
    np.testing.assert_array_equal(result["probabilities"], expected)
    assert checkpoint.read_bytes() == raw


@pytest.mark.parametrize("fault", ["digest", "policy", "width", "ragged", "bool", "oversize"])
def test_refuses_bad_prediction_input_before_forward(prediction_input, monkeypatch, capsys, fault):
    _, raw, checkpoint, features, arguments = prediction_input()
    if fault in ("digest", "policy"):
        flag = "--checkpoint-sha256" if fault == "digest" else "--policy-sha256"
        arguments[arguments.index(flag) + 1] = "0" * 64
    elif fault == "oversize":
        features.write_bytes(b" " * (demo.FEATURE_FILE_BYTES + 1))
    else:
        values = {"width": [[1, 2]], "ragged": [[1, 2, 3], [1, 2]], "bool": [[True, 2, 3]]}
        features.write_text(json.dumps(values[fault]), encoding="utf8")
    monkeypatch.setattr(
        serving, "predict_coupled", lambda *a: pytest.fail("invalid input predicted")
    )
    monkeypatch.setattr(sys, "argv", arguments)
    with pytest.raises(SystemExit, match="2"):
        demo.main()
    assert not capsys.readouterr().out and checkpoint.read_bytes() == raw


@pytest.mark.parametrize("kind", ["pc", "active"])
def test_should_bind_once_and_return_independent_targetless_outputs(
    prediction_input, monkeypatch, kind
):
    model, raw, checkpoint, _, _ = prediction_input(kind)
    predictor = serving.BoundCoupledPredictor.load(
        checkpoint, binding=BINDING, expected_sha256=sha256(raw).hexdigest(), limits=demo.LIMITS
    )
    assert predictor.input_width == 3
    assert not predictor._parameters.output_weight.flags.writeable
    assert all(not weight.flags.writeable for weight in predictor._parameters.hidden_weights)
    checkpoint.replace(checkpoint.with_name("replaced-checkpoint.json"))
    monkeypatch.setattr(
        serving.BoundedCheckpointFileStore,
        "load",
        lambda *a, **k: pytest.fail("checkpoint reloaded"),
    )
    features = np.array([[0.2, -0.3, 0.1], [-0.4, 0.6, -0.2]])
    original = features.copy()
    first = predictor.predict(features)
    second = predictor.predict(features[:1])
    assert first.shape == (2, 1) and second.shape == (1, 1)
    np.testing.assert_array_equal(first, predict_coupled(model.parameters, features))
    np.testing.assert_array_equal(second, predict_coupled(model.parameters, features[:1]))
    first.fill(-1.0)
    np.testing.assert_array_equal(
        predictor.predict(features), predict_coupled(model.parameters, features)
    )
    np.testing.assert_array_equal(features, original)
    with pytest.raises(ValueError, match="width"):
        predictor.predict(np.zeros((1, 2), dtype=np.float64))


@pytest.mark.parametrize("count", [0, 129, True])
def test_should_refuse_request_cap_before_checkpoint_io(prediction_input, monkeypatch, count):
    _, raw, checkpoint, _, _ = prediction_input()
    monkeypatch.setattr(demo, "_load_predictor", lambda *a: pytest.fail("request cap allowed IO"))
    with pytest.raises(ValueError, match="measured requests"):
        demo.measure_checkpoint(
            checkpoint,
            np.zeros((1, 3)),
            binding=BINDING,
            expected_sha256=sha256(raw).hexdigest(),
            measured_requests=count,
        )


@pytest.mark.parametrize("fail_on", [None, 2, 3, 5])
def test_should_publish_only_completed_request_timings_and_preserve_failed_prefix(
    prediction_input, monkeypatch, capsys, fail_on
):
    model, raw, checkpoint, features, arguments = prediction_input()
    expected = predict_coupled(model.parameters, np.array(json.loads(features.read_bytes())))
    reads, predictions = [], []
    native_load = serving.BoundedCheckpointFileStore.load
    original_predict = serving.BoundCoupledPredictor.predict

    def load(store, **kwargs):
        reads.append(kwargs)
        return native_load(store, **kwargs)

    def predict(predictor, array):
        predictions.append(array.shape)
        if fail_on == len(predictions):
            raise RuntimeError("injected request failure")
        value = original_predict(predictor, array)
        np.testing.assert_array_equal(value, expected)
        return value

    monkeypatch.setattr(serving.BoundedCheckpointFileStore, "load", load)
    monkeypatch.setattr(serving.BoundCoupledPredictor, "predict", predict)
    monkeypatch.setattr(demo, "_model", lambda *a: pytest.fail("training owner constructed"))
    ticks = iter(range(0, 1000, 10))
    monkeypatch.setattr(demo, "perf_counter_ns", lambda: next(ticks))
    monkeypatch.setattr(sys, "argv", arguments + ["--measure-requests", "4"])
    assert demo.main() == (0 if fail_on is None else 1)
    report = json.loads(capsys.readouterr().out)
    assert checkpoint.read_bytes() == raw
    assert len(reads) == 1 and all(shape == (2, 3) for shape in predictions)
    warmups = 2 if fail_on != 2 else 1
    completed = {None: 4, 2: 0, 3: 0, 5: 2}[fail_on]
    attempted = {None: 4, 2: 0, 3: 1, 5: 3}[fail_on]
    wall_interval = {None: 80, 2: None, 3: 10, 5: 50}[fail_on]
    assert (
        report["warmup_requests_attempted"] == 2 and report["warmup_requests_completed"] == warmups
    )
    assert report["measured_requests_planned"] == 4
    assert report["measured_requests_attempted"] == attempted
    assert report["measured_requests_completed"] == report["latency"]["count"] == completed
    assert report["batch_rows"] == 2 and report["measured_examples_completed"] == 2 * completed
    assert report["latency"]["p50_ns"] == report["latency"]["p95_ns"] == (10 if completed else None)
    assert report["measured_wall_ns"] == wall_interval
    assert report["measured_examples_per_second"] == (
        2 * completed * 1e9 / wall_interval if wall_interval else None
    )
    assert report["status"] == ("complete" if fail_on is None else "incomplete")
    assert report["reason"] == (
        None if fail_on is None else "RuntimeError: injected request failure"
    )


def test_should_write_complete_files_and_recover_old_snapshot_after_failed_replacement(tmp_path):
    directory = tmp_path / "new-native-files"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_coupled_checkpoint_files",
            "--directory",
            str(directory),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        check=True,
        timeout=30,
    )
    assert not result.stderr and len(result.stdout) <= 2 * 1024**2
    report = json.loads(result.stdout)
    assert report["training"]["role"] == "train" and report["remaining_temporary_files"] == []
    assert [row["family"] for row in report["rows"]] == report["families"]
    assert sorted(path.name for path in directory.iterdir()) == [
        "active_cpc.json",
        "neutral_cpc.json",
        "pc.json",
    ]
    for row in report["rows"]:
        a, b = row["checkpoint_a"], row["checkpoint_b"]
        for stage in (a, b):
            raw = stage["payload_utf8"].encode("utf-8")
            assert sha256(raw).hexdigest() == stage["digest"]
            assert len(raw) <= report["limits"]["max_encoded_bytes"]
            assert json.loads(raw)["binding"] == report["binding"]
        assert a["snapshot"] == row["loaded_a"] == row["recovered_a"]
        assert (
            b["snapshot"]
            == row["reloaded_b"]
            == row["continued_original"]
            == row["continued_restored"]
        )
        assert a["snapshot"]["parameters"] != b["snapshot"]["parameters"]
        assert a["digest"] != b["digest"]
        assert Path(row["path"]).read_bytes() == b["payload_utf8"].encode("utf-8")
        assert row["previous_file_preserved"] is True and row["precommit_failure"]
        assert set(row["refusals"]) == {"stale_digest", "wrong_policy_binding", "encoded_cap"}
        assert all(row["refusals"].values())
        wake = a["snapshot"]["wake_state"]
        if row["family"] == "pc":
            assert wake is b["snapshot"]["wake_state"] is None
        else:
            assert wake["wake_updates"] == 2 and b["snapshot"]["wake_state"]["wake_updates"] == 3
            assert any(value > 0 for value in wake["chemical_state"])
    for phase in ("checkpoint_a", "checkpoint_b"):
        assert (
            report["rows"][0][phase]["snapshot"]["parameters"]
            == report["rows"][1][phase]["snapshot"]["parameters"]
        )
