"""Actual bounded files, precommit recovery and unchanged native continuation."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from scripts import run_coupled_checkpoint_files as demo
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
    monkeypatch.setattr(demo, "predict_coupled", lambda *a: pytest.fail("invalid input predicted"))
    monkeypatch.setattr(sys, "argv", arguments)
    with pytest.raises(SystemExit, match="2"):
        demo.main()
    assert not capsys.readouterr().out and checkpoint.read_bytes() == raw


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
