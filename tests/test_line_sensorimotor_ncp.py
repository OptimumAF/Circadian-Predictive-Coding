"""Software-only composition and version gates for the pinned NCP lane."""

import json

import numpy as np
import pytest

from scripts.run_line_dynamics_demo import main
from src.adapters import line_sensorimotor as demo
from src.adapters import line_sensorimotor_ncp as native


def test_default_desc_and_ncp_desc_need_no_optional_runtime(monkeypatch, capsys):
    monkeypatch.setattr(native, "import_module", lambda _: pytest.fail("runtime was imported"))
    assert main(["--sensorimotor", "--describe"]) == 0
    original = json.loads(capsys.readouterr().out)
    assert "official_ncp" not in original["methods"]
    assert main(["--official-ncp", "--describe"]) == 0
    official = json.loads(capsys.readouterr().out)
    assert official["train_cases"] == original["train_cases"]
    assert official["development_cases"] == original["development_cases"]
    assert official["native"]["version"] == "1.0.1"
    assert official["native"]["solver_unfolds"] == 6


def test_foreign_package_is_refused_before_torch_or_model(monkeypatch):
    monkeypatch.setattr(native.metadata, "version", lambda _: "0.0.0")
    monkeypatch.setattr(native, "import_module", lambda _: pytest.fail("wrong version imported"))
    with pytest.raises(ValueError, match="requires ncps 1.0.1"):
        native.NativeNcpCircuit()


def test_parallel_lane_reuses_traces_and_resets_without_reexecuting_original_arms(monkeypatch):
    calls = []

    class FakeCircuit:
        def __init__(self):
            calls.append("open")

        def reset(self):
            calls.append("reset")
            return np.zeros(12)

        def advance(self, observation, state):
            calls.append(observation)
            hidden = state.copy()
            if observation[1]:
                assert not hidden.any()
                hidden[0] = observation[1]
            return hidden, hidden[:4]

        def receipt(self, _weights):
            return {"scripted": True}

    monkeypatch.setattr(native, "NativeNcpCircuit", FakeCircuit)
    monkeypatch.setattr(demo, "TRAIN", ((0, -2, 1), (0, 2, 1)))
    monkeypatch.setattr(demo, "DEV", ((-1, -2, 4), (1, 2, 4)))
    monkeypatch.setattr(demo, "_wiring", lambda: pytest.fail("original arms were rerun"))
    report = demo.run_demo(official_ncp=True)
    assert report["status"] == "complete", report["reason"]
    assert calls.count("open") == 1 and calls.count("reset") == 4
    assert report["work"]["fits_returned"] == 1
    assert report["arms"]["official_ncp"]["summary"]["successes"] == 2
    for trace in report["arms"]["official_ncp"]["development"]:
        assert trace["public"][0][1] in (-1.0, 1.0)
        assert all(observation[1] == 0.0 for observation in trace["public"][1:])
