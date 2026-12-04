"""State residual math and pinned TRAIN admission, with no native encoder work."""

from dataclasses import asdict
from hashlib import sha256
import json

import numpy as np
import pytest

from scripts.run_vjepa2_line_dynamics import main
from src.adapters import vjepa2_line_dynamics as demo
from src.adapters.vjepa2_feature_replay import _canonical
from src.adapters.vjepa2_local_features import TRANSFORMERS_VERSION, describe_vjepa2


@pytest.mark.parametrize("conditioned", [False, True])
def test_dual_ridge_matches_centered_primal_solution(conditioned):
    rows = tuple(
        (np.array([x, x**2]), a, np.array([x - 0.3 + a, x**2 + 0.2 * a]))
        for x in (-1.0, 0.0, 1.0)
        for a in (0, 1)
    )
    inputs = np.array(
        [[*before, demo.ACTION_SCALE * (2 * a - 1) if conditioned else 0] for before, a, _ in rows]
    )
    outputs = np.array([after - before for before, _, after in rows])
    centered = inputs - inputs.mean(axis=0)
    weights = np.linalg.solve(
        centered.T @ centered + demo.RIDGE * np.eye(3),
        centered.T @ (outputs - outputs.mean(axis=0)),
    )
    fit = demo.fit_ridge_residuals(rows, conditioned=conditioned)
    position = np.array([0.3, 0.09])
    for action in (0, 1):
        query = [*position, demo.ACTION_SCALE * (2 * action - 1) if conditioned else 0]
        expected = outputs.mean(axis=0) + (query - inputs.mean(axis=0)) @ weights
        assert np.allclose(fit(position, action), expected)
    assert np.allclose(fit(position, 0), fit(position, 1)) is (not conditioned)


@pytest.fixture
def cache(monkeypatch, tmp_path):
    events = []

    class Encoder:
        _adapter_sha256 = "a" * 64
        _runtime = dict(
            versions=dict(
                torch="stub",
                torchvision="stub",
                numpy="stub",
                transformers=TRANSFORMERS_VERSION,
                safetensors="stub",
            ),
            cpu_capability="test",
            torch_threads=1,
        )
        asset_verification_ns = model_load_ns = 0

        @classmethod
        def load(cls, directory):
            events.append("load")
            return cls()

        def encode(self, clip):
            clip_sha = sha256(clip.tobytes()).hexdigest()
            events.append(clip_sha)
            x = np.nonzero(clip[0, :, :, 0] > 128)[1].mean() / 255
            vec = np.array([1.0, x, x**2] + [0.0] * 1021, dtype="<f4")
            provenance = dict(
                protocol=describe_vjepa2(),
                runtime=self._runtime,
                adapter_sha256=self._adapter_sha256,
                clip_sha256=clip_sha,
            )
            return dict(
                feature_identity=sha256(_canonical(provenance)).hexdigest(),
                provenance=provenance,
                feature_sha256=sha256(vec.tobytes()).hexdigest(),
                feature=vec.tolist(),
                timings_ns={},
            )

    monkeypatch.setattr(demo, "FrozenVjepa2", Encoder)
    original = demo.run_line_dynamics(tmp_path)
    assert original["status"] == "complete"
    for row in original["observations"]:
        if row["role"] == "development":
            # Ineligible rows need no feature values for the new run.
            del row["encoder"]
    events.clear()
    return original, tmp_path / "cache.json", events, Encoder


def write_cache(report, file):
    raw = json.dumps(report, default=asdict).encode()
    file.write_bytes(raw)
    return sha256(raw).hexdigest()


def test_fresh_demo_reuses_exact_train_and_counts_four_models(cache, tmp_path):
    original, file, events, _ = cache
    digest = write_cache(original, file)
    old_hashes = {row["clip_sha256"] for row in original["observations"]}
    output = tmp_path / "fresh.json"
    args = [
        "--cached-train",
        "--train-cache",
        str(file),
        "--train-cache-sha256",
        digest,
        "--model-dir",
        str(tmp_path),
        "--output",
        str(output),
    ]
    assert main(args) == 0
    report = json.loads(output.read_bytes())
    assert report["status"] == "complete"
    assert report["work"]["train_encoder_attempts"] == report["work"]["train_steps_attempted"] == 0
    assert report["work"]["development_encoder_returned"] == 8
    assert report["work"]["development_steps_returned"] == 8
    assert report["work"]["fits_returned"] == 4
    assert report["work"]["forecasts_returned"] == 56
    assert len(report["saved_training"]["reused_train_features"]) == 10
    assert report["saved_training"]["original_development_features_used"] == 0
    assert events[0] == "load" and len(events) == 9
    assert not old_hashes.intersection(events[1:])
    assert report["comparison"]["ridge_blind"]["predicted_l2"] == 0


@pytest.mark.parametrize("fault", ["digest", "feature", "role", "transition", "runtime"])
def test_refuses_unbound_saved_evidence_before_using_fresh_model_rows(cache, tmp_path, fault):
    original, file, events, cls = cache
    if fault == "feature":
        original["observations"][0]["encoder"]["feature"][0] = 0.0
    elif fault == "role":
        original["observations"][0]["role"] = "development"
    elif fault == "transition":
        original["train_transitions"][0]["action"] = 1
    digest = write_cache(original, file)
    if fault == "digest":
        digest = "0" * 64
    if fault == "runtime":
        cls._runtime = dict(cls._runtime, torch_threads=2)
    result = demo.run_line_dynamics(tmp_path, train_cache=(file, digest))
    assert result["status"] == "incomplete"
    assert result["work"]["development_encoder_attempts"] == 0
    assert events == (["load"] if fault == "runtime" else [])
