"""Probe role order, no temporal overlap and retained native failure evidence."""

from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.run_vjepa2_motion_probe import main
from src.adapters import vjepa2_motion_probe as probe


def test_should_hold_entire_scenes_and_reverse_the_same_frames():
    train = {
        sha256(frame.tobytes()).hexdigest()
        for scene in probe.TRAIN
        for frame in probe.render_scene(scene)
    }
    development = {
        sha256(frame.tobytes()).hexdigest()
        for scene in probe.DEVELOPMENT
        for frame in probe.render_scene(scene)
    }
    assert len(train) == 16 and len(development) == 8 and not train & development
    for scene in (*probe.TRAIN, *probe.DEVELOPMENT):
        frames = probe.render_scene(scene)
        assert frames.shape == (4, 256, 256, 3) and frames.dtype == np.uint8
        assert probe._centroid_feature(frames) > 0
        assert probe._centroid_feature(frames[::-1]) == -probe._centroid_feature(frames)


@pytest.fixture
def fake_model(monkeypatch):
    events: list[tuple[Any, ...]] = []
    original_fit = probe.fit_wide_categorical_linear

    class FakeEncoder:
        asset_verification_ns = 0
        model_load_ns = 0
        fail_after = None

        @classmethod
        def load(cls, path):
            events.append(("load", path))
            return cls()

        def encode(self, frames):
            events.append(("encode", sha256(frames.tobytes()).hexdigest()))
            if len([event for event in events if event[0] == "encode"]) == self.fail_after:
                raise RuntimeError("injected development encoding failure")
            sign = probe._centroid_feature(frames)
            return {"feature": [sign, 0.125] + [0.0] * 1022}

    def fit(x, y, classes):
        events.append(("fit", x.shape, y.tolist()))
        return original_fit(x, y, classes)

    monkeypatch.setattr(probe, "FrozenVjepa2", FakeEncoder)
    monkeypatch.setattr(probe, "fit_wide_categorical_linear", fit)
    return events, FakeEncoder


def test_should_fit_matched_rows_before_encoding_development_and_report_all_pairs(
    fake_model, tmp_path
):
    events, _ = fake_model
    output = tmp_path / "probe.json"
    arguments = ["--model-dir", str(tmp_path), "--output", str(output)]
    assert main(arguments) == 0
    source = output.read_bytes()
    result = json.loads(source)
    assert result["status"] == "complete"
    assert [event[0] for event in events] == ["load"] + ["encode"] * 8 + ["fit"] * 2 + [
        "encode"
    ] * 4
    assert events[9][1] == (8, 1024) and events[10][1] == (8, 1)
    assert events[9][2] == events[10][2] == [[1.0], [0.0]] * 4
    assert len({row["clip_sha256"] for row in result["clips"]}) == 12
    assert result["work"] == dict(
        train_encoder_attempts=8,
        train_encoder_returned=8,
        fit_attempts=2,
        fits_returned=2,
        development_encoder_attempts=4,
        development_encoder_returned=4,
        scored_rows=8,
    )
    for report in result["comparisons"].values():
        assert report["fit_rows"] == 8
        assert report["development"]["labels"] == [1, 0, 1, 0]
        assert report["development"]["scores"]["accuracy"] == 1.0
    with pytest.raises(SystemExit, match="2"):
        main(arguments)
    assert output.read_bytes() == source


def test_should_keep_paid_work_and_previous_features_on_failed_development_encoding(fake_model):
    _, encoder = fake_model
    encoder.fail_after = 10
    report = probe.run_motion_probe(Path("fixture"))
    assert report["status"] == "incomplete" and "injected" in report["reason"]
    assert report["work"]["fits_returned"] == 2 and report["work"]["scored_rows"] == 0
    assert report["work"]["development_encoder_attempts"] == 2
    assert report["work"]["development_encoder_returned"] == 1
    assert len(report["clips"]) == 9
    assert all(row["development"] is None for row in report["comparisons"].values())
