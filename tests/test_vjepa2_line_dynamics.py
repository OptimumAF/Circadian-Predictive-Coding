"""Visual dynamics software checks using real transitions and a fake encoder."""

from hashlib import sha256
import json
from typing import Any

import numpy as np
import pytest

from scripts.run_vjepa2_line_dynamics import main
from src.adapters import vjepa2_line_dynamics as demo


@pytest.fixture
def scripted_encoder(monkeypatch):
    events: list[Any] = []

    class FakeEncoder:
        asset_verification_ns = 0
        model_load_ns = 0
        fail_at = None
        clip_count = 0

        @classmethod
        def load(cls, directory):
            events.append(("load", directory))
            return cls()

        def encode(self, clip):
            assert np.array_equal(clip, np.repeat(clip[:1], 4, axis=0))
            event = ("encode", sha256(clip.tobytes()).hexdigest())
            events.append(event)
            self.clip_count += 1
            if self.clip_count == self.fail_at:
                raise RuntimeError("injected visual development failure")
            x = np.nonzero(clip[0, :, :, 0] > 128)[1].mean() / 255
            return {"feature": [1.0, float(x), float(x**2)] + [0.0] * 1021}

    original_fit = demo.fit_residuals

    def track_fit(rows, *, conditioned):
        events.append(("fit", conditioned, len(rows), tuple(r[1] for r in rows)))
        return original_fit(rows, conditioned=conditioned)

    monkeypatch.setattr(demo, "FrozenVjepa2", FakeEncoder)
    monkeypatch.setattr(demo, "fit_residuals", track_fit)
    return events, FakeEncoder


def test_should_fit_before_development_and_follow_real_rollouts(scripted_encoder, tmp_path):
    events, _ = scripted_encoder
    report = demo.run_line_dynamics(tmp_path)
    assert report["status"] == "complete", report["reason"]
    assert [event[0] for event in events] == ["load"] + ["encode"] * 10 + ["fit"] * 2 + [
        "encode"
    ] * 8
    assert events[11][1:] == (True, 12, (0, 1) * 6)
    assert events[12][1:] == (False, 12, (0, 1) * 6)
    assert len({event[1] for event in events if event[0] == "encode"}) == 18
    assert report["work"] == dict(
        environment_attempts=16,
        environments_returned=16,
        train_steps_attempted=12,
        train_steps_returned=12,
        development_steps_attempted=8,
        development_steps_returned=8,
        train_encoder_attempts=10,
        train_encoder_returned=10,
        development_encoder_attempts=8,
        development_encoder_returned=8,
        observation_cache_hits=24,
        fit_attempts=2,
        fits_returned=2,
        fit_rows_attempted=24,
        fit_rows_returned=24,
        forecasts_attempted=28,
        forecasts_returned=28,
    )
    observations = report["observations"]
    assert {r["state"][1] for r in observations if r["role"] == "train"} == {-1.0, 1.0}
    assert {r["state"][1] for r in observations if r["role"] == "development"} == {-0.5, 0.5}
    comparison = report["comparison"]
    assert comparison["observed_l2"] > 0.2
    assert comparison["action_conditioned"]["alignment"] > 0.95
    assert comparison["action_blind"]["predicted_l2"] == 0
    assert comparison["action_blind"]["alignment"] is None
    for rollout in report["rollouts"]:
        first, second, third = rollout["steps"]
        assert first["forecasts"]["action_conditioned"]["open_loop_l2"] == pytest.approx(
            first["forecasts"]["action_conditioned"]["one_step_l2"]
        )
        assert second["forecasts"]["action_conditioned"]["open_loop_l2"] != pytest.approx(
            second["forecasts"]["action_conditioned"]["one_step_l2"]
        )
        assert third["transition"]["terminal"] is True
    left, right = [r["transition"] for r in report["counterfactual"]]
    assert left["before"] == right["before"] == (0.0, 0.5)
    assert (left["after"], right["after"]) == ((-0.5, 0.5), (0.5, 0.5))


def test_should_preserve_attempt_when_development_encoding_fails(scripted_encoder, tmp_path):
    events, fake_encoder = scripted_encoder
    fake_encoder.fail_at = 11
    output = tmp_path / "result.json"
    argv = ["--model-dir", str(tmp_path), "--output", str(output)]
    assert main(argv) == 1
    report = json.loads(output.read_bytes())
    assert report["status"] == "incomplete"
    assert "injected visual development failure" in report["reason"]
    assert report["work"]["fits_returned"] == 2
    assert report["work"]["development_encoder_attempts"] == 1
    assert report["work"]["development_encoder_returned"] == 0
    assert report["work"]["forecasts_attempted"] == 0
    assert report["comparison"] is None and "encoder" not in report["observations"][-1]
    original = output.read_bytes()
    with pytest.raises(SystemExit) as error:
        main(argv)
    assert error.value.code == 2
    assert output.read_bytes() == original
    assert len(events) == 14


def test_should_describe_roles_without_loading_assets(scripted_encoder, capsys):
    events, _ = scripted_encoder
    assert main(["--describe"]) == 0
    protocol = json.loads(capsys.readouterr().out)
    assert [s["goal"] for s in protocol["train_scenes"]] == [-2, 2]
    assert [s["goal"] for s in protocol["development_scenes"]] == [1, -1]
    assert not protocol["final_evaluation"]
    assert events == []
