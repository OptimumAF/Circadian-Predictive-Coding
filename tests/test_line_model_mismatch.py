import json
from pathlib import Path

import pytest

from scripts import run_line_model_mismatch as demo
from src.adapters import line_imagined_actor as actor


def test_real_mismatch_switches_only_after_the_observed_step() -> None:
    faulty = demo.ReversedActuator()
    assert faulty.predict((1.0, -0.5), 0) == (1.0, -0.5)
    policy = actor._ActorCritic()
    policy.freeze()
    beginning: dict = dict(start=0, goal=1, episode_return=0.0, success=False)
    unrestricted = dict(**beginning, steps=[])
    guarded = dict(**beginning, steps=[])
    direct = dict(**beginning, steps=[])
    guarded_work = actor._work()
    actor._evaluate(policy, faulty, unrestricted, actor._work(), lambda: None)
    actor._evaluate(
        policy,
        faulty,
        guarded,
        guarded_work,
        lambda: None,
        fallback_after_error=demo.ERROR_THRESHOLD,
    )
    actor._evaluate(None, faulty, direct, actor._work(), lambda: None)
    assert unrestricted["steps"][0] == guarded["steps"][0]
    assert guarded["steps"][0]["false_goal"] and not guarded["steps"][0]["actual"]["terminal"]
    assert guarded["fallback_trigger_at"] == 1 and guarded["fallback_steps"] == 2
    assert [step["action"] for step in guarded["steps"]] == [0, 1, 1]
    assert [step["action"] for step in direct["steps"]] == [1]
    assert guarded_work["actor_calls"] == 1
    assert guarded["success"] and direct["success"] and not unrestricted["success"]


def test_cli_measures_imagined_training_and_real_frozen_choices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert demo.main(["--describe"]) == 0
    protocol = json.loads(capsys.readouterr().out)
    assert protocol["seed"] == 5481
    assert protocol["max_training_steps"] == 288
    assert protocol["fallback_after_actual_position_error"] == 0.25

    monkeypatch.setattr(actor, "ROUNDS", 1)
    monkeypatch.setattr(actor, "STARTS", ((0, -2), (0, 2)))
    monkeypatch.setattr(actor, "CONTROL_CASES", ((0, -1), (0, 1)))
    output = tmp_path / "mismatch.json"
    assert demo.main(["--output", str(output)]) == 0
    original = output.read_bytes()
    report = json.loads(original)
    train = report["train_work"]
    assert train["train_steps_returned"] == train["environment_attempts"] == 0
    assert train["updates_returned"] == 2
    assert train["forecasts_returned"] == train["update_rows"]
    for arm in report["development"].values():
        assert arm["work"]["updates_returned"] == 0
        assert arm["work"]["forecasts_returned"] == arm["work"]["development_steps_returned"]

    with pytest.raises(SystemExit, match="2"):
        demo.main(["--output", str(output)])
    assert output.read_bytes() == original
