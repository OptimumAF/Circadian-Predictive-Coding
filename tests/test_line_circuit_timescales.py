import json
from pathlib import Path

import numpy as np
import pytest

from scripts import run_line_circuit_timescales as demo
from src.adapters import line_sensorimotor as line


def test_one_step_is_original_at_unit_rate_and_preserves_finite_bounds() -> None:
    stats = dict(integration_attempts=0, integration_returns=0, maximum_absolute_state=0.0)
    sensory, matrices, command = line._wiring()
    recurrent = matrices["structured"]
    fast = demo.TimescaleCircuit(sensory, recurrent, command, (1.0,) * 8, stats)
    state = np.linspace(-1.0, 1.0, 8)
    public = (0.5, 1.0, -0.5)
    measured = fast.advance(public, state)
    original = line._enter(public, state, sensory, recurrent, command)
    np.testing.assert_array_equal(measured[0], original[0])
    np.testing.assert_array_equal(measured[1], original[1])
    assert stats["integration_returns"] == 1

    for rates in demo.ALPHAS.values():
        assert np.mean(rates) == 0.625
        circuit = demo.TimescaleCircuit(sensory, recurrent, command, rates, stats)
        rate = np.array(rates)
        current = state.copy()
        for _ in range(30):
            instant, _ = line._enter(public, current, sensory, recurrent, command)
            expected = (1.0 - rate) * current + rate * instant
            current, _ = circuit.advance(public, current)
            np.testing.assert_array_equal(current, expected)
            assert np.all(np.abs(current) <= 1)
    assert stats["integration_attempts"] == stats["integration_returns"] == 91
    with pytest.raises(ValueError, match="finite rate"):
        demo.TimescaleCircuit(sensory, recurrent, command, (1.2,) * 8, stats)
    with pytest.raises(ValueError, match="finite rate"):
        demo.TimescaleCircuit(sensory, recurrent, command, (np.nan,) * 8, stats)
    with pytest.raises(ValueError, match="finite rate"):
        demo.TimescaleCircuit(sensory, recurrent, command, (1.0,) * 7, stats)


def test_cli_keeps_actual_development_and_cue_probes_out_of_the_fit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert demo.main(["--describe"]) == 0
    protocol = json.loads(capsys.readouterr().out)
    assert len(protocol["development_cases"]) == 12
    assert {row[2] for row in protocol["development_cases"]} == {8, 12, 16}
    assert len(protocol["train_cases"]) == 6

    monkeypatch.setattr(line, "TRAIN", ((0, -2, 0), (0, 2, 0)))
    monkeypatch.setattr(demo, "DEV", ((-1, 2, 5), (1, -2, 5)))
    monkeypatch.setattr(demo, "DELAYS", (5,))
    path = tmp_path / "local.json"
    assert demo.main(["--output", str(path)]) == 0
    original = path.read_bytes()
    result = json.loads(original)
    assert result["status"] == "complete"
    work = result["work"]
    assert work["teacher_steps_returned"] == 4
    assert work["fits_returned"] == 3
    assert work["fit_rows_returned"] == 12
    assert work["diagnostic_circuit_ticks"] == 36
    assert sum(item["integration_returns"] for item in result["arms"].values()) == (
        work["training_circuit_ticks"]
        + work["development_circuit_ticks"]
        + work["diagnostic_circuit_ticks"]
    )
    for arm in result["arms"].values():
        summary = arm["summary"]["5"]
        episodes = arm["development"]
        assert [e["public"][0][1] for e in episodes] == [1.0, -1.0]
        assert all(other[1] == 0.0 for episode in episodes for other in episode["public"][1:])
        assert summary["successes"] + summary["time_limited"] == 2
        assert summary["real_steps"] == sum(len(episode["actions"]) for episode in episodes)
        assert len(arm["cue_sensitivity"]["5"]["scores"]) == 2

    with pytest.raises(SystemExit, match="2"):
        demo.main(["--output", str(path)])
    assert path.read_bytes() == original
