import json
from pathlib import Path

import numpy as np
import pytest

from scripts import run_sensor_drift_demo as cli
from src.app.sensor_monitoring import PredictionTimeSensorMonitoring, SensorMonitoring


def test_target_free_observation_pairs_with_delayed_metrics_and_records_ordering() -> None:
    early = PredictionTimeSensorMonitoring(16)
    delayed = SensorMonitoring(three_context=True)
    images = [np.full((4, 16), 0.0 if i < 4 else 0.5) for i in range(8)]
    scores = np.full((4, 1), 0.7)
    targets = np.zeros((4, 1))
    for tick, features in enumerate(images):
        early.observe(tick, features, scores)
        if tick >= 2:
            label = tick - 2
            row = delayed.observe(label, images[label], scores, targets)
            early.compare_arrived(label, tick, delayed.observable_projection(row))
    report = early.report()
    assert not report["complete"]
    assert report["channels"] == ["uncertainty", "feature"]
    assert "residual" not in json.dumps(report)
    assert len(report["rows"]) == 8 and len(report["paired_arrivals"]) == 6
    assert report["rows"][5]["incidents"] == ("inactive", "onset")
    assert report["paired_arrivals"][5] == dict(
        feature_tick=5, observed_at=5, arrived_at=7, predictions_already_observed=8
    )
    report["rows"][0]["uncertainty"] = 0.0
    assert early.report()["rows"][0]["uncertainty"] > 0


def test_pair_requires_original_timing_and_same_two_observable_channels() -> None:
    early = PredictionTimeSensorMonitoring(12)
    delayed = SensorMonitoring(stationary=True)
    images = np.zeros((4, 16))
    probabilities = np.full((4, 1), 0.5)
    targets = np.zeros((4, 1))
    row = delayed.observe(0, images, probabilities, targets)
    expected = delayed.observable_projection(row)
    with pytest.raises(ValueError, match="preceding"):
        early.compare_arrived(0, 2, expected)
    early.observe(0, images, probabilities)
    with pytest.raises(ValueError, match="observable decisions differ"):
        early.compare_arrived(0, 0, expected)
    with pytest.raises(ValueError, match="stopped"):
        early.observe(1, images, probabilities)


@pytest.mark.parametrize(
    "mode",
    [
        ["--three-context"],
        ["--stationary", "--stationary-noise"],
    ],
)
def test_ordinary_cli_protocol_has_two_independent_clocks(mode: list[str], capsys) -> None:
    assert cli.main(["--describe", "--monitoring", "--prearrival-monitoring", *mode]) == 0
    protocol = json.loads(capsys.readouterr().out)
    assert protocol["monitoring"]["channels"] == ["uncertainty", "feature", "residual"]
    assert protocol["prediction_time_monitoring"]["channels"] == ["uncertainty", "feature"]
    assert protocol["prediction_time_monitoring"]["native_forward_calls"] == 0
    assert protocol["label_delay"] == 2


def test_cli_refuses_wrong_mode_before_creating_an_output(tmp_path: Path) -> None:
    output = tmp_path / "absent.json"
    with pytest.raises(SystemExit, match="2"):
        cli.main(["--monitoring", "--prearrival-monitoring", "--output", str(output)])
    assert not output.exists()
