"""Exercise retrospective replay using a synthetic observer and no model."""

from hashlib import sha256
import json
import sys

import numpy as np
import pytest

from scripts import replay_sensor_persistence as replay
from src.app.sensor_monitoring import PredictionTimeSensorMonitoring, SensorMonitoring


def _stream(count=12):
    early = PredictionTimeSensorMonitoring(count)
    late = SensorMonitoring(stationary=count == 12, three_context=count == 16)
    scores = np.full((4, 1), 0.25)
    for tick in range(count + 2):
        # One changed batch creates exactly two overlapping window hits.
        if tick < count:
            early.observe(tick, np.full((4, 16), float(tick == 6)), scores)
        if tick >= 2:
            i = tick - 2
            row = late.observe(
                i, np.full((4, 16), float(i == 6)), scores, np.full((4, 1), float(i == 6))
            )
            early.compare_arrived(i, tick, late.observable_projection(row))
    source = dict(
        status="complete",
        prediction_time_monitoring=early.report(),
        sensor_monitoring=late.report(),
    )
    return json.loads(json.dumps(source))


@pytest.mark.parametrize("hits,first", [(1, 6), (2, 7), (3, None)])
def test_persistence_and_actual_availability_include_misses_and_late_arrivals(hits, first):
    events = replay._replay(_stream(), hits, 12)
    summary = replay._window(events, 4, 8)["channels"]
    assert summary["uncertainty"]["first_delay"] is None
    for key, delay in (("feature", 0), ("residual", 2)):
        row = summary[key]
        assert row["onset"] == ([] if first is None else [first])
        assert row["available_onsets"] == ([] if first is None else [first + delay])
        assert row["first_delay"] == (None if first is None else first + delay - 4)
        assert row["alarm_rate"] == (3 - hits) / 4
        assert row["continued"] == ([7] if hits == 1 else [])
        following = replay._window(events, 8, 12)["channels"][key]
        assert following["cleared"] == ([8] if hits < 3 else [])
        assert following["onset"] == []
    with pytest.raises(ValueError, match="post-calibration"):
        replay._window(events, 3, 8)


@pytest.mark.parametrize(
    "fault", ["clock", "order", "threshold", "decision", "missing", "prediction"]
)
def test_corruption_is_not_interpreted_as_a_detector_miss(fault):
    data = _stream()
    arrived = data["sensor_monitoring"]
    early = data["prediction_time_monitoring"]
    if fault == "clock":
        arrived["rows"][4]["label_tick"] = 4
    elif fault == "order":
        early["paired_arrivals"][5]["predictions_already_observed"] = 5
    elif fault == "threshold":
        arrived["calibration"]["policy"]["feature_threshold"] = 1
    elif fault == "decision":
        arrived["rows"][7]["incident"]["states"][1] = "inactive"
    elif fault == "prediction":
        early["rows"][7]["alarms"][1] = False
    else:
        early["rows"].pop()
    with pytest.raises(ValueError):
        replay._replay(data, 2, 12)


def test_pinned_inputs_all_windows_and_exclusive_output(tmp_path, monkeypatch):
    out = tmp_path / "summary.json"
    monkeypatch.setattr(sys, "argv", ["compare", str(tmp_path), "--output", str(out)])
    for name, n in (("recurring", 16), ("stationary", 12)):
        raw = json.dumps(_stream(n)).encode()
        monkeypatch.setitem(replay.PINS, name, sha256(raw).hexdigest())
        (tmp_path / f"{name}.json").write_bytes(raw)
    replay.main()
    result = json.loads(out.read_bytes())
    assert set(result["recurring"]["persistence"]) == {"1", "2", "3"}
    assert set(result["recurring"]["persistence"]["2"]) == {"brightness", "contrast", "return_A"}
    control = result["stationary"]["persistence"]["1"]["stationary_A"]
    assert control["batches"] == 8 and control["channels"]["feature"]["alarm_rate"] == 2 / 8
    with pytest.raises(FileExistsError):
        replay.main()
    (tmp_path / "stationary.json").write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="original"):
        replay.compare(tmp_path)
    monkeypatch.setattr(replay, "LIMIT", 1)
    with pytest.raises(ValueError, match="original"):
        replay.compare(tmp_path)
