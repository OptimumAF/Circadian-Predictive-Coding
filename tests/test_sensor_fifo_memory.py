"""Exercise the existing FIFO memory and delayed binary sensor release contracts."""

import json

import numpy as np
import pytest

from scripts import run_sensor_drift_demo as cli
from src.adapters import sensor_drift_demo as demo
from src.adapters.fifo_action_memory_learner import FifoActionMemoryLearner
from src.adapters.sensor_learners import build_sensor_learner, SENSOR_MEMORY_METHOD
from src.core import sensor_stream
from src.core.coupled_predictive_coding import CoupledPredictiveCodingNetwork


def test_binary_memory_keeps_bounded_fifo_state_and_owned_counts():
    learner = build_sensor_learner(SENSOR_MEMORY_METHOD, None)
    assert type(learner) is FifoActionMemoryLearner
    assert learner.policy.max_entries == 8
    assert learner.policy.max_payload_bytes == 1152
    assert learner.policy.entry_payload_bytes == 144

    rows = np.full((9, 16), 0.1, dtype=np.float64)
    for index, row in enumerate(rows):
        row[index] = 0.8
    labels = np.arange(9, dtype=np.float64).reshape(-1, 1) % 2
    assert np.all(learner.predict(rows) == 0.5)
    learner.train_batch(rows[:8], labels[:8])
    initial = learner.snapshot_state()
    isolated = learner.fork()
    isolated.train_batch(rows[8:], labels[8:])

    state = isolated.snapshot_state()
    assert (state.evictions, state.retired_examples, state.training_examples) == (1, 1, 9)
    assert len(state.entries) == 8
    assert np.array_equal(isolated.predict(rows)[:, 1], [0.5, *labels[1:, 0]])
    assert np.array_equal(learner.predict(rows)[:, 1], [*labels[:8, 0], 0.5])
    assert learner.snapshot_state() == initial
    with pytest.raises(ValueError, match="hard class indices"):
        isolated.train_batch(rows[8:], np.array([[0.25]], dtype=np.float64))
    assert isolated.snapshot_state() == state


def test_memory_uses_only_arrived_labels_for_targetless_sensor_forecasts(monkeypatch):
    def fixture(**flags):
        assert flags == {"three_context": True}
        result = []
        for phase in (0, 1, 2, 0):
            features = np.full((4, 16), 0.12 * phase, dtype=np.float64)
            features[::2, phase] = 0.88
            features[1::2, phase + 1] = 0.62
            for _ in range(4):
                result.append(
                    sensor_stream.SensorBatch(
                        features.copy(), np.array([[0.0], [1.0], [0.0], [1.0]])
                    )
                )
        return tuple(result)

    def forbidden(*args, **kwargs):
        pytest.fail("exact memory initialized a neural network or drew random values")

    monkeypatch.setattr(sensor_stream, "make_sensor_stream", fixture)
    monkeypatch.setattr(CoupledPredictiveCodingNetwork, "__init__", forbidden)
    monkeypatch.setattr(np.random, "default_rng", forbidden)
    result = demo.run_demo(method=SENSOR_MEMORY_METHOD, three_context=True)
    assert result["status"] == "complete", result["reason"]
    rows = result["rows"]
    assert len(rows) == 16
    assert all(row["label_tick"] - row["feature_tick"] == 2 for row in rows)
    for index in (0, 4, 8):
        assert [row["probabilities"] for row in rows[index : index + 3]] == [[[0.5]] * 4] * 3
        assert rows[index + 3]["probabilities"] == [[0.0], [1.0], [0.0], [1.0]]
    assert rows[12]["probabilities"] == [[0.0], [1.0], [0.0], [1.0]]
    assert rows[12]["prediction_memory_entries"] == 6
    assert result["source_unchanged"] and result["actor_unchanged"]
    assert result["parameter_count"] == result["stream"]["score_forward_calls"] == 0
    assert result["memory"] == {
        "completed_updates": 16,
        "training_examples": 64,
        "retained_entries": 6,
        "retained_table_payload_bytes": 864,
        "retired_examples": 0,
        "evictions": 0,
    }
    assert result["diagnostics"] == {
        "prediction_calls_attempted": 16,
        "prediction_calls_completed": 16,
        "prediction_rows_attempted": 64,
        "prediction_rows_completed": 64,
    }


def test_public_memory_description_and_unavailable_compositions(monkeypatch, capsys):
    monkeypatch.setattr(demo, "run_demo", lambda **kw: pytest.fail("unexpected sensor run"))
    assert cli.main(["--describe", "--three-context", "--method", SENSOR_MEMORY_METHOD]) == 0
    protocol = json.loads(capsys.readouterr().out)
    assert protocol["method"] == SENSOR_MEMORY_METHOD
    assert protocol["dimensions"] == [16, 2]
    assert protocol["training_forward_backward_evaluations"] == 0
    assert protocol["training_evaluated_rows"] == 0
    assert protocol["memory"]["max_table_payload_bytes"] == 1152
    assert "seed" not in protocol and "learning_rate" not in protocol
    for flags in ([], ["--three-context", "--heldout"], ["--three-context", "--scheduled"]):
        with pytest.raises(SystemExit) as error:
            cli.main(["--method", SENSOR_MEMORY_METHOD, *flags])
        assert error.value.code == 2
