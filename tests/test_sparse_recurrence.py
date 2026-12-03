import json
from pathlib import Path

import numpy as np
import pytest

from scripts import run_sparse_recurrence_demo as demo
from src.adapters.line_sensorimotor import _wiring
from src.core.sparse_recurrence import SparseRecurrence


def test_directed_projection_and_owned_edges() -> None:
    sources = np.array([0, 2, 0], dtype=np.int64)
    destinations = np.array([1, 1, 0], dtype=np.int64)
    weights = np.array([2.0, -3.0, 0.5])
    state = np.array([4.0, 0.0, 3.0])
    dense = np.zeros((3, 3))
    dense[sources, destinations] = weights
    recurrence = SparseRecurrence(3, sources, destinations, weights)
    sources[:] = destinations[:] = 1
    weights[:] = 0

    assert recurrence.edges == 3
    assert recurrence.storage_bytes == 72
    np.testing.assert_array_equal(recurrence.project(state), [2.0, -1.0, 0.0])
    np.testing.assert_array_equal(recurrence.project(state), state @ dense)


def test_rejects_invalid_edges_and_states() -> None:
    indexes = np.array([1, 1], dtype=np.int64)
    weights = np.ones(2)
    with pytest.raises(ValueError, match="duplicate"):
        SparseRecurrence(2, indexes, indexes, weights)
    with pytest.raises(ValueError, match="in-range"):
        SparseRecurrence(2, np.array([1, -1], dtype=np.int64), indexes, weights)
    with pytest.raises(ValueError, match="in-range"):
        SparseRecurrence(2, indexes.astype(np.int32), indexes, weights)
    with pytest.raises(ValueError, match="finite float64 weights"):
        SparseRecurrence(2, indexes, indexes, np.array([np.nan, 0.0]))
    with pytest.raises(ValueError, match="supported tier"):
        SparseRecurrence(3001, indexes, indexes, weights)

    empty_indexes = np.empty(0, dtype=np.int64)
    empty = SparseRecurrence(2, empty_indexes, empty_indexes, np.empty(0))
    np.testing.assert_array_equal(empty.project(np.ones(2)), np.zeros(2))
    with pytest.raises(ValueError, match="recurrent state"):
        empty.project(np.array([0.0, np.inf]))
    with pytest.raises(ValueError, match="recurrent state"):
        empty.project(np.ones(3))


@pytest.mark.parametrize("mode", ["structured", "rewired", "dense", "no_recurrence"])
def test_matches_existing_sensorimotor_recurrent_wiring(mode: str) -> None:
    _, matrices, _ = _wiring()
    matrix = matrices[mode]
    sources, destinations = np.nonzero(matrix)
    recurrence = SparseRecurrence(
        matrix.shape[0], sources, destinations, matrix[sources, destinations]
    )
    for state in np.vstack((np.eye(matrix.shape[0]), np.linspace(-0.5, 0.6, matrix.shape[0]))):
        np.testing.assert_allclose(
            recurrence.project(state), state @ matrix, atol=1e-12, rtol=1e-12
        )


def test_cli_reports_paired_work_and_preserves_existing_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert demo.main(["--describe"]) == 0
    assert json.loads(capsys.readouterr().out)["units"] == [300, 3000]

    monkeypatch.setattr(demo, "TIERS", (20, 40))
    monkeypatch.setattr(demo, "STEPS", 4)
    monkeypatch.setattr(demo, "REPEATS", 2)
    output = tmp_path / "receipt.json"
    assert demo.main(["--output", str(output)]) == 0
    first = output.read_bytes()
    report = json.loads(first)
    assert report["status"] == "complete"
    for tier in report["tiers"]:
        assert tier["edges"] == 4 * tier["units"]
        assert tier["storage_bytes"] == {
            "sparse": 24 * tier["edges"],
            "dense": 8 * tier["units"] ** 2,
        }
        assert [pair["order"] for pair in tier["pairs"]] == [
            ["sparse", "dense"],
            ["dense", "sparse"],
        ]
        assert all(pair["matches"] for pair in tier["pairs"])
        assert tier["attempts"] == {
            name: {"steps_attempted": 8, "steps_returned": 8} for name in ("sparse", "dense")
        }
    with pytest.raises(SystemExit, match="2"):
        demo.main(["--output", str(output)])
    assert output.read_bytes() == first
