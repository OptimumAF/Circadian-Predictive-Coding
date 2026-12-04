from collections.abc import Callable
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from numpy.typing import NDArray
import pytest

from scripts import run_fashion_mnist_wake_comparison as study
from scripts.run_fashion_mnist_continual import SourceFile
from src.core.learner_ports import TrainingDiagnostic


def literal_images() -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    labels = np.tile(np.arange(10, dtype=np.uint8), 121)
    images = np.zeros((len(labels), 28, 28), dtype=np.uint8)
    ids = np.arange(len(labels))
    images[:, 0, 0] = ids % 256
    images[:, 0, 7] = ids // 256
    return images, labels


def test_roster_respects_offset_and_rejects_coarse_collisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(study, "ROW_OFFSET", 10)
    images, labels = literal_images()
    training, dev = study.project_roster(images, labels)
    assert min(row.index for group in dev for row in group) == 10
    assert all(row.features.shape == (16,) for group in training + dev for row in group)
    batches = study.prepare_batches(training)
    assert [len(batch) for batch in batches] == [20] * 12 + [40] * 12
    assert len({row.index for batch in batches for row in batch}) == 720

    # Move the same pixel sum across two fine-grid cells within one coarse cell.
    images[11, 0, 0] = 0
    images[11, 0, 2] = 10
    with pytest.raises(ValueError, match="share a 4x4 feature vector"):
        study.project_roster(images, labels)


@pytest.mark.parametrize("fail", [False, True])
def test_cli_seals_all_training_before_scoring_and_keeps_paid_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], fail: bool
) -> None:
    monkeypatch.setattr(study, "ROW_OFFSET", 10)
    images, labels = literal_images()
    fit_calls: list[tuple[str, bytes, bytes]] = []
    score_calls: list[str] = []
    opens: list[str] = []

    def read(directory: Path, source: SourceFile, guard: Callable[[], None]) -> NDArray[np.uint8]:
        assert directory == tmp_path
        guard()
        opens.append(source.name)
        return images if source == study.IMAGES else labels

    class Learner:
        def __init__(self, policy: study.TorchFeaturePolicy) -> None:
            self.method = policy.method
            self.completed_updates = 0
            self.training_examples = 0

        def fork(self) -> "Learner":
            clone = Learner(study.policy(self.method))
            clone.completed_updates = self.completed_updates
            clone.training_examples = self.training_examples
            return clone

        def snapshot_state(self) -> Any:
            return SimpleNamespace(
                head_state={
                    key: SimpleNamespace(numpy=lambda: np.zeros(4)) for key in study.WEIGHTS
                }
            )

        def train_batch(
            self, features: NDArray[np.float64], targets: NDArray[np.float64]
        ) -> TrainingDiagnostic:
            fit_calls.append((self.method, features.tobytes(), targets.tobytes()))
            if fail and self.method == "pc":
                raise RuntimeError("native fixture stopped")
            self.completed_updates += 1
            self.training_examples += len(features)
            assert (targets < 5).all() if self.completed_updates <= 12 else (targets >= 5).all()
            return TrainingDiagnostic("fixture", 0.5)

        def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
            assert len(fit_calls) == 96
            score_calls.append(self.method)
            return np.full((len(features), 10), 0.1)

    monkeypatch.setattr(study, "read_idx", read)
    monkeypatch.setattr(study, "TorchFeatureLearner", Learner)
    monkeypatch.setattr(
        study,
        "require_torch",
        lambda: SimpleNamespace(__version__="fixture", set_num_threads=print),
    )
    assert study.main(["--describe"]) == 0
    assert json.loads(capsys.readouterr().out)["official_test_opened"] is False
    assert not opens
    destination = tmp_path / "report.json"
    args = ["--source-directory", str(tmp_path), "--output", str(destination)]
    assert study.main(args) == int(fail)
    report = json.loads(destination.read_text(encoding="utf8"))
    assert opens == [study.IMAGES.name, study.LABELS.name]
    train_ids = {i for batch in report["training_row_ids"] for i in batch}
    dev_ids = set(report["development_row_ids"]["old"] + report["development_row_ids"]["new"])
    assert len(train_ids) == 720 and len(dev_ids) == 200 and train_ids.isdisjoint(dev_ids)
    if fail:
        assert report["status"] == "incomplete"
        assert report["arms"]["pc"]["work"]["training_calls_attempted"] == 1
        assert report["arms"]["pc"]["work"]["training_calls_completed"] == 0
        assert len(fit_calls) == 25
        assert not score_calls
        return
    assert report["status"] == "complete"
    assert report["pc_neutral_exact_probability_and_loss_parity"]
    for i, method in enumerate(study.METHODS):
        calls = fit_calls[i * 24 : (i + 1) * 24]
        assert [name for name, _, _ in calls] == [method] * 24
        assert [call[1:] for call in calls] == [call[1:] for call in fit_calls[:24]]
        assert report["arms"][method]["work"]["development_calls_completed"] == 6
        assert report["arms"][method]["work"]["training_rows_completed"] == 720
    assert len(score_calls) == 24
