import gzip
from hashlib import md5, sha256
import json
from collections.abc import Callable
from pathlib import Path
from struct import pack

import numpy as np
from numpy.typing import NDArray
import pytest

from scripts import run_fashion_mnist_continual as study
from src.core.learner_ports import TrainingDiagnostic


def fixture_source(
    directory: Path, header: bytes, payload: bytes, shape: tuple[int, ...]
) -> study.SourceFile:
    raw = gzip.compress(header + payload)
    path = directory / "train-fixture.gz"
    path.write_bytes(raw)
    return study.SourceFile(
        path.name,
        len(raw),
        md5(raw, usedforsecurity=False).hexdigest(),
        sha256(raw).hexdigest(),
        shape,
    )


def test_idx_requires_exact_header_payload_and_checksums(tmp_path: Path) -> None:
    header = bytes((0, 0, 8, 1)) + pack(">I", 2)
    source = fixture_source(tmp_path, header, b"\x02\x03", (2,))
    assert study.read_idx(tmp_path, source, lambda: None).tolist() == [2, 3]
    fixture_source(tmp_path, header, b"\x03\x02", (2,))
    with pytest.raises(ValueError, match="checksum mismatch"):
        study.read_idx(tmp_path, source, lambda: None)
    bad_header = fixture_source(tmp_path, header, b"\x02\x03", (3,))
    with pytest.raises(ValueError, match="IDX header"):
        study.read_idx(tmp_path, bad_header, lambda: None)
    bad_size = fixture_source(tmp_path, header, b"\x02\x03\x04", (2,))
    with pytest.raises(ValueError, match="payload length"):
        study.read_idx(tmp_path, bad_size, lambda: None)


def rows() -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    labels = np.tile(np.arange(10, dtype=np.uint8), 121)
    images = np.zeros((len(labels), 28, 28), dtype=np.uint8)
    ids = np.arange(len(labels))
    images[:, 0, 0] = ids % 256
    images[:, 0, 2] = ids // 256
    images[1] = images[0]
    return images, labels


def test_selection_rejects_projected_duplicates_across_classes() -> None:
    images, labels = rows()
    training, development = study.select_rows(images, labels)
    assert [len(group) for group in training] == [48] * 5 + [96] * 5
    assert [len(group) for group in development] == [20] * 10
    assert development[0][0].index == 0
    assert development[1][0].index == 11
    assert development[1][0].features[0] == 11 / 1020
    assert training[1][0].index == 211
    merged = [row for group in training + development for row in group]
    assert len({row.features.tobytes() for row in merged}) == 920
    labels[0] = 10
    with pytest.raises(ValueError, match="invalid Fashion-MNIST class"):
        study.select_rows(images, labels)


def test_public_entry_fits_before_development(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    images, labels = rows()
    opened: list[str] = []
    fitted: list[int] = []
    predicted: list[int] = []

    def read(
        directory: Path, source: study.SourceFile, guard: Callable[[], None]
    ) -> NDArray[np.uint8]:
        assert directory == tmp_path
        opened.append(source.name)
        return images if source == study.IMAGES else labels

    train_batch = study.PerceptronLearner.train_batch
    predict = study.predict_perceptron

    def train(
        self: study.PerceptronLearner,
        features: NDArray[np.float64],
        labels: NDArray[np.float64],
    ) -> TrainingDiagnostic:
        fitted.append(len(features))
        return train_batch(self, features, labels)

    def score(
        state: study.PerceptronSnapshot, features: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        assert len(fitted) == 36
        predicted.append(state.completed_updates)
        return predict(state, features)

    monkeypatch.setattr(study, "read_idx", read)
    monkeypatch.setattr(study.PerceptronLearner, "train_batch", train)
    monkeypatch.setattr(study, "predict_perceptron", score)
    assert study.main(["--describe"]) == 0
    assert json.loads(capsys.readouterr().out)["official_test_opened"] is False
    assert not opened
    output = tmp_path / "report.json"
    args = ["--source-directory", str(tmp_path), "--output", str(output)]
    assert study.main(args) == 0
    assert opened == [study.IMAGES.name, study.LABELS.name]
    assert fitted == [20] * 12 + [40] * 24
    assert predicted == [0, 0, 12, 12, 24, 24, 24, 24]
    report = json.loads(output.read_text(encoding="utf8"))
    assert report["status"] == "complete"
    assert report["work"]["training_rows_completed"] == 1200
    assert report["work"]["development_rows_completed"] == 800
    roster = report["training_roster"]
    prior = {index for entry in roster[:12] for index in entry["row_ids"]}
    for current, rehearsal in zip(roster[12::2], roster[13::2], strict=True):
        shared = set(current["row_ids"]) & set(rehearsal["row_ids"])
        replay = set(rehearsal["replay_row_ids"])
        assert len(shared) == len(replay) == 20
        assert replay <= prior
        assert replay.isdisjoint(current["row_ids"])
        prior -= replay
        assert [current["row_ids"].index(i) for i in shared] == [
            rehearsal["row_ids"].index(i) for i in shared
        ]
    assert not prior
    dev = set(report["development_row_ids"]["old"] + report["development_row_ids"]["new"])
    assert len(dev) == 200
    assert all(dev.isdisjoint(entry["row_ids"]) for entry in roster)
    with pytest.raises(FileExistsError):
        study.main(args)
    assert len(opened) == 2
