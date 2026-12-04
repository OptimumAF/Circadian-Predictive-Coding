"""Read the exact UCI OptDigits TRAIN file and construct fixed domain streams."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.app.coupled_attribution import AttributionBatch


SOURCE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tra"
SOURCE_BYTES = 563_639
SOURCE_SHA256 = "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd"
SOURCE_ROWS = 3_823
CLASSES = 10
FEATURE_COUNT = 64
PHASES = ("A", "B", "A_return")
BATCHES_PER_PHASE = 12
ROWS_PER_CLASS_PER_BATCH = 3
DEVELOPMENT_ROWS_PER_CLASS = 12
ORDER_SEED = 17


@dataclass(frozen=True)
class DevelopmentDigits:
    """One fixed, score-only development view of distinct raw training-file rows."""

    domain: str
    indices: tuple[int, ...]
    features: NDArray[np.float64]
    targets: NDArray[np.float64]


@dataclass(frozen=True)
class OptDigitsStream:
    training: tuple[AttributionBatch, ...]
    development: tuple[DevelopmentDigits, DevelopmentDigits]
    raw_duplicate_rows: int


def _read_training_file(path: Path) -> bytes:
    if path.name != "optdigits.tra" or path.is_symlink():
        raise ValueError("an original UCI optdigits.tra path is required")
    if path.stat().st_size != SOURCE_BYTES:
        raise ValueError("UCI optdigits.tra size differs from the fixed TRAIN source")
    with path.open("rb") as handle:
        raw = handle.read(SOURCE_BYTES + 1)
    if len(raw) != SOURCE_BYTES or sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("UCI optdigits.tra bytes differ from the fixed TRAIN source")
    return raw


def _parse_rows(raw: bytes) -> NDArray[np.uint8]:
    raw_rows = raw.splitlines()
    if len(raw_rows) != SOURCE_ROWS:
        raise ValueError("the fixed UCI TRAIN source has the wrong row count")
    rows = np.empty((SOURCE_ROWS, FEATURE_COUNT + 1), dtype=np.uint8)
    for index, line in enumerate(raw_rows):
        cells = line.split(b",")
        if len(cells) != FEATURE_COUNT + 1 or any(not cell.isdigit() for cell in cells):
            raise ValueError(f"invalid UCI TRAIN row {index}")
        values = [int(cell) for cell in cells]
        if any(value > 16 for value in values[:-1]) or values[-1] >= CLASSES:
            raise ValueError(f"invalid UCI TRAIN pixel level or label at row {index}")
        rows[index] = values
    return rows


def _arrays(
    rows: NDArray[np.uint8], indices: tuple[int, ...], domain: str
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    selected = rows[list(indices)]
    pixels = selected[:, :FEATURE_COUNT].astype(np.float64) / 16.0
    if domain == "B":
        pixels = np.roll(pixels.reshape(-1, 8, 8), shift=2, axis=2).reshape(-1, FEATURE_COUNT)
    return pixels, selected[:, -1:].astype(np.float64)


def _split_rows(rows: NDArray[np.uint8]) -> OptDigitsStream:
    unique: set[bytes] = set()
    indices_by_label: list[list[int]] = [[] for _ in range(CLASSES)]
    for index, row in enumerate(rows):
        key = row[:-1].tobytes()
        if key not in unique:
            unique.add(key)
            indices_by_label[int(row[-1])].append(index)
    batch_count = len(PHASES) * BATCHES_PER_PHASE
    train_per_class = batch_count * ROWS_PER_CLASS_PER_BATCH
    if any(
        len(indices) < train_per_class + 2 * DEVELOPMENT_ROWS_PER_CLASS
        for indices in indices_by_label
    ):
        raise ValueError("UCI TRAIN source has insufficient distinct rows for the fixed rosters")

    rng = np.random.default_rng(ORDER_SEED)
    training = []
    training_pixels: set[bytes] = set()
    for tick in range(batch_count):
        phase = PHASES[tick // BATCHES_PER_PHASE]
        start = tick * ROWS_PER_CLASS_PER_BATCH
        grouped = [
            index
            for rows_for_label in indices_by_label
            for index in rows_for_label[start : start + ROWS_PER_CLASS_PER_BATCH]
        ]
        indices = tuple(grouped[int(i)] for i in rng.permutation(len(grouped)))
        features, targets = _arrays(rows, indices, phase)
        training_pixels.update(pixel.tobytes() for pixel in features)
        training.append(
            AttributionBatch(
                "train",
                phase,
                tuple(f"optdigits.tra:{i}" for i in indices),
                features,
                targets,
                num_classes=CLASSES,
            )
        )

    def development(domain: str, start: int) -> DevelopmentDigits:
        indices = tuple(
            index
            for rows_for_label in indices_by_label
            for index in rows_for_label[start : start + DEVELOPMENT_ROWS_PER_CLASS]
        )
        features, targets = _arrays(rows, indices, domain)
        if any(pixel.tobytes() in training_pixels for pixel in features):
            raise ValueError(
                "development pixels duplicate model-visible TRAIN after transformation"
            )
        return DevelopmentDigits(domain, indices, features, targets)

    return OptDigitsStream(
        tuple(training),
        (
            development("A", train_per_class),
            development("B", train_per_class + DEVELOPMENT_ROWS_PER_CLASS),
        ),
        len(rows) - len(unique),
    )


def read_optdigits_stream(path: Path) -> OptDigitsStream:
    return _split_rows(_parse_rows(_read_training_file(path)))
