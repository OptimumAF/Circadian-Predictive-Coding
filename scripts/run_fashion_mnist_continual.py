"""Compare fixed-budget conventional class-incremental policies on Fashion-MNIST."""

import argparse
from dataclasses import asdict, dataclass
import gzip
from hashlib import md5, sha256
import json
from pathlib import Path
from struct import pack
from time import monotonic
from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray

from src.adapters.perceptron_learner import PerceptronLearner
from src.core.categorical_perceptron import (
    PerceptronPolicy,
    PerceptronSnapshot,
    predict_perceptron,
)
from src.core.categorical_probability_scores import probability_scores
from src.shared.process_memory import ProcessRssSampler

SOURCE_URL = (
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/"
    "b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion"
)
SOURCE_ROWS = 60_000
CLASSES = 10
FEATURES = 196
BATCHES_PER_PHASE = 12
PER_CLASS_PER_BATCH = 4
DEV_PER_CLASS = 20
OLD_TRAIN_PER_CLASS = BATCHES_PER_PHASE * PER_CLASS_PER_BATCH
NEW_TRAIN_PER_CLASS = 2 * OLD_TRAIN_PER_CLASS
SEED = 17
MAX_SECONDS = 55
MAX_RSS = 256 * 1024**2
MAX_REPORT = 128 * 1024


@dataclass(frozen=True)
class SourceFile:
    name: str
    size: int
    md5: str
    sha256: str
    shape: tuple[int, ...]


IMAGES = SourceFile(
    "train-images-idx3-ubyte.gz",
    26_421_880,
    "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    (SOURCE_ROWS, 28, 28),
)
LABELS = SourceFile(
    "train-labels-idx1-ubyte.gz",
    29_515,
    "25c81989df183df01b3e8a0aad5dffbe",
    "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    (SOURCE_ROWS,),
)


@dataclass(frozen=True)
class Row:
    index: int
    label: int
    features: NDArray[np.float64]


@dataclass
class Work:
    training_calls_attempted: int = 0
    training_rows_attempted: int = 0
    training_calls_completed: int = 0
    training_rows_completed: int = 0
    replay_rows_attempted: int = 0
    replay_rows_completed: int = 0
    development_calls_attempted: int = 0
    development_rows_attempted: int = 0
    development_calls_completed: int = 0
    development_rows_completed: int = 0


def describe() -> dict[str, Any]:
    return {
        "protocol": "fashion_mnist_class_incremental_perceptron_v1",
        "source_url": SOURCE_URL,
        "source_files": [asdict(IMAGES), asdict(LABELS)],
        "classes_by_phase": [list(range(5)), list(range(5, 10))],
        "input": "fixed 2x2 pixel averages divided by 255",
        "output_classes": CLASSES,
        "task_id_available": False,
        "class_mask_available": False,
        "labels": "available when each training batch arrives",
        "seed": SEED,
        "batches_per_phase": BATCHES_PER_PHASE,
        "old_train_per_class": OLD_TRAIN_PER_CLASS,
        "new_train_per_class": NEW_TRAIN_PER_CLASS,
        "development_per_class": DEV_PER_CLASS,
        "membership": "first unique pooled pixels in source order, development first per class",
        "work": {
            "training_calls": 36,
            "training_rows": 1200,
            "old_replay_rows": 240,
            "development_calls": 8,
            "development_rows": 800,
        },
        "development_after_fitting": True,
        "official_test_opened": False,
        "probe_calls": 0,
        "final_calls": 0,
        "max_seconds": MAX_SECONDS,
        "max_rss_bytes": MAX_RSS,
    }


def read_idx(directory: Path, source: SourceFile, guard: Callable[[], None]) -> NDArray[np.uint8]:
    path = directory / source.name
    if path.is_symlink() or not path.is_file() or path.stat().st_size != source.size:
        raise ValueError(f"expected the exact regular TRAIN file {source.name}")
    md5_check, sha_check = md5(usedforsecurity=False), sha256()
    with path.open("rb") as raw:
        remaining = source.size
        while remaining:
            guard()
            block = raw.read(min(remaining, 1024**2))
            if not block:
                raise ValueError(f"short TRAIN file {source.name}")
            md5_check.update(block)
            sha_check.update(block)
            remaining -= len(block)
        if (
            raw.read(1)
            or md5_check.hexdigest() != source.md5
            or sha_check.hexdigest() != source.sha256
        ):
            raise ValueError(f"TRAIN checksum mismatch for {source.name}")
        raw.seek(0)
        with gzip.GzipFile(fileobj=raw) as archive:
            header = bytes((0, 0, 8, len(source.shape))) + pack(
                f">{len(source.shape)}I", *source.shape
            )
            if archive.read(len(header)) != header:
                raise ValueError(f"invalid IDX header for {source.name}")
            expected_bytes = int(np.prod(source.shape))
            payload = archive.read(expected_bytes + 1)
        if len(payload) != expected_bytes:
            raise ValueError(f"invalid IDX payload length for {source.name}")
        guard()
    return np.frombuffer(payload, dtype=np.uint8).reshape(source.shape)


def select_rows(
    images: NDArray[np.uint8], labels: NDArray[np.uint8]
) -> tuple[list[list[Row]], list[list[Row]]]:
    if np.any(labels >= CLASSES):
        raise ValueError("invalid Fashion-MNIST class label")
    targets = [
        DEV_PER_CLASS + (OLD_TRAIN_PER_CLASS if label < 5 else NEW_TRAIN_PER_CLASS)
        for label in range(CLASSES)
    ]
    selected: list[list[Row]] = [[] for _ in targets]
    remaining = sum(targets)
    seen: set[bytes] = set()
    for index, (image, target) in enumerate(zip(images, labels, strict=True)):
        label = int(target)
        if len(selected[label]) == targets[label]:
            continue
        pooled = image.reshape(14, 2, 14, 2).sum(axis=(1, 3), dtype=np.uint16).ravel()
        key = pooled.tobytes()
        if key in seen:
            continue
        seen.add(key)
        selected[label].append(Row(index, label, pooled.astype(np.float64) / 1020))
        remaining -= 1
        if not remaining:
            break
    if remaining:
        raise ValueError("insufficient distinct pooled Fashion-MNIST TRAIN rows")
    return [rows[DEV_PER_CLASS:] for rows in selected], [rows[:DEV_PER_CLASS] for rows in selected]


def take_batch(rows: list[list[Row]], tick: int) -> list[Row]:
    start = tick * PER_CLASS_PER_BATCH
    return [row for per_class in rows for row in per_class[start : start + PER_CLASS_PER_BATCH]]


def arrays(rows: list[Row]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    return np.stack([row.features for row in rows]), np.array(
        [[row.label] for row in rows], dtype=np.float64
    )


def run(directory: Path) -> dict[str, Any]:
    began = monotonic()
    memory = ProcessRssSampler(interval_seconds=0.01)
    work = Work()
    report: dict[str, Any] = {
        "status": "incomplete",
        "protocol": describe(),
        "training_roster": [],
        "scores": {},
        "reason": None,
    }

    def guard() -> None:
        memory.sample()
        observed = memory.peak_bytes
        if observed is None or observed > MAX_RSS or monotonic() - began >= MAX_SECONDS:
            raise RuntimeError("Fashion-MNIST time or sampled RSS limit exceeded")

    def train(
        name: str,
        learner: PerceptronLearner,
        rows: list[Row],
        permutation: NDArray[np.int64],
        replay: list[Row],
    ) -> None:
        guard()
        ordered = [rows[index] for index in permutation]
        replay_ids = [row.index for row in replay]
        record: dict[str, Any] = {
            "stage": name,
            "row_ids": [row.index for row in ordered],
            "replay_row_ids": replay_ids,
            "completed": False,
        }
        report["training_roster"].append(record)
        work.training_calls_attempted += 1
        work.training_rows_attempted += len(ordered)
        work.replay_rows_attempted += len(replay_ids)
        diagnostic = learner.train_batch(*arrays(ordered))
        work.training_calls_completed += 1
        work.training_rows_completed += len(ordered)
        work.replay_rows_completed += len(replay_ids)
        record.update(completed=True, mistakes=int(diagnostic.value))

    try:
        with memory:
            images = read_idx(directory, IMAGES, guard)
            labels = read_idx(directory, LABELS, guard)
            training, development = select_rows(images, labels)
            del images, labels
            old_dev = [row for per_class in development[:5] for row in per_class]
            new_dev = [row for per_class in development[5:] for row in per_class]
            report["development_row_ids"] = {
                "old": [row.index for row in old_dev],
                "new": [row.index for row in new_dev],
            }
            rng = np.random.default_rng(SEED)
            learner = PerceptronLearner(PerceptronPolicy(FEATURES, CLASSES))
            initial = learner.snapshot_state()
            for tick in range(BATCHES_PER_PHASE):
                rows = take_batch(training[:5], tick)
                train("old_prefix", learner, rows, rng.permutation(len(rows)), [])
            prefix = learner.snapshot_state()
            current, rehearsal = learner.fork(), learner.fork()
            for tick in range(BATCHES_PER_PHASE):
                primary = take_batch(training[5:], tick)
                extra = take_batch(training[5:], tick + BATCHES_PER_PHASE)
                replay = take_batch(training[:5], tick)
                permutation = rng.permutation(len(primary) + len(extra))
                train("new_current_only", current, primary + extra, permutation, [])
                train("new_with_rehearsal", rehearsal, primary + replay, permutation, replay)
            states: dict[str, PerceptronSnapshot] = {
                "initial": initial,
                "old_prefix": prefix,
                "new_current_only": current.snapshot_state(),
                "new_with_rehearsal": rehearsal.snapshot_state(),
            }
            if (
                learner.snapshot_state() != prefix
                or (work.training_calls_completed, work.training_rows_completed) != (36, 1200)
                or work.replay_rows_completed != 240
                or [(s.completed_updates, s.training_examples) for s in states.values()]
                != [(0, 0), (12, 240), (24, 720), (24, 720)]
            ):
                raise RuntimeError("training differed from the fixed dose")
            for name, state in states.items():
                scores: dict[str, dict[str, float]] = {}
                report["scores"][name] = scores
                for group, rows in (("old", old_dev), ("new", new_dev)):
                    guard()
                    features, targets = arrays(rows)
                    work.development_calls_attempted += 1
                    work.development_rows_attempted += len(rows)
                    predictions = predict_perceptron(state, features)
                    work.development_calls_completed += 1
                    work.development_rows_completed += len(rows)
                    scores[group] = probability_scores(predictions, targets, CLASSES)
            if (work.development_calls_completed, work.development_rows_completed) != (8, 800):
                raise RuntimeError("development differed from the fixed dose")
            guard()
            report["status"] = "complete"
    except Exception as error:
        report.update(status="incomplete", reason=f"{type(error).__name__}: {error}"[:512])
    report["work"] = asdict(work)
    report["elapsed_seconds"] = monotonic() - began
    report["process_rss"] = asdict(memory.snapshot()) if memory.peak_bytes is not None else None
    if report["status"] == "complete" and (
        report["elapsed_seconds"] >= MAX_SECONDS
        or memory.peak_bytes is None
        or memory.peak_bytes > MAX_RSS
    ):
        report.update(status="incomplete", reason="Fashion-MNIST terminal resource limit exceeded")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--source-directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.describe:
        if args.source_directory is not None or args.output is not None:
            parser.error("--describe accepts no source or output")
        print(json.dumps(describe(), indent=2))
        return 0
    if args.source_directory is None or args.output is None:
        parser.error("supply --source-directory and a new --output path")
    with args.output.open("x", encoding="utf8", newline="\n") as output:
        report = run(args.source_directory)
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if len(payload.encode("utf8")) > MAX_REPORT:
            raise ValueError("Fashion-MNIST report exceeds its fixed output limit")
        output.write(payload)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
