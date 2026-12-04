"""Run a fixed native BP/PC/CPC wake comparison on fresh Fashion-MNIST rows."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray

from scripts.run_fashion_mnist_continual import (
    BATCHES_PER_PHASE,
    CLASSES,
    IMAGES,
    LABELS,
    SEED,
    SOURCE_URL,
    Row,
    Work,
    arrays,
    read_idx,
    select_rows,
    take_batch,
)
from src.adapters.torch_feature_learner import TorchFeatureLearner, TorchFeaturePolicy
from src.core.categorical_probability_scores import probability_scores
from src.shared.process_memory import ProcessRssSampler
from src.shared.torch_runtime import require_torch

METHODS = ("bp", "pc", "neutral_cpc", "gated_cpc")
WEIGHTS = ("weight_feature_hidden", "bias_hidden", "weight_hidden_output", "bias_output")
ROW_OFFSET = 10_000
MAX_SECONDS = 80
MAX_RSS = 1024**3
MAX_REPORT = 192 * 1024


def policy(method: str) -> TorchFeaturePolicy:
    return TorchFeaturePolicy(
        method,
        16,
        24,
        SEED,
        learning_rate=0.03,
        inference_steps=2,
        inference_learning_rate=0.04,
        momentum=0.9,
        num_classes=CLASSES,
    )


def describe() -> dict[str, Any]:
    return {
        "protocol": "fashion_mnist_native_wake_arms_v1",
        "source_url": SOURCE_URL,
        "source_files": [asdict(IMAGES), asdict(LABELS)],
        "first_eligible_source_id": ROW_OFFSET,
        "projection": "average nonoverlapping 7x7 pixels into a 4x4 grid and divide by 255",
        "class_groups": [list(range(5)), list(range(5, 10))],
        "method_policies": [asdict(policy(method)) for method in METHODS],
        "seed": SEED,
        "train_dose_per_arm": {"updates": 24, "rows": 720, "old_rows": 240, "new_rows": 480},
        "development_per_group": 100,
        "development_only_after_fitting": True,
        "official_test_opened": False,
        "task_id_available": False,
        "class_mask_available": False,
        "probe_calls": 0,
        "final_calls": 0,
        "sleep_calls": 0,
        "replay_rows": 0,
        "max_seconds": MAX_SECONDS,
        "max_rss_bytes": MAX_RSS,
    }


def project_roster(
    images: NDArray[np.uint8], labels: NDArray[np.uint8]
) -> tuple[list[list[Row]], list[list[Row]]]:
    eligible_images, eligible_labels = images[ROW_OFFSET:], labels[ROW_OFFSET:]
    training, development = select_rows(eligible_images, eligible_labels)
    seen: set[bytes] = set()

    def convert(roster: list[list[Row]]) -> list[list[Row]]:
        projected = []
        for group in roster:
            converted = []
            for row in group:
                pixels = eligible_images[row.index]
                sums = pixels.reshape(4, 7, 4, 7).sum(axis=(1, 3), dtype=np.uint16).ravel()
                key = sums.tobytes()
                if key in seen:
                    raise ValueError("selected Fashion-MNIST rows share a 4x4 feature vector")
                seen.add(key)
                converted.append(Row(row.index + ROW_OFFSET, row.label, sums / 12495.0))
            projected.append(converted)
        return projected

    return convert(training), convert(development)


def prepare_batches(training: list[list[Row]]) -> list[list[Row]]:
    rng = np.random.default_rng(SEED)
    old = training[:5]
    new = training[5:]
    old_batches = [take_batch(old, tick) for tick in range(BATCHES_PER_PHASE)]
    new_batches = [
        take_batch(new, tick) + take_batch(new, tick + BATCHES_PER_PHASE)
        for tick in range(BATCHES_PER_PHASE)
    ]
    return [
        [rows[index] for index in rng.permutation(len(rows))] for rows in old_batches + new_batches
    ]


def run(directory: Path) -> dict[str, Any]:
    began = monotonic()
    memory = ProcessRssSampler(interval_seconds=0.01)
    report: dict[str, Any] = {
        "status": "incomplete",
        "reason": None,
        "protocol": describe(),
        "arms": {},
    }

    def guard() -> None:
        memory.sample()
        observed = memory.peak_bytes
        if observed is None or observed > MAX_RSS or monotonic() - began >= MAX_SECONDS:
            raise RuntimeError("native Fashion-MNIST time or sampled RSS limit exceeded")

    try:
        with memory:
            images = read_idx(directory, IMAGES, guard)
            labels = read_idx(directory, LABELS, guard)
            training, development = project_roster(images, labels)
            del images, labels
            batches = prepare_batches(training)
            groups = {
                "old": [row for per_class in development[:5] for row in per_class],
                "new": [row for per_class in development[5:] for row in per_class],
            }
            report["training_row_ids"] = [[row.index for row in batch] for batch in batches]
            report["development_row_ids"] = {
                group: [row.index for row in rows] for group, rows in groups.items()
            }
            guard()
            torch = require_torch()
            torch.set_num_threads(1)
            report["torch_version"] = str(torch.__version__)
            run_arms(batches, groups, report, guard)
            guard()
            report["status"] = "complete"
    except Exception as error:
        report.update(status="incomplete", reason=f"{type(error).__name__}: {error}"[:512])
    report["elapsed_seconds"] = monotonic() - began
    report["process_rss"] = asdict(memory.snapshot()) if memory.peak_bytes is not None else None
    if report["status"] == "complete" and (
        report["elapsed_seconds"] >= MAX_SECONDS
        or memory.peak_bytes is None
        or memory.peak_bytes > MAX_RSS
    ):
        report.update(
            status="incomplete", reason="native Fashion-MNIST terminal resource limit exceeded"
        )
    return report


def run_arms(
    batches: list[list[Row]],
    groups: dict[str, list[Row]],
    report: dict[str, Any],
    guard: Callable[[], None],
) -> None:
    checkpoints: dict[str, dict[str, TorchFeatureLearner]] = {}
    by_method: dict[str, Work] = {}
    exact_initial: tuple[bytes, ...] | None = None
    for method in METHODS:
        guard()
        work = by_method[method] = Work()
        arm: dict[str, Any] = {"training": [], "scores": {}, "work": asdict(work)}
        report["arms"][method] = arm
        began = monotonic()
        learner = TorchFeatureLearner(policy(method))
        state = learner.snapshot_state()
        current = tuple(state.head_state[key].numpy().tobytes() for key in WEIGHTS)
        if exact_initial is None:
            exact_initial = current
        if current != exact_initial:
            raise ValueError("native arms differ at initialization")
        arm["initial_parameter_sha256"] = sha256(b"".join(current)).hexdigest()
        saved = checkpoints[method] = {"initial": learner.fork()}
        for tick, rows in enumerate(batches, start=1):
            guard()
            work.training_calls_attempted += 1
            work.training_rows_attempted += len(rows)
            arm["work"] = asdict(work)
            diagnostic = learner.train_batch(*arrays(rows))
            work.training_calls_completed += 1
            work.training_rows_completed += len(rows)
            arm["training"].append(asdict(diagnostic))
            arm["work"] = asdict(work)
            if tick == BATCHES_PER_PHASE:
                saved["old_prefix"] = learner.fork()
        saved["endpoint"] = learner
        arm["training_seconds"] = monotonic() - began
        if (
            (learner.completed_updates, learner.training_examples) != (24, 720)
            or work.training_calls_completed != 24
            or work.training_rows_completed != 720
        ):
            raise ValueError("native training did not match the frozen dose")
        arm["native_training_scope"] = (
            {"cross_entropy_forward_calls": 24, "backward_calls": 24, "sgd_updates": 24}
            if method == "bp"
            else {"hidden_initializations": 24, "relaxation_steps": 48, "output_evaluations": 72}
        )

    pc_predictions: dict[tuple[str, str], bytes] = {}
    for method, saved in checkpoints.items():
        work = by_method[method]
        arm = report["arms"][method]
        began = monotonic()
        for stage, model in saved.items():
            scores: dict[str, Any] = {}
            arm["scores"][stage] = scores
            for group, rows in groups.items():
                guard()
                work.development_calls_attempted += 1
                work.development_rows_attempted += len(rows)
                arm["work"] = asdict(work)
                features, targets = arrays(rows)
                probabilities = model.predict(features)
                work.development_calls_completed += 1
                work.development_rows_completed += len(rows)
                arm["work"] = asdict(work)
                values = probabilities.tobytes()
                if method == "pc":
                    pc_predictions[stage, group] = values
                if method == "neutral_cpc" and pc_predictions[stage, group] != values:
                    raise ValueError("PC and neutral CPC predictions differ")
                scores[group] = probability_scores(probabilities, targets, CLASSES)
        arm["development_seconds"] = monotonic() - began
        if (work.development_calls_completed, work.development_rows_completed) != (6, 600):
            raise ValueError("native development did not match the frozen dose")
    if report["arms"]["pc"]["training"] != report["arms"]["neutral_cpc"]["training"]:
        raise ValueError("PC and neutral CPC native diagnostics differ")
    report["pc_neutral_exact_probability_and_loss_parity"] = True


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
            raise ValueError("native Fashion-MNIST report exceeds its fixed output limit")
        output.write(payload)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
