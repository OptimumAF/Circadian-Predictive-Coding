"""Offline fixed-view CPU fixture. No training, external inputs or persistent cache."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from time import perf_counter_ns
from typing import Any

from scripts.fixed_feature_identity import View, checked_bank, identity
from src.app.matched_feature_timing import FeatureTiming
from src.app.matched_head_benchmark import FeatureBatches, _hash_batches, _materialize_role_features
from src.shared.torch_runtime import require_torch

Row = dict[str, Any]


@contextmanager
def _charge(row: Row, field: str):
    start = perf_counter_ns()
    try:
        yield
    finally:
        row[field] += perf_counter_ns() - start


def _materialize(
    torch: Any, backbone: Any, batches: FeatureBatches, view: View, row: Row, stages: bool
) -> FeatureBatches:
    row["attempts"] += 1
    timer = FeatureTiming() if stages else None
    try:
        with _charge(row, "materialize_ns"):
            bank = _materialize_role_features(
                torch, backbone, batches, torch.device("cpu"), view.seed, timing=timer
            )
            row["materializations"] += 1
    finally:
        if timer is not None:
            observation = timer.snapshot()
            row.setdefault("stages", []).append(dict(role=view.role, seed=view.seed, **observation))
    if timer is not None and (
        observation["batches"] != 1
        or observation["examples"] != 8
        or observation["input_bytes"] != 6144
        or observation["feature_bytes"] != 128
        or observation["label_bytes"] != 64
        or observation["stages"]["forward"]["returns"] != 1
        or observation["stages"]["load"]["exhausted"] != 1
    ):
        raise ValueError("incomplete stage observation")
    return bank


def _verify(torch: Any, bank: FeatureBatches, labels: Any) -> str:
    ((features, targets),) = bank
    if (
        features.shape != (8, 4)
        or features.dtype != torch.float32
        or features.device.type != "cpu"
        or features.requires_grad
        or not torch.isfinite(features).all()
        or targets.dtype != torch.long
        or not torch.equal(targets, labels)
    ):
        raise ValueError("output mismatch")
    return _hash_batches(bank)


def _compare(torch: Any, report: Row, stages: bool) -> None:
    torch.random.default_generator.manual_seed(745)
    backbone = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(192, 4))
    backbone.requires_grad_(False).eval()
    inputs = {}
    for index, role in enumerate(("train", "guard", "validation")):
        view = View(role, "uint8-range divided by 255 v1", "none", 101 + index)
        pixels = (torch.arange(8 * 192) + 37 * index) % 256
        images = pixels.to(torch.float32).reshape(8, 3, 8, 8) / 255
        labels = (torch.arange(8) + index) % 4
        batches = ((images, labels),)
        inputs[view] = (batches, identity(backbone, batches, view))

    reference: dict[str, str] = {}
    report["outputs"] = reference
    report["identities"] = {v.role: digest for v, (_, digest) in inputs.items()}
    for arm in ("recompute", "reuse"):
        cache: dict[str, tuple[FeatureBatches, str]] = {}
        row: Row = dict(
            attempts=0,
            materializations=0,
            consumers=0,
            retained_bytes=0,
            materialize_ns=0,
            identity_ns=0,
            read_ns=0,
            verify_ns=0,
            elapsed_ns=0,
        )
        report[arm] = row
        with _charge(row, "elapsed_ns"):
            for _ in range(3):
                for view, (batches, expected) in inputs.items():
                    with _charge(row, "identity_ns"):
                        key = identity(backbone, batches, view)
                        if key != expected:
                            raise ValueError("view changed before consumption")
                    if key not in cache:
                        bank = _materialize(torch, backbone, batches, view, row, stages)
                        with _charge(row, "identity_ns"):
                            if identity(backbone, batches, view) != key:
                                raise ValueError("view changed during materialization")
                        if arm == "reuse":
                            with _charge(row, "verify_ns"):
                                # The ordinary CPU path can alias the original labels.
                                # Count independent storage for the retained bank.
                                stored = tuple((x.clone(), y.clone()) for x, y in bank)
                                cache[key] = (stored, _hash_batches(stored))
                                row["retained_bytes"] += sum(
                                    t.numel() * t.element_size() for pair in stored for t in pair
                                )
                    with _charge(row, "read_ns"):
                        if arm == "reuse":
                            bank = checked_bank(*cache[key])
                        digest = _verify(torch, bank, batches[0][1])
                    with _charge(row, "verify_ns"):
                        if digest != reference.setdefault(view.role, digest):
                            raise ValueError("output mismatch")
                        row["consumers"] += 1
        if row["consumers"] != 9 or row["materializations"] != (9 if arm == "recompute" else 3):
            raise ValueError("incomplete consumption")


def run(*, stages: bool = False) -> Row:
    report: Row = dict(status="incomplete", stages=stages)
    try:
        torch = require_torch()
        report["torch"] = str(torch.__version__)
        report["threads"] = torch.get_num_threads()
        if report["threads"] != 1:
            raise ValueError("fixture requires one CPU thread")
        with torch.random.fork_rng(devices=[]):
            _compare(torch, report, stages)
        report["status"] = "complete"
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"[:512]
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--stages", action="store_true", help="include nested feature stage timings"
    )
    args = parser.parse_args()
    with args.output.open("xb") as stream:
        report = run(stages=args.stages)
        raw = (json.dumps(report, allow_nan=False, indent=2) + "\n").encode()
        if len(raw) > 65536:
            raise ValueError("oversized measurement")
        stream.write(raw)
    return int(report["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
