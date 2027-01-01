"""Offline preflight and evidence checks for a prospective CIFAR-100 memory scope.

There is no executor or publication path here. A digest checks a declaration for
drift; it cannot authenticate a study or authorize access to held-out examples.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from src.app import isolated_head_memory as isolated
from src.app import matched_head_benchmark as matched
from src.app import matched_head_tuning as tuning
from src.app import repeated_head_confirmation as repeated
from src.app.resnet50_benchmark import ResNet50BenchmarkConfig
from src.infra.vision_datasets import VisionDataLoaders, _UnavailableFinalTestLoader, _hash_splits

CIFAR100_MEMORY_PROTOCOL = "vision_three_head_fixed_width_cifar100_process_memory_v3"


@dataclass(frozen=True)
class Cifar100MemoryPlan:
    protocol_id: str
    manifest_digest: str
    timeout_seconds: float
    seed_configs: tuple[ResNet50BenchmarkConfig, ...]


def _declared_plan(
    manifest: repeated.RepeatedConfirmationManifest, protocol_id: str
) -> Cifar100MemoryPlan:
    if protocol_id != CIFAR100_MEMORY_PROTOCOL:
        raise ValueError("CIFAR-100 requires the dedicated v3 memory protocol")
    repeated._validate_manifest(manifest)
    if (
        not isinstance(manifest.source_selection_digest, str)
        or len(manifest.source_selection_digest) != 64
        or any(value not in "0123456789abcdef" for value in manifest.source_selection_digest)
    ):
        raise ValueError("CIFAR-100 needs a canonical selection digest")
    config = repeated._combine_selected_config(manifest)
    if (
        config.dataset_name != "cifar100"
        or type(config.num_classes) is not int
        or config.num_classes != 100
    ):
        raise ValueError("CIFAR-100 memory requires exactly 100 classes")
    if config.backprop_freeze_backbone is not True or config.backbone_weights != "none":
        raise ValueError("CIFAR-100 memory requires a frozen random backbone")
    if config.device not in {"cpu", "cuda"}:
        raise ValueError("CIFAR-100 memory requires an explicit cpu or cuda device")
    if (
        config.dataset_download is not False
        or type(config.dataset_num_workers) is not int
        or config.dataset_num_workers != 0
    ):
        raise ValueError("CIFAR-100 memory requires no downloads and zero workers")
    return Cifar100MemoryPlan(
        protocol_id,
        manifest.manifest_digest,
        repeated.MEMORY_TIMEOUT_SECONDS,
        tuple(replace(config, seed=seed) for seed in manifest.confirmation_seeds),
    )


def _check_markers(config: ResNet50BenchmarkConfig) -> None:
    root = Path(config.dataset_data_root)
    if not root.is_absolute() or root.anchor.startswith(("//", "\\\\")):
        raise ValueError("CIFAR-100 preflight needs an explicit local cache root")
    cache = root / "cifar-100-python"
    for name in ("train", "test", "meta"):
        if cache.is_symlink() or (cache / name).is_symlink() or not (cache / name).is_file():
            raise FileNotFoundError(f"CIFAR-100 cache marker missing: {name}")


def preflight_cifar100_memory(
    manifest: repeated.RepeatedConfirmationManifest, *, protocol_id: str
) -> Cifar100MemoryPlan:
    """Inspect local marker metadata only after the frozen request passes validation."""
    plan = _declared_plan(manifest, protocol_id)
    _check_markers(plan.seed_configs[0])
    return plan


class _DevelopmentLoaderFactory(Protocol):
    def __call__(
        self, config: ResNet50BenchmarkConfig, *, include_final_test: bool
    ) -> VisionDataLoaders: ...


def review_worker_inputs(
    manifest: repeated.RepeatedConfirmationManifest,
    plan: Cifar100MemoryPlan,
    seed: int,
    head_name: str,
    *,
    build_loaders: _DevelopmentLoaderFactory,
) -> str:
    """Check an explicitly supplied loader adapter's role metadata without iterating it."""
    if repeated._digest(plan) != repeated._digest(_declared_plan(manifest, plan.protocol_id)):
        raise ValueError("CIFAR-100 plan changed after preflight")
    if (
        type(seed) is not int
        or seed not in manifest.confirmation_seeds
        or head_name not in isolated.HEAD_NAMES
    ):
        raise ValueError("Undeclared CIFAR-100 worker seed or head")
    config = plan.seed_configs[manifest.confirmation_seeds.index(seed)]
    _check_markers(config)
    # Worker setup must omit the final dataset itself, even with a sealed iterator.
    loaders = build_loaders(config, include_final_test=False)
    if (
        type(loaders.test_loader) is not _UnavailableFinalTestLoader
        or type(loaders.num_classes) is not int
        or loaders.num_classes != 100
        or set(loaders.sample_ids) != set(isolated.ROLES)
        or set(loaders.split_hashes) != set(isolated.ROLES)
        or loaders.split_hashes != _hash_splits(loaders.sample_ids)
    ):
        raise ValueError("CIFAR-100 development roles or identities changed")
    streams = (loaders.train_loader, loaders.guard_loader, loaders.validation_loader)
    if any(stream is None for stream in streams) or len({id(stream) for stream in streams}) != 3:
        raise ValueError("CIFAR-100 development loaders must be separate")
    expected_counts = {
        "train": config.dataset_train_subset_size,
        "guard": config.dataset_guard_subset_size,
        "validation": config.dataset_validation_subset_size,
    }
    seen: set[str] = set()
    for role in isolated.ROLES:
        ids = loaders.sample_ids[role]
        # Zero means all remaining train examples. A declared subset must not shrink.
        if not ids or (expected_counts[role] and len(ids) != expected_counts[role]):
            raise ValueError("CIFAR-100 development role count changed")
        for item in ids:
            index = item.removeprefix("cifar100/train/")
            if (
                index == item
                or not index.isascii()
                or not index.isdecimal()
                or (len(index) > 1 and index.startswith("0"))
                or item in seen
            ):
                raise ValueError("CIFAR-100 development identities must be distinct train rows")
            seen.add(item)
    train_rows = len(loaders.sample_ids["train"])
    return _role_digest(plan, seed, head_name, loaders.split_hashes, train_rows)


def _role_digest(
    plan: Cifar100MemoryPlan,
    seed: int,
    head_name: str,
    splits: Mapping[str, str],
    train_rows: int,
) -> str:
    # Matching reports can omit the same rows without changing the batch count.
    # Bind the reviewed population as well as the worker and split identities.
    return repeated._digest(
        (plan.protocol_id, plan.manifest_digest, seed, head_name, dict(splits), train_rows)
    )


def verify_cifar100_memory_evidence(
    manifest: repeated.RepeatedConfirmationManifest,
    plan: Cifar100MemoryPlan,
    fixed: tuning.MatchedHeadTuningResult,
    reports: tuple[isolated.ProcessIsolatedMemoryResult, ...],
    *,
    reviewed_roles: Mapping[tuple[int, str], str],
) -> None:
    """Pair supplied software records against the declaration without launching a study."""
    if repeated._digest(plan) != repeated._digest(
        _declared_plan(manifest, plan.protocol_id)
    ) or len(reports) != len(plan.seed_configs):
        raise ValueError("CIFAR-100 memory plan or seed coverage changed")
    expected = {
        (seed, name) for seed in manifest.confirmation_seeds for name in isolated.HEAD_NAMES
    }
    if reviewed_roles.keys() != expected:
        raise ValueError("CIFAR-100 worker role review coverage changed")
    repeated._verify_fixed_data(manifest, fixed)
    trials = {(row.seed, row.head_name): row for row in fixed.trials}
    children: set[int] = set()
    for config, memory in zip(plan.seed_configs, reports, strict=True):
        if (
            memory.protocol_id != plan.protocol_id
            or memory.source_protocol_id != config.protocol_id
            or memory.benchmark_track != matched.FROZEN_SHARED_REPRESENTATION_TRACK
            or memory.memory_scope != "setup_and_trainer_observed_process_rss"
            or repeated._digest(memory.config) != repeated._digest(config)
        ):
            raise ValueError("CIFAR-100 memory changed its protocol, seed or selected config")
        if not isinstance(memory.reports, dict):
            raise ValueError("CIFAR-100 memory requires a keyed head collection")
        isolated._verify_isolated_reports(memory.reports)
        repeated._verify_memory_evidence(fixed, config.seed, memory)
        train_rows = _verify_untimed_work(config, trials, memory.reports)
        for head in memory.reports.values():
            expected_roles = _role_digest(
                plan, config.seed, head.head_name, head.split_hashes, train_rows
            )
            if reviewed_roles[config.seed, head.head_name] != expected_roles:
                raise ValueError("CIFAR-100 split or untimed work differs from worker role review")
            if type(head.pid) is not int or head.pid <= 0 or head.pid in children:
                raise ValueError("CIFAR-100 needs a fresh worker for every seed and head")
            children.add(head.pid)
            _verify_observations(head, config)


def _verify_untimed_work(
    config: ResNet50BenchmarkConfig,
    trials: Mapping[tuple[int, str], tuning.HeadTuningTrial],
    reports: Mapping[str, isolated.IsolatedHeadMemoryReport],
) -> int:
    # Both callers train on complete epochs of the same frozen batches. The child
    # timeout rejects a missing result, unlike the separate wall-time comparison.
    epochs = config.epochs
    batch_size = config.batch_size
    rows = config.dataset_train_subset_size
    if (
        type(epochs) is not int
        or epochs <= 0
        or type(batch_size) is not int
        or batch_size <= 0
        or type(rows) is not int
        or rows < 0
    ):
        raise ValueError("CIFAR-100 untimed work requires integer epoch, batch and subset sizes")
    if rows == 0:
        # Infer the shared claim here. The caller checks it against the role review.
        samples = trials[config.seed, "backprop_mlp"].seen_samples
        if type(samples) is not int or samples <= 0 or samples % epochs:
            raise ValueError("CIFAR-100 untimed work requires whole training epochs")
        rows = samples // epochs
    batches = epochs * ((rows + batch_size - 1) // batch_size)
    steps = {
        "backprop_mlp": 0,
        "predictive_coding": config.predictive_inference_steps,
        "circadian_predictive_coding": config.circadian_inference_steps,
    }
    for name, report in reports.items():
        trial = trials[config.seed, name]
        if (
            type(trial.seed) is not int
            or type(trial.epochs_ran) is not int
            or trial.epochs_ran != epochs
        ):
            raise ValueError("CIFAR-100 untimed work changed the fixed seed or epoch count")
        expected = (rows * epochs, batches, batches * steps[name])
        for record in (trial, report):
            # Agreement alone can hide sleep work that neither baseline can perform.
            if name != "circadian_predictive_coding" and (
                type(record.sleep_attempts) is not int or record.sleep_attempts != 0
            ):
                raise ValueError(f"CIFAR-100 untimed work requires zero sleep attempts for {name}")
            work = (record.seen_samples, record.wake_batches, record.latent_relaxation_steps)
            if any(type(value) is not int for value in work) or work != expected:
                raise ValueError(f"CIFAR-100 untimed work differs for seed {config.seed}, {name}")
    return rows


def _verify_observations(
    head: isolated.IsolatedHeadMemoryReport, config: ResNet50BenchmarkConfig
) -> None:
    paid = (
        head.seen_samples,
        head.wake_batches,
        head.guard_examples_scored,
        head.feature_bytes,
        head.head_parameters,
        head.final_head_parameters,
        head.pretrain_rss_bytes,
    )
    if (
        any(type(value) is not int or value <= 0 for value in paid)
        or type(head.sleep_attempts) is not int
        or head.sleep_attempts < 0
        or (head.head_name == "circadian_predictive_coding" and head.sleep_attempts < 1)
    ):
        raise ValueError("CIFAR-100 memory omitted training, guard, sleep or capacity evidence")
    for start, peak, count in (
        (head.setup_rss_start_bytes, head.setup_rss_peak_observed_bytes, head.setup_rss_samples),
        (head.train_rss_start_bytes, head.train_rss_peak_observed_bytes, head.train_rss_samples),
    ):
        if (
            type(start) is not int
            or type(peak) is not int
            or type(count) is not int
            or not 0 < start <= peak
            or count < 1
        ):
            raise ValueError("CIFAR-100 requires sampled setup and training RSS")
    start = head.cuda_allocated_start_bytes
    peak = head.cuda_allocated_peak_bytes
    reserved = head.cuda_reserved_peak_bytes
    if config.device == "cuda":
        if (
            type(start) is not int
            or type(peak) is not int
            or type(reserved) is not int
            or not 0 <= start <= peak <= reserved
        ):
            raise ValueError("CIFAR-100 CUDA memory requires allocator telemetry")
    elif any(value is not None for value in (start, peak, reserved)):
        raise ValueError("CIFAR-100 CPU memory cannot claim CUDA allocator telemetry")
