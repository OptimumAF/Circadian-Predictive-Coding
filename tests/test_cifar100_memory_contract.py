"""P6.6 literal CIFAR-100 contract controls. No datasets, workers or fitting."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.adapters import cifar100_memory_contract as prospective
from src.app import isolated_head_memory as isolated
from src.app import matched_head_benchmark as matched
from src.app import matched_head_tuning as tuning
from src.app import repeated_head_confirmation as repeated
from src.app.resnet50_benchmark import ResNet50BenchmarkConfig
from src.infra.vision_datasets import VisionDataLoaders, _UnavailableFinalTestLoader, _hash_splits
from test_repeated_head_identity import _memory
from test_repeated_head_ledger import _ledger

PROTOCOL = prospective.CIFAR100_MEMORY_PROTOCOL


@pytest.fixture(autouse=True)
def forbid_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("No dataset, model or process is admitted for this contract")

    monkeypatch.setattr(matched, "_build_benchmark_loaders", unexpected)
    monkeypatch.setattr(tuning, "run_matched_head_tuning", unexpected)
    monkeypatch.setattr(matched, "run_three_head_fixed_feature_wall_time_benchmark", unexpected)
    monkeypatch.setattr(isolated, "_run_one_head_process", unexpected)
    monkeypatch.setattr(isolated, "require_torch", unexpected)


def _manifest(root: Path, **changes: Any) -> repeated.RepeatedConfirmationManifest:
    template, _ = _ledger()
    base = replace(
        template.base_config,
        dataset_name="cifar100",
        num_classes=100,
        dataset_download=False,
        dataset_data_root=str(root),
        dataset_num_workers=0,
        backbone_weights="none",
        dataset_train_subset_size=32,
        dataset_guard_subset_size=16,
        dataset_validation_subset_size=16,
        dataset_test_subset_size=16,
        epochs=1,
        circadian_sleep_interval=1,
    )
    base = replace(base, **changes)
    heads = tuple(replace(item, config=base) for item in template.selected_heads)
    manifest = replace(template, base_config=base, selected_heads=heads)
    return replace(manifest, manifest_digest=repeated._manifest_digest(manifest))


def _markers(root: Path) -> None:
    cache = root / "cifar-100-python"
    cache.mkdir()
    for marker in ("train", "test", "meta"):
        (cache / marker).touch()


def _loaders(config: ResNet50BenchmarkConfig, *, include_final_test: bool) -> VisionDataLoaders:
    assert include_final_test is False
    assert config.dataset_download is False and config.num_classes == 100
    sizes = (
        config.dataset_train_subset_size or 32,
        config.dataset_guard_subset_size,
        config.dataset_validation_subset_size,
    )
    ids = {
        role: tuple(f"cifar100/train/{100 * offset + row}" for row in range(count))
        for offset, (role, count) in enumerate(zip(isolated.ROLES, sizes, strict=True))
    }
    return VisionDataLoaders(
        object(), object(), object(), _UnavailableFinalTestLoader(), 100, ids, _hash_splits(ids)
    )


def test_preflight_is_explicit_and_never_grants_a_legacy_launch(tmp_path: Path) -> None:
    _markers(tmp_path)
    manifest = _manifest(tmp_path)
    plan = prospective.preflight_cifar100_memory(manifest, protocol_id=PROTOCOL)
    assert plan.protocol_id != isolated.PROCESS_ISOLATED_CIFAR_MEMORY_PROTOCOL
    assert plan.timeout_seconds == repeated.MEMORY_TIMEOUT_SECONDS == 60.0
    assert tuple(row.seed for row in plan.seed_configs) == manifest.confirmation_seeds
    assert plan.manifest_digest == manifest.manifest_digest
    with pytest.raises(ValueError, match="synthetic or local CIFAR-10"):
        repeated.run_repeated_confirmation(manifest)
    with pytest.raises(ValueError, match="synthetic or local CIFAR-10"):
        isolated.run_process_isolated_fixed_width_memory(manifest.base_config)
    with pytest.raises(ValueError, match="protocol"):
        repeated.run_repeated_confirmation(replace(manifest, protocol_id=PROTOCOL))


@pytest.mark.parametrize(
    "changes",
    [
        {"dataset_name": "cifar10", "num_classes": 10},
        {"dataset_name": "synthetic"},
        {"num_classes": 10},
        {"num_classes": 100.0},
        {"device": "auto"},
        {"dataset_download": True},
        {"dataset_download": 0},
        {"dataset_num_workers": 1},
        {"dataset_num_workers": False},
        {"backbone_weights": "imagenet"},
        {"backprop_freeze_backbone": False},
        {"dataset_data_root": "relative"},
    ],
)
def test_no_cache_probe_for_unadmitted_request(
    tmp_path: Path, changes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "is_file", lambda _: pytest.fail("premature cache probe"))
    with pytest.raises(ValueError):
        prospective.preflight_cifar100_memory(_manifest(tmp_path, **changes), protocol_id=PROTOCOL)


def test_no_cache_probe_for_stale_digest_or_wrong_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    monkeypatch.setattr(Path, "is_file", lambda _: pytest.fail("premature cache probe"))
    with pytest.raises(ValueError, match="freezing"):
        prospective.preflight_cifar100_memory(
            replace(manifest, manifest_digest="bad"), protocol_id=PROTOCOL
        )
    for old in (
        isolated.PROCESS_ISOLATED_FIXED_WIDTH_MEMORY_PROTOCOL,
        isolated.PROCESS_ISOLATED_CIFAR_MEMORY_PROTOCOL,
    ):
        with pytest.raises(ValueError, match="v3"):
            prospective.preflight_cifar100_memory(manifest, protocol_id=old)


@pytest.mark.parametrize("marker", ["train", "test", "meta"])
def test_missing_marker_at_either_boundary_blocks_even_a_fake_loader(
    tmp_path: Path, marker: str
) -> None:
    manifest = _manifest(tmp_path)
    _markers(tmp_path)
    plan = prospective.preflight_cifar100_memory(manifest, protocol_id=PROTOCOL)
    path = tmp_path / "cifar-100-python" / marker
    path.rename(path.with_suffix(".gone"))
    with pytest.raises(FileNotFoundError, match=marker):
        prospective.preflight_cifar100_memory(manifest, protocol_id=PROTOCOL)
    with pytest.raises(FileNotFoundError, match=marker):
        prospective.review_worker_inputs(
            manifest,
            plan,
            53,
            isolated.HEAD_NAMES[0],
            build_loaders=lambda *_args, **_kw: pytest.fail("cache changed"),
        )


def test_worker_rechecks_frozen_settings_and_excludes_final_constructor(tmp_path: Path) -> None:
    _markers(tmp_path)
    manifest = _manifest(tmp_path)
    plan = prospective.preflight_cifar100_memory(manifest, protocol_id=PROTOCOL)
    seen = []

    def scripted(config: ResNet50BenchmarkConfig, *, include_final_test: bool) -> VisionDataLoaders:
        seen.append(config)
        return _loaders(config, include_final_test=include_final_test)

    for seed in manifest.confirmation_seeds:
        for name in isolated.HEAD_NAMES:
            prospective.review_worker_inputs(manifest, plan, seed, name, build_loaders=scripted)
    assert seen == [config for config in plan.seed_configs for _ in isolated.HEAD_NAMES]
    for proposal, seed, head in (
        (replace(plan, timeout_seconds=61), 53, isolated.HEAD_NAMES[0]),
        (replace(plan, manifest_digest="other"), 53, isolated.HEAD_NAMES[0]),
        (replace(plan, seed_configs=plan.seed_configs[::-1]), 53, isolated.HEAD_NAMES[0]),
        (plan, 47, isolated.HEAD_NAMES[0]),
        (plan, 53, "undeclared"),
    ):
        with pytest.raises(ValueError):
            prospective.review_worker_inputs(manifest, proposal, seed, head, build_loaders=scripted)
    assert len(seen) == 9


@pytest.mark.parametrize(
    "defect",
    [
        "live_test",
        "test_role",
        "test_ids",
        "aliased",
        "split",
        "overlap",
        "classes",
        "short",
        "uncanonical",
    ],
)
def test_review_refuses_changed_development_contract(defect: str, tmp_path: Path) -> None:
    _markers(tmp_path)
    manifest = _manifest(tmp_path)
    plan = prospective.preflight_cifar100_memory(manifest, protocol_id=PROTOCOL)

    def invalid(config: ResNet50BenchmarkConfig, *, include_final_test: bool) -> VisionDataLoaders:
        bank = _loaders(config, include_final_test=include_final_test)
        ids = dict(bank.sample_ids)
        if defect == "aliased":
            return replace(bank, guard_loader=bank.validation_loader)
        if defect == "split":
            return replace(bank, split_hashes={"train": "changed"})
        if defect == "live_test":
            return replace(bank, test_loader=object())
        if defect == "classes":
            return replace(bank, num_classes=10)
        if defect == "test_role":
            ids["test"] = ("cifar100/test/0",)
        if defect == "test_ids":
            ids["train"] = ("cifar100/test/0", *ids["train"][1:])
        if defect == "short":
            ids["train"] = ids["train"][:-1]
        if defect == "uncanonical":
            ids["train"] = ("cifar100/train/00", *ids["train"][1:])
        if defect == "overlap":
            ids["guard"] = ids["train"]
        return replace(bank, sample_ids=ids, split_hashes=_hash_splits(ids))

    with pytest.raises(ValueError, match="development"):
        prospective.review_worker_inputs(
            manifest, plan, 53, isolated.HEAD_NAMES[0], build_loaders=invalid
        )


def _reviews(
    manifest: repeated.RepeatedConfirmationManifest, plan: prospective.Cifar100MemoryPlan
) -> dict[tuple[int, str], str]:
    return {
        (seed, name): prospective.review_worker_inputs(
            manifest, plan, seed, name, build_loaders=_loaders
        )
        for seed in manifest.confirmation_seeds
        for name in isolated.HEAD_NAMES
    }


def _verify(
    manifest: repeated.RepeatedConfirmationManifest,
    plan: prospective.Cifar100MemoryPlan,
    fixed: tuning.MatchedHeadTuningResult,
    reports: tuple[isolated.ProcessIsolatedMemoryResult, ...],
) -> None:
    prospective.verify_cifar100_memory_evidence(
        manifest, plan, fixed, reports, reviewed_roles=_reviews(manifest, plan)
    )


def test_worker_split_checks_are_bound_even_when_all_supplied_heads_agree(tmp_path: Path) -> None:
    _markers(tmp_path)
    manifest = _manifest(tmp_path)
    plan = prospective.preflight_cifar100_memory(manifest, protocol_id=PROTOCOL)
    fixed, rows = _evidence(manifest, plan)
    reviewed = _reviews(manifest, plan)
    key = (manifest.confirmation_seeds[0], isolated.HEAD_NAMES[0])
    reviewed[key] = reviewed[manifest.confirmation_seeds[1], key[1]]
    with pytest.raises(ValueError, match="split"):
        prospective.verify_cifar100_memory_evidence(
            manifest, plan, fixed, rows, reviewed_roles=reviewed
        )
    del reviewed[key]
    with pytest.raises(ValueError, match="coverage"):
        prospective.verify_cifar100_memory_evidence(
            manifest, plan, fixed, rows, reviewed_roles=reviewed
        )


def _evidence(
    manifest: repeated.RepeatedConfirmationManifest,
    plan: prospective.Cifar100MemoryPlan,
    *,
    samples: int = 32,
    batches: int = 1,
    predictive_work: int = 10,
    circadian_work: int = 14,
) -> tuple[tuning.MatchedHeadTuningResult, tuple[isolated.ProcessIsolatedMemoryResult, ...]]:
    _, ledger = _ledger()
    selected = {item.head_name: item.config for item in manifest.selected_heads}
    relaxation = {
        "backprop_mlp": 0,
        "predictive_coding": predictive_work,
        "circadian_predictive_coding": circadian_work,
    }
    splits = dict(_loaders(manifest.base_config, include_final_test=False).split_hashes)
    features = {role: f"{role}-frozen" for role in isolated.ROLES}
    fixed = replace(
        ledger,
        base_config=manifest.base_config,
        attempts=tuple(
            replace(row, config=replace(selected[row.head_name], seed=row.seed))
            for row in ledger.attempts
        ),
        trials=tuple(
            replace(
                row,
                config=replace(selected[row.head_name], seed=row.seed),
                feature_hashes=features,
                split_hashes=splits,
                epochs_ran=manifest.base_config.epochs,
                seen_samples=samples,
                wake_batches=batches,
                latent_relaxation_steps=relaxation[row.head_name],
                sleep_attempts=int(row.head_name == "circadian_predictive_coding"),
            )
            for row in ledger.trials
        ),
    )
    memory = _memory()
    reports = []
    for index, config in enumerate(plan.seed_configs):
        heads = {
            name: replace(
                head,
                pid=2_000_001 + 3 * index + offset,
                backbone_hash="backbone",
                split_hashes=splits,
                feature_hashes=features,
                sleep_attempts=int(name == "circadian_predictive_coding"),
                seen_samples=samples,
                wake_batches=batches,
                latent_relaxation_steps=relaxation[name],
            )
            for offset, (name, head) in enumerate(memory.reports.items())
        }
        reports.append(
            replace(
                memory,
                protocol_id=PROTOCOL,
                source_protocol_id=config.protocol_id,
                config=config,
                reports=heads,
            )
        )
    return fixed, tuple(reports)


@pytest.mark.parametrize("side", ["fixed", "isolated", "both"])
@pytest.mark.parametrize(
    ("name", "changes"),
    [
        ("backprop_mlp", {"seen_samples": 33}),
        ("backprop_mlp", {"wake_batches": 2}),
        ("backprop_mlp", {"latent_relaxation_steps": 1}),
        ("predictive_coding", {"latent_relaxation_steps": 0}),
        ("circadian_predictive_coding", {"latent_relaxation_steps": 10}),
        ("predictive_coding", {"seen_samples": 32.0}),
        ("predictive_coding", {"wake_batches": True}),
        ("backprop_mlp", {"latent_relaxation_steps": False}),
        ("circadian_predictive_coding", {"latent_relaxation_steps": 14.0}),
        ("backprop_mlp", {"sleep_attempts": 1}),
        ("predictive_coding", {"sleep_attempts": 1}),
        ("backprop_mlp", {"sleep_attempts": False}),
        ("predictive_coding", {"sleep_attempts": 0.0}),
    ],
)
def test_untimed_rejects_changed_work(
    tmp_path: Path, side: str, name: str, changes: dict[str, Any]
) -> None:
    _markers(tmp_path)
    manifest = _manifest(tmp_path)
    plan = prospective.preflight_cifar100_memory(manifest, protocol_id=PROTOCOL)
    fixed, rows = _evidence(manifest, plan)
    if side != "isolated":
        fixed = replace(
            fixed,
            trials=tuple(
                replace(row, **changes) if (row.seed, row.head_name) == (59, name) else row
                for row in fixed.trials
            ),
        )
    if side != "fixed":
        heads = dict(rows[1].reports)
        heads[name] = replace(heads[name], **changes)
        rows = (rows[0], replace(rows[1], reports=heads), rows[2])
    with pytest.raises(ValueError, match="untimed work"):
        _verify(manifest, plan, fixed, rows)


@pytest.mark.parametrize("changes", [{"epochs_ran": 2}, {"epochs_ran": True}, {"seed": 53.0}])
def test_untimed_fixed_identity(tmp_path: Path, changes: dict[str, Any]) -> None:
    _markers(tmp_path)
    manifest = _manifest(tmp_path)
    plan = prospective.preflight_cifar100_memory(manifest, protocol_id=PROTOCOL)
    fixed, rows = _evidence(manifest, plan)
    first, *rest = fixed.trials
    changed = replace(fixed, trials=(replace(first, **changes), *rest))
    with pytest.raises(ValueError, match="untimed work"):
        _verify(manifest, plan, changed, rows)


def test_untimed_selected_steps_and_partial_batches(tmp_path: Path) -> None:
    _markers(tmp_path)
    manifest = _manifest(tmp_path, dataset_train_subset_size=33, epochs=2)
    bp, pc, cpc = manifest.selected_heads
    pc = replace(pc, config=replace(pc.config, predictive_inference_steps=3))
    cpc = replace(cpc, config=replace(cpc.config, circadian_inference_steps=5))
    manifest = replace(manifest, selected_heads=(bp, pc, cpc))
    manifest = replace(manifest, manifest_digest=repeated._manifest_digest(manifest))
    plan = prospective.preflight_cifar100_memory(manifest, protocol_id=PROTOCOL)
    fixed, rows = _evidence(
        manifest, plan, samples=66, batches=4, predictive_work=12, circadian_work=20
    )
    _verify(manifest, plan, replace(fixed, trials=fixed.trials[::-1]), rows)


def test_untimed_remaining_rows_share_whole_epochs(tmp_path: Path) -> None:
    _markers(tmp_path)
    manifest = _manifest(tmp_path, dataset_train_subset_size=0, epochs=2)
    plan = prospective.preflight_cifar100_memory(manifest, protocol_id=PROTOCOL)
    fixed, rows = _evidence(
        manifest, plan, samples=64, batches=2, predictive_work=20, circadian_work=28
    )
    _verify(manifest, plan, fixed, rows)
    for samples in (63, 66):
        changed, workers = _evidence(
            manifest, plan, samples=samples, batches=2, predictive_work=20, circadian_work=28
        )
        with pytest.raises(ValueError, match="untimed work"):
            _verify(manifest, plan, changed, workers)


@pytest.mark.parametrize(
    ("reviewed", "samples", "batches", "predictive", "circadian", "complete"),
    [
        (32, 62, 2, 20, 28, False),  # Both scopes omit one row each epoch.
        (31, 62, 2, 20, 28, True),  # Same work is complete for a smaller population.
        (31, 64, 2, 20, 28, False),
        (33, 66, 4, 40, 56, True),  # The last partial batch belongs to each epoch.
        (33, 68, 4, 40, 56, False),
        (34, 66, 4, 40, 56, False),
    ],
)
def test_whole_epoch_claims_must_match_the_reviewed_remainder_even_with_equal_batches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reviewed: int,
    samples: int,
    batches: int,
    predictive: int,
    circadian: int,
    complete: bool,
) -> None:
    _markers(tmp_path)
    manifest = _manifest(tmp_path, dataset_train_subset_size=0, epochs=2)
    plan = prospective.preflight_cifar100_memory(manifest, protocol_id=PROTOCOL)
    original = _loaders

    def remaining(
        config: ResNet50BenchmarkConfig, *, include_final_test: bool
    ) -> VisionDataLoaders:
        # Vary only the invented role IDs. Both ledgers and the worker reviews
        # share their hashes, independently of the samples claimed by each head.
        assert config.dataset_train_subset_size == 0
        layout = replace(config, dataset_train_subset_size=reviewed)
        return original(layout, include_final_test=include_final_test)

    monkeypatch.setattr(f"{__name__}._loaders", remaining)
    fixed, rows = _evidence(
        manifest,
        plan,
        samples=samples,
        batches=batches,
        predictive_work=predictive,
        circadian_work=circadian,
    )
    if complete:
        _verify(manifest, plan, fixed, rows)
    else:
        with pytest.raises(ValueError, match="untimed work"):
            _verify(manifest, plan, fixed, rows)


def test_untimed_changed_child_rows(tmp_path: Path) -> None:
    _markers(tmp_path)
    manifest = _manifest(tmp_path)
    plan = prospective.preflight_cifar100_memory(manifest, protocol_id=PROTOCOL)
    fixed, rows = _evidence(manifest, plan)
    heads = dict(rows[-1].reports)
    heads["predictive_coding"] = replace(heads["predictive_coding"], seen_samples=31)
    with pytest.raises(ValueError, match="untimed work"):
        _verify(manifest, plan, fixed, (*rows[:-1], replace(rows[-1], reports=heads)))


def test_paired_records_are_offline_and_cannot_upgrade_legacy_publication(tmp_path: Path) -> None:
    _markers(tmp_path)
    manifest = _manifest(tmp_path)
    plan = prospective.preflight_cifar100_memory(manifest, protocol_id=PROTOCOL)
    fixed, rows = _evidence(manifest, plan)
    _verify(manifest, plan, fixed, rows)
    with pytest.raises(ValueError, match="synthetic or local CIFAR-10"):
        repeated._verify_memory_pair(fixed, manifest.confirmation_seeds[0], rows[0])
    with pytest.raises(ValueError, match="coverage"):
        _verify(manifest, plan, fixed, rows[1:])
    with pytest.raises(ValueError, match="config"):
        _verify(manifest, plan, fixed, rows[::-1])
    with pytest.raises(ValueError, match="config"):
        _verify(
            manifest,
            plan,
            fixed,
            (
                replace(rows[0], config=replace(rows[0].config, backprop_learning_rate=0.8)),
                *rows[1:],
            ),
        )
    with pytest.raises(ValueError, match="protocol"):
        _verify(
            manifest,
            plan,
            fixed,
            (
                replace(rows[0], protocol_id=isolated.PROCESS_ISOLATED_CIFAR_MEMORY_PROTOCOL),
                *rows[1:],
            ),
        )
    with pytest.raises(AssertionError, match="attempts"):
        _verify(manifest, plan, replace(fixed, attempts=fixed.attempts[:-1]), rows)


@pytest.mark.parametrize(
    "changes",
    [
        {"head_name": "predictive_coding"},
        {"pid": 2_000_001},
        {"pid": 0},
        {"feature_hashes": {"test": "forbidden"}},
        {"backbone_hash": "replaced"},
        {"initial_head_hash": "other"},
        {"trained_head_hash": ""},
        {"feature_bytes": 0},
        {"final_head_parameters": 300},
        {"pretrain_rss_bytes": None},
        {"setup_rss_samples": 0},
        {"train_rss_peak_observed_bytes": None},
        {"train_rss_peak_observed_bytes": 5},
        {"wake_batches": 0},
        {"wake_batches": True},
        {"seen_samples": float("nan")},
        {"cuda_reserved_peak_bytes": 200},
        {"guard_examples_scored": 0},
    ],
)
def test_report_cannot_claim_a_missing_or_mismatched_child(
    tmp_path: Path, changes: dict[str, Any]
) -> None:
    _markers(tmp_path)
    manifest = _manifest(tmp_path)
    plan = prospective.preflight_cifar100_memory(manifest, protocol_id=PROTOCOL)
    fixed, rows = _evidence(manifest, plan)
    heads = dict(rows[-1].reports)
    heads["backprop_mlp"] = replace(heads["backprop_mlp"], **changes)
    with pytest.raises((ValueError, AssertionError)):
        _verify(manifest, plan, fixed, (*rows[:-1], replace(rows[-1], reports=heads)))


def test_cuda_request_cannot_reuse_cpu_only_telemetry(tmp_path: Path) -> None:
    _markers(tmp_path)
    manifest = _manifest(tmp_path, device="cuda")
    plan = prospective.preflight_cifar100_memory(manifest, protocol_id=PROTOCOL)
    fixed, rows = _evidence(manifest, plan)
    with pytest.raises(ValueError, match="CUDA"):
        _verify(manifest, plan, fixed, rows)


def test_cuda_allocator_ranges_and_exact_configuration_types(tmp_path: Path) -> None:
    _markers(tmp_path)
    manifest = _manifest(tmp_path, device="cuda")
    plan = prospective.preflight_cifar100_memory(manifest, protocol_id=PROTOCOL)
    fixed, rows = _evidence(manifest, plan)
    observations = tuple(
        replace(
            row,
            reports={
                name: replace(
                    head,
                    cuda_allocated_start_bytes=100,
                    cuda_allocated_peak_bytes=200,
                    cuda_reserved_peak_bytes=300,
                )
                for name, head in row.reports.items()
            },
        )
        for row in rows
    )
    _verify(manifest, plan, fixed, observations)
    changed = dict(observations[0].reports)
    changed["backprop_mlp"] = replace(changed["backprop_mlp"], cuda_reserved_peak_bytes=150)
    with pytest.raises(ValueError, match="CUDA"):
        _verify(
            manifest, plan, fixed, (replace(observations[0], reports=changed), *observations[1:])
        )
    # Dataclass equality alone treats False and zero as equal.
    altered = replace(observations[0].config, dataset_num_workers=False)
    assert altered == observations[0].config
    with pytest.raises(ValueError, match="config"):
        _verify(
            manifest, plan, fixed, (replace(observations[0], config=altered), *observations[1:])
        )


def test_rehashed_invalid_selection_digest_is_not_confirmation_evidence(tmp_path: Path) -> None:
    _markers(tmp_path)
    changed = replace(_manifest(tmp_path), source_selection_digest="not-a-selection")
    changed = replace(changed, manifest_digest=repeated._manifest_digest(changed))
    with pytest.raises(ValueError, match="selection digest"):
        prospective.preflight_cifar100_memory(changed, protocol_id=PROTOCOL)
