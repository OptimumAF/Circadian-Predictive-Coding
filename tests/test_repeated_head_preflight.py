"""Use sealed, scripted requests to check admission before any final-role work."""

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from src.app import isolated_head_memory as isolated
from src.app import matched_head_benchmark as matched
from src.app import matched_head_tuning as tuning
from src.app import repeated_head_confirmation as repeated
from src.app.resnet50_benchmark import ResNet50BenchmarkConfig


def _manifest(**changes: Any) -> repeated.RepeatedConfirmationManifest:
    base = ResNet50BenchmarkConfig(
        backprop_freeze_backbone=True,
        target_accuracy=None,
        device="cpu",
        circadian_force_sleep=True,
        circadian_sleep_warmup_steps=0,
        circadian_max_hidden_dim=384,
    )
    config = replace(base, **changes)
    manifest = repeated.RepeatedConfirmationManifest(
        protocol_id=repeated.CONFIRMATION_MANIFEST_PROTOCOL,
        source_selection_protocol_id=tuning.MATCHED_HEAD_VALIDATION_SELECTION_PROTOCOL,
        source_selection_digest="a" * 64,
        selection_seeds=(47,),
        confirmation_seeds=(53, 59, 61),
        base_config=config,
        selected_heads=tuple(
            repeated.SelectedHeadConfiguration(head, "selected", config)
            for head in tuning.HEAD_NAMES
        ),
        metric_names=repeated.METRIC_NAMES,
        scopes=repeated.CONFIRMATION_SCOPES,
        wall_time_budget_seconds=0.05,
        wall_time_epoch_cap=1000,
        manifest_digest="",
    )
    return replace(manifest, manifest_digest=repeated._manifest_digest(manifest))


@pytest.fixture(autouse=True)
def refuse_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("An execution scope started before admission")

    monkeypatch.setattr(matched, "_build_benchmark_loaders", unexpected)
    monkeypatch.setattr(tuning, "run_matched_head_tuning", unexpected)
    monkeypatch.setattr(matched, "run_three_head_fixed_feature_wall_time_benchmark", unexpected)
    monkeypatch.setattr(isolated, "_run_one_head_process", unexpected)


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"dataset_name": "cifar100", "num_classes": 100}, "synthetic or local CIFAR-10"),
        ({"dataset_name": "cifar10", "dataset_download": True}, "implicit download"),
        ({"dataset_num_workers": 1}, "zero data workers"),
        ({"device": "auto"}, "explicit cpu or cuda"),
    ],
)
def test_rejects_unsupported_memory_scope_before_fixed_data(changes, reason):
    with pytest.raises(ValueError, match=reason):
        repeated.run_repeated_confirmation(_manifest(**changes))


@pytest.mark.parametrize("missing", ["data_batch_1", "test_batch"])
def test_requires_both_local_cache_markers_at_execution(tmp_path: Path, missing: str):
    cache = tmp_path / "cifar-10-batches-py"
    cache.mkdir()
    for name in ("data_batch_1", "test_batch"):
        if name != missing:
            (cache / name).touch()
    manifest = _manifest(
        dataset_name="cifar10", dataset_download=False, dataset_data_root=str(tmp_path)
    )
    restored = repeated.restore_confirmation_manifest(asdict(manifest))
    with pytest.raises(FileNotFoundError, match="cache missing"):
        repeated.run_repeated_confirmation(restored)


def test_digest_refusal_precedes_local_cache_probe(tmp_path: Path):
    manifest = _manifest(
        dataset_name="cifar10", dataset_download=False, dataset_data_root=str(tmp_path)
    )
    with pytest.raises(ValueError, match="changed after freezing"):
        repeated.run_repeated_confirmation(replace(manifest, manifest_digest="invalid"))


@pytest.mark.parametrize("dataset", ["synthetic", "cifar10"])
def test_admitted_manifest_reaches_fixed_data_with_original_seeds(monkeypatch, tmp_path, dataset):
    if dataset == "cifar10":
        cache = tmp_path / "cifar-10-batches-py"
        cache.mkdir()
        (cache / "data_batch_1").touch()
        (cache / "test_batch").touch()
    manifest = _manifest(
        dataset_name=dataset, dataset_download=False, dataset_data_root=str(tmp_path)
    )

    class FixedDataReached(Exception):
        pass

    def fixed_data(config, candidates, *, seeds, candidates_per_head):
        assert config == manifest.base_config
        assert seeds == manifest.confirmation_seeds
        assert candidates == repeated._candidate_map(manifest.selected_heads)
        assert candidates_per_head == 1
        raise FixedDataReached

    monkeypatch.setattr(tuning, "run_matched_head_tuning", fixed_data)
    with pytest.raises(FixedDataReached):
        repeated.run_repeated_confirmation(manifest)


def test_isolated_worker_rechecks_cache_after_early_admission(tmp_path: Path, monkeypatch):
    config = _manifest(
        dataset_name="cifar10", dataset_download=False, dataset_data_root=str(tmp_path)
    ).base_config
    cache = tmp_path / "cifar-10-batches-py"
    cache.mkdir()
    (cache / "data_batch_1").touch()
    (cache / "test_batch").touch()
    assert (
        isolated.preflight_isolated_memory(config, timeout_seconds=60.0)
        == isolated.PROCESS_ISOLATED_CIFAR_MEMORY_PROTOCOL
    )
    original = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda path: path.name != "test_batch" and original(path))
    with pytest.raises(FileNotFoundError, match="cache missing"):
        isolated.run_process_isolated_fixed_width_memory(config)
