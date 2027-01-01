"""Pair literal scope rows without opening inputs, fitting heads or spawning workers."""

from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest

from src.app import isolated_head_memory as isolated
from src.app import matched_head_benchmark as matched
from src.app import matched_head_tuning as tuning
from src.app import repeated_head_confirmation as repeated
from src.app.resnet50_benchmark import ResNet50BenchmarkConfig


NAMES = ("backprop_mlp", "predictive_coding", "circadian_predictive_coding")
SEED = 59


def _fixed() -> tuning.MatchedHeadTuningResult:
    # Only the paired baseline and held-out role are needed at this boundary.
    trial = SimpleNamespace(
        seed=SEED,
        backbone_hash="bank",
        feature_hashes={"train": "train-features"},
        split_hashes={"train": "train-split"},
        initial_head_hash="initial",
        initial_trainable_parameters=200,
    )
    test = SimpleNamespace(
        seed=SEED, test_feature_hash="test-features", test_split_hash="test-split"
    )
    return cast(
        tuning.MatchedHeadTuningResult, SimpleNamespace(trials=(trial,), confirmations=(test,))
    )


def _wall() -> matched.ThreeHeadFixedFeatureResult:
    def head(name: str, kind: str, accuracy: float) -> matched.FixedFeatureHeadReport:
        return matched.FixedFeatureHeadReport(
            head_name=name,
            head_type=kind,
            benchmark_track=matched.FROZEN_SHARED_REPRESENTATION_TRACK,
            backbone_trainable=False,
            backbone_pretraining="none",
            total_parameters=300,
            epochs_ran=1,
            validation_accuracy=0.5,
            test_accuracy=accuracy,
            test_cross_entropy=0.8,
            train_seconds=5.1,
            seen_samples=32,
            trainable_parameters=200,
            stop_reason="deadline",
        )

    return matched.ThreeHeadFixedFeatureResult(
        protocol_id=matched.THREE_HEAD_FIXED_FEATURE_WALL_TIME_PROTOCOL,
        source_protocol_id="fixed",
        benchmark_track=matched.FROZEN_SHARED_REPRESENTATION_TRACK,
        backbone_trainable=False,
        backbone_pretraining="none",
        backbone_parameters=100,
        training_order=NAMES[::-1],
        backbone_weights="none",
        backbone_hash="bank",
        initial_head_hashes=dict.fromkeys(NAMES, "initial"),
        trained_head_hashes={name: f"trained-{name}" for name in NAMES},
        split_hashes={"train": "train-split", "test": "test-split"},
        feature_hashes={"train": "train-features", "test": "test-features"},
        feature_bytes=64,
        backprop=head("BackpropMLPHead", NAMES[0], 0.8),
        predictive_coding=head("PredictiveCodingHead", NAMES[1], 0.6),
        circadian=head("CircadianPredictiveCodingHead", NAMES[2], 0.4),
        wall_time_budget_seconds=5.0,
    )


def _memory() -> isolated.ProcessIsolatedMemoryResult:
    heads = {
        name: isolated.IsolatedHeadMemoryReport(
            head_name=name,
            pid=index,
            backbone_hash="bank",
            initial_head_hash="initial",
            trained_head_hash=f"memory-{name}",
            split_hashes={"train": "train-split"},
            feature_hashes={"train": "train-features"},
            feature_bytes=64,
            head_parameters=200,
            final_head_parameters=200,
            seen_samples=32,
            wake_batches=1,
            latent_relaxation_steps=0,
            guard_examples_scored=16,
            sleep_attempts=0,
            setup_rss_start_bytes=10,
            setup_rss_peak_observed_bytes=20,
            setup_rss_samples=2,
            pretrain_rss_bytes=15,
            train_rss_start_bytes=15,
            train_rss_peak_observed_bytes=index * 20,
            train_rss_samples=2,
            cuda_allocated_start_bytes=None,
            cuda_allocated_peak_bytes=None,
            cuda_reserved_peak_bytes=None,
        )
        for index, name in enumerate(reversed(NAMES), start=1)
    }
    return isolated.ProcessIsolatedMemoryResult(
        isolated.PROCESS_ISOLATED_FIXED_WIDTH_MEMORY_PROTOCOL,
        "fixed",
        matched.FROZEN_SHARED_REPRESENTATION_TRACK,
        "setup_and_trainer_observed_process_rss",
        ResNet50BenchmarkConfig(dataset_name="synthetic", device="cpu", seed=SEED),
        heads,
    )


def test_nondefault_order_and_independent_trained_states_are_valid() -> None:
    repeated._verify_wall_time_pair(_fixed(), SEED, _wall())
    repeated._verify_memory_pair(_fixed(), SEED, _memory())


def test_equal_capacity_wall_heads_cannot_exchange_scores() -> None:
    wall = _wall()
    swapped = replace(wall, backprop=wall.predictive_coding, predictive_coding=wall.backprop)
    with pytest.raises(AssertionError, match="identity"):
        repeated._verify_wall_time_pair(_fixed(), SEED, swapped)


def test_equal_capacity_memory_heads_cannot_exchange_measurements() -> None:
    memory = _memory()
    reports = dict(memory.reports)
    reports[NAMES[0]], reports[NAMES[1]] = reports[NAMES[1]], reports[NAMES[0]]
    with pytest.raises(AssertionError, match="identity"):
        repeated._verify_memory_pair(_fixed(), SEED, replace(memory, reports=reports))


@pytest.mark.parametrize(
    "field,bad",
    [
        ("head_name", "PredictiveCodingHead"),
        ("head_type", NAMES[1]),
        ("head_name", ""),
        ("head_type", ""),
    ],
)
def test_wall_checks_both_identity_fields(field: str, bad: str) -> None:
    wall = _wall()
    head = (
        replace(wall.backprop, head_name=bad)
        if field == "head_name"
        else replace(wall.backprop, head_type=bad)
    )
    with pytest.raises(AssertionError, match="identity"):
        repeated._verify_wall_time_pair(_fixed(), SEED, replace(wall, backprop=head))


@pytest.mark.parametrize("roster", [(), NAMES[:2], (*NAMES, "extra"), (NAMES[0], *NAMES)])
def test_wall_rejects_incomplete_or_duplicate_order(roster: tuple[str, ...]) -> None:
    with pytest.raises(AssertionError, match="head roster"):
        repeated._verify_wall_time_pair(_fixed(), SEED, replace(_wall(), training_order=roster))


@pytest.mark.parametrize("field", ["initial_head_hashes", "trained_head_hashes"])
@pytest.mark.parametrize("change", ["missing", "extra", "empty", "blank", "mistyped", "null_map"])
def test_wall_requires_both_complete_digest_maps(field: str, change: str) -> None:
    wall = _wall()
    hashes = dict(
        wall.initial_head_hashes if field == "initial_head_hashes" else wall.trained_head_hashes
    )
    if change == "missing":
        del hashes[NAMES[0]]
    elif change == "extra":
        hashes["extra"] = "initial"
    elif change == "empty":
        hashes.clear()
    else:
        hashes[NAMES[0]] = " " if change == "blank" else cast(str, 42)
    if change == "null_map":
        hashes = cast(dict[str, str], None)
    altered = (
        replace(wall, initial_head_hashes=hashes)
        if field == "initial_head_hashes"
        else replace(wall, trained_head_hashes=hashes)
    )
    with pytest.raises(AssertionError, match="hash"):
        repeated._verify_wall_time_pair(_fixed(), SEED, altered)


@pytest.mark.parametrize(
    "change", ["missing", "empty", "extra", "blank_name", "blank_trained", "blank_initial"]
)
def test_memory_requires_all_head_identities(change: str) -> None:
    memory = _memory()
    rows = dict(memory.reports)
    first = rows[NAMES[0]]
    if change == "missing":
        del rows[NAMES[0]]
    elif change == "empty":
        rows.clear()
    elif change == "extra":
        rows["extra"] = replace(first, head_name="extra")
    elif change == "blank_name":
        rows[NAMES[0]] = replace(first, head_name="")
    elif change == "blank_initial":
        rows[NAMES[0]] = replace(first, initial_head_hash="")
    else:
        rows[NAMES[0]] = replace(first, trained_head_hash=" ")
    with pytest.raises(AssertionError, match="Capacity-memory|head hashes"):
        repeated._verify_memory_pair(_fixed(), SEED, replace(memory, reports=rows))
