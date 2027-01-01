"""Check fixed-data evidence using literal rows, without features, labels or fitting."""

from dataclasses import replace

import pytest

from src.app import matched_head_benchmark as matched
from src.app import matched_head_tuning as tuning
from src.app import repeated_head_confirmation as repeated
from src.app.resnet50_benchmark import ResNet50BenchmarkConfig


def _ledger() -> tuple[repeated.RepeatedConfirmationManifest, tuning.MatchedHeadTuningResult]:
    base = ResNet50BenchmarkConfig(
        backprop_freeze_backbone=True,
        target_accuracy=None,
        device="cpu",
        circadian_force_sleep=True,
        circadian_sleep_warmup_steps=0,
        circadian_max_hidden_dim=384,
    )
    seeds = (53, 59, 61)
    selected = (
        repeated.SelectedHeadConfiguration(
            "backprop_mlp", "bp", replace(base, backprop_learning_rate=0.01)
        ),
        repeated.SelectedHeadConfiguration("predictive_coding", "pc", base),
        repeated.SelectedHeadConfiguration("circadian_predictive_coding", "cpc", base),
    )
    manifest = repeated.RepeatedConfirmationManifest(
        repeated.CONFIRMATION_MANIFEST_PROTOCOL,
        tuning.MATCHED_HEAD_VALIDATION_SELECTION_PROTOCOL,
        "a" * 64,
        (47,),
        seeds,
        base,
        selected,
        repeated.METRIC_NAMES,
        repeated.CONFIRMATION_SCOPES,
        0.05,
        1000,
        "",
    )
    attempts = []
    trials = []
    tests = []
    for head in selected:
        for seed in seeds:
            key = (head.head_name, head.candidate_id, seed)
            config = replace(head.config, seed=seed)
            trained = f"{head.head_name}-{seed}"
            attempts.append(tuning.HeadTuningAttempt(*key, config, "complete"))
            trials.append(
                tuning.HeadTuningTrial(
                    *key,
                    config=config,
                    validation_accuracy=0.5,
                    initial_head_hash="initial",
                    trained_head_hash=trained,
                    epochs_ran=1,
                    seen_samples=8,
                    wake_batches=2,
                    latent_relaxation_steps=0,
                    guard_examples_scored=8,
                    validation_examples_scored=8,
                    sleep_attempts=1,
                    replay_examples=0,
                    initial_trainable_parameters=200,
                    trainable_parameters=200,
                    hidden_dim_start=384,
                    hidden_dim_end=384,
                    total_splits=0,
                    total_prunes=0,
                    total_rollbacks=0,
                    train_seconds=0.1,
                    split_hashes={"train": "split"},
                    feature_hashes={"train": "features"},
                    backbone_hash="backbone",
                )
            )
            tests.append(
                tuning.HeadTuningConfirmation(*key, trained, 0.5, 0.8, "split", "features")
            )
    result = tuning.MatchedHeadTuningResult(
        tuning.MATCHED_HEAD_TUNING_PROTOCOL,
        matched.FROZEN_SHARED_REPRESENTATION_TRACK,
        base,
        seeds,
        1,
        len(seeds),
        tuple(attempts),
        tuple(trials),
        tuple(
            tuning.HeadTuningSelection(head.head_name, head.candidate_id, 0.5, len(seeds), seeds)
            for head in selected
        ),
        tuple(tests),
    )
    return replace(manifest, manifest_digest=repeated._manifest_digest(manifest)), result


def test_ledger_matches_independently_permuted_rows() -> None:
    manifest, result = _ledger()
    repeated._verify_fixed_data(
        manifest,
        replace(
            result,
            attempts=result.attempts[::-1],
            trials=result.trials[2:] + result.trials[:2],
            selections=result.selections[::-1],
        ),
    )


@pytest.mark.parametrize("group", ["attempts", "trials", "confirmations", "selections"])
@pytest.mark.parametrize("change", ["duplicate", "missing", "wrong_candidate"])
def test_each_group_requires_its_exact_roster(group: str, change: str) -> None:
    manifest, result = _ledger()
    rows = getattr(result, group)
    if change == "duplicate":
        rows = (rows[1], *rows[1:])
    elif change == "missing":
        rows = rows[1:]
    else:
        rows = (replace(rows[0], candidate_id="pc"), *rows[1:])
    with pytest.raises(AssertionError, match="Fixed-data"):
        repeated._verify_fixed_data(manifest, replace(result, **{group: rows}))


@pytest.mark.parametrize("group", ["attempts", "trials", "both"])
@pytest.mark.parametrize("field", ["seed", "backprop_learning_rate"])
def test_configuration_must_match_frozen_candidate_and_seed(group: str, field: str) -> None:
    manifest, result = _ledger()
    config = result.attempts[0].config
    wrong = (
        replace(config, seed=59)
        if field == "seed"
        else replace(config, backprop_learning_rate=0.02)
    )
    if group != "trials":
        attempt = replace(result.attempts[0], config=wrong)
        result = replace(result, attempts=(attempt, *result.attempts[1:]))
    if group != "attempts":
        trial = replace(result.trials[0], config=wrong)
        result = replace(result, trials=(trial, *result.trials[1:]))
    with pytest.raises(AssertionError, match="configuration"):
        repeated._verify_fixed_data(manifest, result)


@pytest.mark.parametrize("index", [1, 3])
def test_cannot_score_another_seed_or_heads_weights(index: int) -> None:
    manifest, result = _ledger()
    wrong = replace(
        result.confirmations[0], trained_head_hash=result.trials[index].trained_head_hash
    )
    with pytest.raises(AssertionError, match="trained head"):
        repeated._verify_fixed_data(
            manifest, replace(result, confirmations=(wrong, *result.confirmations[1:]))
        )


def test_failed_attempt_still_blocks_confirmation() -> None:
    manifest, result = _ledger()
    failed = replace(result.attempts[0], status="failed", error="interrupted")
    with pytest.raises(AssertionError, match="missing or failed attempts"):
        repeated._verify_fixed_data(
            manifest, replace(result, attempts=(failed, *result.attempts[1:]))
        )


def test_rejects_empty_hash_even_when_both_rows_agree() -> None:
    manifest, result = _ledger()
    trial = replace(result.trials[0], trained_head_hash="")
    test = replace(result.confirmations[0], trained_head_hash="")
    with pytest.raises(AssertionError, match="trained head"):
        repeated._verify_fixed_data(
            manifest,
            replace(
                result,
                trials=(trial, *result.trials[1:]),
                confirmations=(test, *result.confirmations[1:]),
            ),
        )


def test_invalid_ledger_halts_before_other_scopes(monkeypatch: pytest.MonkeyPatch) -> None:
    manifest, result = _ledger()
    duplicate = replace(result, attempts=(result.attempts[1], *result.attempts[1:]))
    monkeypatch.setattr(tuning, "run_matched_head_tuning", lambda *args, **kwargs: duplicate)
    monkeypatch.setattr(
        matched,
        "run_three_head_fixed_feature_wall_time_benchmark",
        lambda *args, **kwargs: pytest.fail("wall-time scope started"),
    )
    monkeypatch.setattr(
        repeated.isolated,
        "run_process_isolated_fixed_width_memory",
        lambda *args, **kwargs: pytest.fail("memory scope started"),
    )
    with pytest.raises(AssertionError, match="missing or failed attempts"):
        repeated.run_repeated_confirmation(manifest)


def test_selection_budget_matches_declared_seeds() -> None:
    manifest, result = _ledger()
    bad_count = replace(result.selections[0], trial_count=1)
    bad_seeds = replace(result.selections[0], seeds=manifest.selection_seeds)
    for invalid in (
        replace(result, candidates_per_head=2),
        replace(result, trials_per_head=2),
        replace(result, benchmark_track="end_to_end"),
        replace(result, base_config=replace(result.base_config, seed=53)),
        replace(result, selections=(bad_count, *result.selections[1:])),
        replace(result, selections=(bad_seeds, *result.selections[1:])),
    ):
        with pytest.raises(AssertionError, match="selection"):
            repeated._verify_fixed_data(manifest, invalid)
