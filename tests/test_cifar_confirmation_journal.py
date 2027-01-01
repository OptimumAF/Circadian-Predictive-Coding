"""Exercise the scope audit's journal boundary using synthetic callback records only."""

from dataclasses import asdict, replace
import json
from pathlib import Path

import pytest

from scripts.cifar_confirmation_journal import verify_fixed_journal
from src.app.matched_head_tuning import HeadTuningAttempt, HeadTuningTrial
from src.app.resnet50_benchmark import ResNet50BenchmarkConfig


def _trial(seed: int) -> HeadTuningTrial:
    return HeadTuningTrial(
        head_name="backprop_mlp",
        candidate_id="chosen",
        seed=seed,
        config=ResNet50BenchmarkConfig(seed=seed),
        validation_accuracy=0.5,
        initial_head_hash="initial",
        trained_head_hash=f"trained-{seed}",
        epochs_ran=1,
        seen_samples=8,
        wake_batches=2,
        latent_relaxation_steps=0,
        guard_examples_scored=8,
        validation_examples_scored=8,
        sleep_attempts=0,
        replay_examples=0,
        initial_trainable_parameters=200,
        trainable_parameters=200,
        hidden_dim_start=None,
        hidden_dim_end=None,
        total_splits=0,
        total_prunes=0,
        total_rollbacks=0,
        train_seconds=0.1,
        split_hashes={"train": "split"},
        feature_hashes={"train": "features"},
        backbone_hash="backbone",
    )


TRIALS = (_trial(53), _trial(59))
ATTEMPTS = tuple(
    HeadTuningAttempt(t.head_name, t.candidate_id, t.seed, t.config, "complete") for t in TRIALS
)


def _events() -> list[str]:
    # Mirror the two callback payloads from the serial worker independently of the reader.
    lines: list[str] = []
    for attempt, trial in zip(ATTEMPTS, TRIALS, strict=True):
        start = {"attempt": {**asdict(attempt), "status": "started"}, "trial": None}
        finish = {"attempt": asdict(attempt), "trial": asdict(trial)}
        lines.extend(
            json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in (start, finish)
        )
    return lines


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_pairs_match_by_identity_across_ledger_permutations(tmp_path: Path, newline: str) -> None:
    path = tmp_path / "fixed.jsonl"
    path.write_text("".join(_events()), encoding="utf-8", newline=newline)
    before = path.read_bytes()
    verify_fixed_journal(path, ATTEMPTS[::-1], TRIALS)
    verify_fixed_journal(path, ATTEMPTS, TRIALS[::-1])
    assert path.read_bytes() == before


def test_missing_journal_is_not_created(tmp_path: Path) -> None:
    path = tmp_path / "missing.jsonl"
    with pytest.raises(FileNotFoundError):
        verify_fixed_journal(path, ATTEMPTS, TRIALS)
    assert not path.exists()


def _refuses_unchanged(path: Path, lines: list[str]) -> None:
    before = "".join(lines).encode()
    path.write_bytes(before)
    with pytest.raises(ValueError, match="fixed-data journal"):
        verify_fixed_journal(path, ATTEMPTS, TRIALS)
    assert path.read_bytes() == before


def test_incomplete_duplicate_and_nonadjacent_pairs(tmp_path: Path) -> None:
    start, complete, other, finish = _events()
    broken = [
        [],
        [complete, other, finish],
        [start, complete, other],
        [start, complete],
        [start, complete, start, complete],
        [start, complete, other, finish, start],
        [start, other, complete, finish],
        [start, complete, other, finish.rstrip()],
        [start, complete, other, finish[:48]],
        ['{"trial": null, ' + start[1:], complete, other, finish],
    ]
    for index, rows in enumerate(broken):
        _refuses_unchanged(tmp_path / f"partial-{index}.jsonl", rows)


@pytest.mark.parametrize(
    "index,original,changed",
    [
        (0, '"seed": 53', '"seed": 59'),
        (0, '"backprop_mlp"', '"predictive_coding"'),
        (0, '"chosen"', '"runner-up"'),
        (0, '"started"', '"complete"'),
        (1, '"complete"', '"failed"'),
        (1, "trained-53", "trained-59"),
        (1, '"seen_samples": 8', '"seen_samples": 4'),
        (1, '"epochs_ran": 1', '"epochs_ran": true'),
    ],
)
def test_corrupt_callback_is_retained(
    tmp_path: Path, index: int, original: str, changed: str
) -> None:
    lines = _events()
    assert original in lines[index]
    lines[index] = lines[index].replace(original, changed, 1)
    _refuses_unchanged(tmp_path / "changed.jsonl", lines)


def test_failed_ledger_cannot_reclassify_a_failed_attempt(tmp_path: Path) -> None:
    failed = replace(ATTEMPTS[0], status="failed", error="interrupted")
    path = tmp_path / "failed.jsonl"
    path.write_text("".join(_events()).replace('"complete"', '"failed"'), encoding="utf-8")
    with pytest.raises(ValueError, match="completed attempt"):
        verify_fixed_journal(path, (failed, ATTEMPTS[1]), TRIALS)
