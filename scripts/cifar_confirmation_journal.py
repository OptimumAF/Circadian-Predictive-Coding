"""Read-only check of the fixed-data worker's synced start/completion journal."""

from dataclasses import asdict, replace
import json
from pathlib import Path

from src.app.matched_head_tuning import HeadTuningAttempt, HeadTuningTrial


def _event(attempt: HeadTuningAttempt, trial: HeadTuningTrial | None) -> str:
    # Compare the writer's JSON directly. Parsing alone could collapse duplicate
    # fields or accept a boolean in place of a numeric setting.
    return (
        json.dumps(
            {"attempt": asdict(attempt), "trial": asdict(trial) if trial is not None else None},
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )


def verify_fixed_journal(
    path: Path, attempts: tuple[HeadTuningAttempt, ...], trials: tuple[HeadTuningTrial, ...]
) -> None:
    """Require one adjacent start/completion pair per already verified training identity."""
    by_key = {(row.head_name, row.candidate_id, row.seed): row for row in trials}
    expected: dict[str, str] = {}
    for attempt in attempts:
        key = (attempt.head_name, attempt.candidate_id, attempt.seed)
        if attempt.status != "complete" or attempt.error is not None or key not in by_key:
            raise ValueError("fixed-data journal requires a completed attempt and matching trial")
        started = replace(attempt, status="started")
        expected[_event(started, None)] = _event(attempt, by_key.pop(key))
    if by_key or not expected or len(expected) != len(trials):
        raise ValueError("fixed-data journal has an incomplete or duplicate ledger")

    with path.open("r", encoding="utf-8") as stream:
        # Bound reads by the declared records, even if a worker left a broken line.
        max_start = max(map(len, expected))
        while expected:
            completed = expected.pop(stream.readline(max_start + 1), None)
            if completed is None:
                raise ValueError("fixed-data journal start is missing, duplicated or changed")
            if stream.readline(len(completed) + 1) != completed:
                raise ValueError("fixed-data journal completion differs from the trial ledger")
        if stream.read(1):
            raise ValueError("fixed-data journal contains additional events")
