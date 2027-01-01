"""Print the P9.5b18 historical trial table from the exact physical publication."""

from __future__ import annotations

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import stat
import sys
from typing import Any

FILE = Path(__file__).absolute().parents[1] / "benchmark_circadian_policy_sweep_results.json"
SIZE = 53_335
SHA256 = "cb1b0a8ed0d766d2907e44ff2e45763dc5344eda0c4aa02668eeb922f10b2d2f"

# Published references in stored order. No new ranking or tie rule.
_LISTS = {
    "top10_by_accuracy": (5, 3, 1, 2, 10, 14, 17, 6, 4, 9),
    "top10_by_balanced_score": (3, 5, 10, 17, 6, 2, 16, 9, 15, 14),
}
_WINNERS = {
    "best_accuracy": (5, "accuracy"),
    "best_train_speed": (16, "training"),
    "best_inference_speed": (15, "inference"),
    "best_balanced": (3, "balanced"),
}
_COLUMNS = (
    "test_accuracy",
    "balanced_score",
    "train_seconds",
    "train_samples_per_second",
    "inference_samples_per_second",
)


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _identity(info: os.stat_result, *, directory: bool = False) -> tuple[int, ...]:
    flags = getattr(info, "st_file_attributes", 0) or 0
    _require(not (flags & stat.FILE_ATTRIBUTE_REPARSE_POINT), "reparse point")
    _require(info.st_ino != 0, "missing identity")
    if directory:
        _require(stat.S_ISDIR(info.st_mode), "expected physical parent")
        return info.st_dev, info.st_ino
    _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "expected one regular file")
    _require(info.st_size == SIZE, "wrong physical length")
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns


def _inspect() -> tuple[list[tuple[int, ...]], os.stat_result]:
    _require(FILE.is_absolute() and ".." not in FILE.parts, "absolute physical path required")
    _require(not FILE.drive.startswith("\\\\") and FILE.anchor != "//", "local path required")
    if os.name == "nt" and any(":" in p or p.endswith((" ", ".")) for p in FILE.parts[1:]):
        raise ValueError("noncanonical path")
    parents = [_identity(os.lstat(p), directory=True) for p in reversed(FILE.parents)]
    return parents, os.lstat(FILE)


def _read() -> bytes:
    parents, before = _inspect()
    expected = _identity(before)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(FILE, flags)
    try:
        opened = os.fstat(fd)
        _require(_identity(opened) == expected, "open identity changed")
        raw = os.read(fd, SIZE)
        _require(len(raw) == SIZE, "short read")
        after = os.fstat(fd)
        _require(_identity(after) == expected and after.st_ctime_ns == opened.st_ctime_ns, "drift")
    finally:
        os.close(fd)
    final_parents, final = _inspect()
    _require(parents == final_parents and _identity(final) == expected, "path changed")
    _require(before.st_ctime_ns == final.st_ctime_ns, "file changed")
    return raw


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    record = dict(pairs)
    _require(len(record) == len(pairs), "duplicate JSON key")
    return record


def _typed(row: object) -> str:
    # JSON scalar spellings distinguish true, 1, 1.0 and signed zero recursively.
    return json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":"))


def render(raw: bytes) -> str:
    """Validate the whole bound publication before projecting its stored positions."""
    _require(type(raw) is bytes and len(raw) == SIZE, "wrong physical length")
    _require(sha256(raw).hexdigest() == SHA256, "wrong physical SHA-256")
    record = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    keys = {"dataset", "trials", *_LISTS, *_WINNERS}
    _require(type(record) is dict and record.keys() == keys, "unexpected publication fields")
    _require(type(record["dataset"]) is dict, "missing declaration")
    _typed(record["dataset"])
    trials = record["trials"]
    _require(type(trials) is list and len(trials) == 18, "expected 18 trials")
    originals: dict[int, str] = {}
    for number, row in enumerate(trials, 1):
        _require(type(row) is dict and row.keys() == {"trial", "params", "report"}, "bad trial")
        _require(type(row["trial"]) is int and row["trial"] == number, "wrong trial order")
        _require(type(row["params"]) is dict and type(row["report"]) is dict, "bad trial fields")
        for field in _COLUMNS:
            value = row["report"].get(field)
            _require(type(value) is float and math.isfinite(value), f"invalid {field}")
        originals[number] = _typed(row)
    _require(trials[0]["params"] == {}, "trial 1 must keep its empty configuration")

    places: list[dict[int, str]] = []
    for key, order in _LISTS.items():
        copies = record[key]
        _require(type(copies) is list and len(copies) == len(order), "wrong list length")
        positions = {}
        for place, (number, copy) in enumerate(zip(order, copies, strict=True), 1):
            _require(_typed(copy) == originals[number], "stored position or copy differs")
            positions[number] = str(place)
        places.append(positions)
    winners = {}
    for field, (number, label) in _WINNERS.items():
        _require(_typed(record[field]) == originals[number], "winner copy differs")
        winners[number] = label

    lines = [
        "| Trial | Accuracy place | Balanced place | Test accuracy | Balanced score | Train (s) "
        "| Train/s | Infer/s | Winner |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in trials:
        number = row["trial"]
        cells = [str(number) if number != 1 else "1 `{}`"]
        cells.extend(column.get(number, "outside ten") for column in places)
        cells.extend(str(row["report"][field]) for field in _COLUMNS)
        cells.append(winners.get(number, "-"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    print(render(_read()))


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("usage: python -I -B scripts/policy_trial_table.py")
    try:
        main()
    except (OSError, ValueError, RecursionError) as error:
        raise SystemExit(f"policy table refused: {type(error).__name__}") from None
