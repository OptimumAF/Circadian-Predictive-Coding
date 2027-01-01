"""Index exact digest values in the admitted support receipts without resolving private paths."""

from collections import defaultdict
from hashlib import sha256
import json
import math
from typing import Any

from src.app.historical_derived_reports import Plan, project

# Zero-based slots in the ordered report register. Timeout positions 9 and
# 24–27 remain candidates for a link but never supply a body for this view.
# fmt: off
POSITIONS = (
    *range(5), 7, 8, 10, 11, 12, *range(16, 20), 23, 28, 29, 30, 34, 35, 39, 40, 41,
    45, 46, 50, 51, 52, 55, 56, 60, 61, *range(104, 143), *range(145, 149),
    *range(151, 182), 185, 186,
)
# fmt: on
_JOURNALS = {12, 16, 19, 23}
MAX_BYTES = 3_853_934
MAX_FILE_BYTES = 1_608_771


def _admit(pins: Plan, bodies: dict[int, bytes]) -> None:
    if type(pins) is not dict or len(pins) != 190:
        raise ValueError("incomplete report register")
    # Reuse the pure ordered membership seal and equal-digest size checks.
    project(pins)
    if (
        type(bodies) is not dict
        or any(type(index) is not int for index in bodies)
        or bodies.keys() != set(POSITIONS)
    ):
        raise ValueError("unexpected support positions")

    entries = list(pins.values())
    if sum(entries[i][0] for i in POSITIONS) > MAX_BYTES:
        raise ValueError("support receipt budget exceeded")
    for index in POSITIONS:
        size, digest, _, _ = entries[index]
        body = bodies[index]
        if (
            size > MAX_FILE_BYTES
            or type(body) is not bytes
            or len(body) != size
            or sha256(body).hexdigest() != digest
        ):
            raise ValueError("support receipt identity differs")


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate support key")
    for key in fields:
        key.encode("utf-8")
    return fields


def _finite(token: str) -> float:
    number = float(token)
    if not math.isfinite(number):
        raise ValueError("nonfinite support number")
    return number


def _links(
    raw: bytes, journal: bool, candidates: dict[str, list[int]]
) -> tuple[int, tuple[tuple[int, ...], ...]]:
    texts = raw.removesuffix(b"\n").split(b"\n") if journal else [raw]
    matches: set[str] = set()
    for text in texts:
        value = json.loads(
            text.decode("utf-8"),
            object_pairs_hook=_unique,
            parse_float=_finite,
            parse_constant=_finite,
        )
        stack = [value]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                stack.extend(item.values())
            elif isinstance(item, list):
                stack.extend(item)
            elif isinstance(item, str):
                item.encode("utf-8")  # Reject unpaired Unicode escapes, even in unrelated fields.
                if item in candidates:
                    matches.add(item)
    return len(texts), tuple(sorted(tuple(candidates[digest]) for digest in matches))


def build_rows(pins: Plan, bodies: dict[int, bytes]) -> list[dict[str, Any]]:
    """Preserve every candidate position, including equal identities and the source itself."""
    _admit(pins, bodies)
    entries = list(pins.values())
    candidates: dict[str, list[int]] = defaultdict(list)
    for index, (_, digest, _, _) in enumerate(entries):
        candidates[digest].append(index)

    rows = []
    for index in POSITIONS:
        _, digest, family, _ = entries[index]
        try:
            documents, targets = _links(bodies[index], index in _JOURNALS, candidates)
        except (ValueError, RecursionError, OverflowError):
            raise ValueError("invalid support document") from None
        rows.append(
            {
                "source_row": index,
                "family": family,
                "source_sha256": digest,
                "documents": documents,
                "targets": targets,
            }
        )
    return rows
