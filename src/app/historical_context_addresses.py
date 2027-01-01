"""Bind the compact P6.11 cells to physical slots in an admitted cost inspection.

Decode only the compact vector. Compare shared values in their nested wire
form and hash the standalone projection without allocating a second proof.
"""

from __future__ import annotations

from hashlib import sha256
import json
from typing import Any

from src.app.historical_context_spans import projection_bounds, spans
from src.app.historical_cost_input import DECLARATIONS, _same
from src.app.historical_cost_input import PIN as COST_PIN
from src.app.historical_cost_input import build_rows as compact_rows
from src.app.historical_factor_work import _decode

_Row = dict[str, Any]
_INSPECTION = DECLARATIONS["complete_context_files"][0]["identity"]
_PROJECTION = DECLARATIONS["full_projection_identity"]
FULL_PIN = (_INSPECTION["byte_count"], _INSPECTION["sha256"])
PROJECTION_PIN = (_PROJECTION["byte_count"], _PROJECTION["sha256"])
OFFSET_COUNT = 60
_CHILDREN = ("legacy_train_context", "supplemental_guards", "training_roles")
_FIELDS = {
    "context_index",
    "family",
    "seed",
    "json_pointer",
    *(
        f"{key}_{part}"
        for key in ("context", *_CHILDREN)
        for part in ("offset", "length", "sha256")
    ),
}


def _check_projection(full: bytearray, source: memoryview, start: int, stop: int) -> None:
    """The original writer includes four extra spaces on each line after the first."""
    digest = sha256()
    size = 0
    pos = start
    while pos < stop:
        lf = full.find(b"\n", pos, stop)
        if lf < 0:
            digest.update(source[pos:stop])
            size += stop - pos
            break
        digest.update(source[pos : lf + 1])
        size += lf + 1 - pos
        if not full.startswith(b"    ", lf + 1, stop):
            raise ValueError("missing projection indentation")
        pos = lf + 5
    digest.update(b"\n")
    if (size + 1, digest.hexdigest()) != PROJECTION_PIN:
        raise ValueError("standalone projection identity differs")


def _pretty(value: object, indent: int) -> bytes:
    """Encode a compact-side value only, at the indentation of its enclosing field."""
    text = json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, indent=2)
    return text.replace("\n", "\n" + " " * indent).encode("ascii")


def _take(full: bytearray, pos: int, token: bytes) -> int:
    if not full.startswith(token, pos):
        raise ValueError("saved projection or compact value differs")
    return pos + len(token)


def _span(source: memoryview, row: _Row, part: str, pos: int, limit: int) -> int:
    offset, length = row[f"{part}_offset"], row[f"{part}_length"]
    if type(offset) is not int or offset != pos or type(length) is not int or length < 2:
        raise ValueError("invalid context address")
    end = offset + length
    if end > limit or sha256(source[pos:end]).hexdigest() != row[f"{part}_sha256"]:
        raise ValueError("context extent or identity differs")
    return end


def _context(full: bytearray, source: memoryview, row: _Row, start: int, stop: int) -> int:
    end = _span(source, row, "context", start, stop)
    pos = _take(full, start, b'{\n          "family": ' + _pretty(row["family"], 10))
    pos = _take(full, pos, b',\n          "legacy_train_context": ')
    pos = _span(source, row, "legacy_train_context", pos, end)
    pos = _take(full, pos, b',\n          "seed": ' + _pretty(row["seed"], 10))
    pos = _take(full, pos, b',\n          "supplemental_guards": ')
    pos = _span(source, row, "supplemental_guards", pos, end)
    pos = _take(full, pos, b',\n          "training_roles": ')
    pos = _span(source, row, "training_roles", pos, end)
    if _take(full, pos, b"\n        }") != end:
        raise ValueError("unbound bytes at context end")
    return end


def _links(cost: _Row, cells: list[_Row], rows: list[_Row]) -> None:
    """Join every compact cell to its checked work group, context and literal pointer."""
    refs = cost["context_references"]
    if len(rows) != OFFSET_COUNT or len(cells) != len(cost["cells"]) or not cells:
        raise ValueError("incomplete compact join")
    cursor = 0
    for index, (row, ref, work) in enumerate(zip(rows, refs, cost["work"]["by_seed"], strict=True)):
        if type(row) is not dict or row.keys() != _FIELDS or type(row["context_index"]) is not int:
            raise ValueError("unexpected address fields")
        family, seed = row["family"], row["seed"]
        pointer = f"/cost_references/projection/seed_contexts/{index}"
        _same(row["context_index"], index)
        _same(row["json_pointer"], pointer)
        _same(ref, {"family": family, "seed": seed, "json_pointer": pointer})
        _same([work["family"], work["seed"]], [family, seed])
        count = work["cells"]
        if type(count) is not int or not 0 < count <= len(cells) - cursor:
            raise ValueError("invalid context cell count")
        for i in range(cursor, cursor + count):
            item = cells[i]
            _same(
                [item[k] for k in ("cell_index", "context_index", "family", "seed", "arm")],
                [i, index, family, seed, cost["cells"][i]["arm"]],
            )
        cursor += count
    _same(cursor, len(cells))


def _compare(full: bytearray, source: memoryview, cost: _Row, rows: list[_Row]) -> None:
    """Consume the sorted projection in order, using byte views for the private spans."""
    start, stop = projection_bounds(full)
    _check_projection(full, source, start, stop)
    pos = _take(full, start, b'{\n      "cells": [')
    for i, cell in enumerate(cost["cells"]):
        pos = _take(full, pos, b",\n        " if i else b"\n        ")
        pos = _take(full, pos, _pretty(cell, 8))
    pos = _take(full, pos, b'\n      ],\n      "cost_interpretation": ')
    pos = _take(full, pos, _pretty(cost["cost_interpretation"], 6))
    pos = _take(
        full,
        pos,
        b',\n      "final_release_authorized": false,\n      "outer_selection_scored": false,'
        b'\n      "schema_id": "p611_confirmation_original_cost_projection_v1",'
        b'\n      "seed_contexts": [',
    )
    for i, row in enumerate(rows):
        pos = _take(full, pos, b",\n        " if i else b"\n        ")
        pos = _context(full, source, row, pos, stop)
    pos = _take(full, pos, b'\n      ],\n      "training_result": ')
    pos = _take(full, pos, _pretty(cost["training_result"], 6))
    pos = _take(
        full,
        pos,
        b',\n      "validation_scope": '
        b'"complete_bound_training_facts_only_not_file_or_execution_proof",'
        b'\n      "work": ',
    )
    pos = _take(full, pos, _pretty(cost["work"], 6))
    if _take(full, pos, b"\n    }") != stop:
        raise ValueError("cost projection length differs")
    identity = _pretty(cost["full_projection_identity"], 4)
    _take(full, stop, b',\n    "projection_identity": ' + identity + b",\n")


def build_rows(full: bytearray, compact: bytes) -> list[_Row]:
    """Return only the ordered public addresses after both byte pins and all joins hold."""
    if type(full) is not bytearray or type(compact) is not bytes:
        raise ValueError("expected one physical inspection buffer and compact bytes")
    if len(full) != FULL_PIN[0] or len(compact) != COST_PIN[0]:
        raise ValueError("historical cost byte counts differ")
    if sha256(full).hexdigest() != FULL_PIN[1] or sha256(compact).hexdigest() != COST_PIN[1]:
        raise ValueError("historical cost digests differ")
    try:
        # The existing admission owns source declarations, the 560 arm facts, checkpoints
        # and all paid work checks. Keep the raw compact-side facts for byte equality.
        cells = compact_rows(compact)
        cost = _decode(compact)
        admitted = {"byte_count": FULL_PIN[0], "sha256": FULL_PIN[1]}
        _same(
            cost["complete_context_files"],
            [
                {"path": item["path"], "identity": admitted}
                for item in DECLARATIONS["complete_context_files"]
            ],
        )
        _same(
            cost["full_projection_identity"],
            {"byte_count": PROJECTION_PIN[0], "sha256": PROJECTION_PIN[1]},
        )
        rows = spans(full)
        _links(cost, cells, rows)
        with memoryview(full) as source:
            _compare(full, source, cost, rows)
        return rows
    except (ValueError, LookupError, TypeError, AttributeError, RecursionError, OverflowError):
        raise ValueError("historical context binding refused") from None
