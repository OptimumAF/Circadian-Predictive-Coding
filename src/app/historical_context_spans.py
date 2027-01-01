"""Locate the shared values inside a separately byte-admitted P6.11 inspection.

This is a layout index for the historical sorted, indent-two LF writer. The
caller owns the byte pins and the independent compact/projection reconciliation.
No proof object is decoded or reserialized here.
"""

from hashlib import sha256
from typing import Any

from src.app.historical_matrix_rows import FAMILIES

_Row = dict[str, Any]
_ROOT = b'\n  "cost_references": {\n'
_PROJECTION = b'\n    "projection": {\n'
_CONTEXTS = b'\n      "seed_contexts": [\n'
_FIELDS = ("legacy_train_context", "supplemental_guards", "training_roles")


def _unique(full: bytearray, token: bytes, start: int, stop: int) -> int:
    found = full.find(token, start, stop)
    if found < 0 or full.find(token, found + 1, stop) >= 0:
        raise ValueError("missing or repeated cost inspection section")
    return found


def _take(full: bytearray, pos: int, token: bytes, stop: int) -> int:
    if not full.startswith(token, pos, stop):
        raise ValueError("unexpected cost context boundary")
    return pos + len(token)


def projection_bounds(full: bytearray) -> tuple[int, int]:
    """Original projection braces, zero-based start and exclusive stop, without LF."""
    if (
        type(full) is not bytearray
        or not full.startswith(b"{\n")
        or not full.endswith(b"\n}\n")
        or b"\r" in full
    ):
        raise ValueError("expected physical LF inspection bytes")
    # Anchoring at exactly the parent's indentation excludes deeper names. A
    # string cannot spoof a physical line break in this admitted JSON dialect.
    root = _unique(full, _ROOT, 0, len(full))
    boundary = full.find(b"\n  }", root)
    if boundary < 0:
        raise ValueError("unterminated cost references")
    start = _unique(full, _PROJECTION, root, boundary) + len(_PROJECTION) - 2
    end = full.find(b"\n    }", start, boundary)
    if end < 0:
        raise ValueError("unterminated cost projection")
    stop = _take(full, end, b"\n    }", boundary)
    _take(full, stop, b',\n    "projection_identity": {', boundary)
    return start, stop


def _end(full: bytearray, pos: int, limit: int, name: str) -> int:
    # A nested container closes at its owning member's indentation, even
    # though its opening bracket follows a key. Empty values are inline.
    opening, closing = (b"{", b"}") if name == "legacy_train_context" else (b"[", b"]")
    if full.startswith(opening + closing, pos, limit):
        return pos + 2
    _take(full, pos, opening + b"\n            ", limit)
    tail = b"\n          " + closing
    close = full.find(tail, pos, limit)
    if close < 0:
        raise ValueError("unterminated saved context child")
    return close + len(tail)


def _record(row: _Row, source: memoryview, label: str, start: int, end: int) -> None:
    row[f"{label}_offset"] = start
    row[f"{label}_length"] = end - start
    row[f"{label}_sha256"] = sha256(source[start:end]).hexdigest()


def spans(full: bytearray) -> list[_Row]:
    """Bind the stored order and return only the four public byte ranges per context."""
    start, stop = projection_bounds(full)
    _take(full, start, b'{\n      "cells": [', stop)
    pos = _unique(full, _CONTEXTS, start, stop) + len(_CONTEXTS)
    rows: list[_Row] = []
    with memoryview(full) as source:
        for family, (seeds, _) in FAMILIES.items():
            for seed in seeds:
                if rows:
                    pos = _take(full, pos, b",\n", stop)
                index = len(rows)
                row: _Row = {
                    "context_index": index,
                    "family": family,
                    "seed": seed,
                    "json_pointer": f"/cost_references/projection/seed_contexts/{index}",
                }
                begin = _take(full, pos, b"        ", stop)
                pos = _take(
                    full,
                    begin,
                    b'{\n          "family": "' + family.encode("ascii") + b'",\n',
                    stop,
                )
                for key in _FIELDS:
                    if key == "supplemental_guards":
                        pos = _take(full, pos, f'          "seed": {seed},\n'.encode("ascii"), stop)
                    lower = _take(full, pos, f'          "{key}": '.encode("ascii"), stop)
                    upper = _end(full, lower, stop, key)
                    _record(row, source, key, lower, upper)
                    pos = _take(full, upper, b"\n" if key == "training_roles" else b",\n", stop)
                pos = _take(full, pos, b"        }", stop)
                _record(row, source, "context", begin, pos)
                rows.append(row)
    pos = _take(full, pos, b'\n      ],\n      "training_result": {', stop)
    _unique(full, b'\n      "work": {', pos, stop)
    return rows
