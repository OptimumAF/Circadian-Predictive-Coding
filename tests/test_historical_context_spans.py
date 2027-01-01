"""Check canonical byte addresses using only invented shared proof values."""

from hashlib import sha256
import json
from typing import Any

import pytest

from src.app.historical_context_spans import spans
from src.app.historical_matrix_rows import FAMILIES

Row = dict[str, Any]
_PRIVATE = 'PRIVATE "seed_contexts": [\n\\ }, ] \N{SNOWMAN}'
_FIELDS = ("legacy_train_context", "supplemental_guards", "training_roles")


def _contexts() -> list[Row]:
    return [
        {
            "family": family,
            "seed": seed,
            "legacy_train_context": {
                "nested": [{"seed": seed, "training_roles": [_PRIVATE]}],
                "supplemental_guards": [],
            },
            "supplemental_guards": [{"marker": _PRIVATE}] if family == "sleep" else [],
            "training_roles": [{"phase": "a", "marker": _PRIVATE}, {"phase": "b"}],
        }
        for family, (seeds, _) in FAMILIES.items()
        for seed in seeds
    ]


def _fragment(value: Any, padding: int) -> bytes:
    # Render the isolated value before positioning it at its surrounding indentation.
    text = json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True)
    return text.replace("\n", "\n" + " " * padding).encode("ascii")


def _expected(contexts: list[Row], raw: bytes) -> list[Row]:
    expected = []
    for i, context in enumerate(contexts):
        row: Row = {
            "context_index": i,
            "family": context["family"],
            "seed": context["seed"],
            "json_pointer": f"/cost_references/projection/seed_contexts/{i}",
        }
        whole = _fragment(context, 8)
        assert raw.count(whole) == 1
        start = raw.index(whole)
        for name in ("context", *_FIELDS):
            if name == "context":
                offset, value = start, whole
            else:
                # Repeated empty arrays and copied roles have identical bytes.
                # Locate each through its own top-level key within this context.
                marker = f'\n          "{name}": '.encode("ascii")
                offset = start + whole.index(marker) + len(marker)
                value = _fragment(context[name], 10)
            assert raw[offset : offset + len(value)] == value
            row[name + "_offset"] = offset
            row[name + "_length"] = len(value)
            row[name + "_sha256"] = sha256(value).hexdigest()
        expected.append(row)
    return expected


def _body(contexts: list[Row]) -> bytearray:
    projection = {
        "cells": [{"marker": _PRIVATE}],
        "schema_id": "p611_confirmation_original_cost_projection_v1",
        "seed_contexts": contexts,
        "training_result": {"marker": _PRIVATE},
        "work": {"invented": True},
    }
    references = {"projection": projection, "projection_identity": {"marker": _PRIVATE}}
    root = {
        "cost_references": references,
        "schema_id": "p611_confirmation_original_cost_inspection_v1",
    }
    return bytearray(_fragment(root, 0) + b"\n")


def test_every_span_matches_the_isolated_indented_value():
    contexts = _contexts()
    full = _body(contexts)
    assert len(full) < 64 * 1024
    original = bytes(full)
    expected = _expected(contexts, original)
    rows = spans(full)
    assert full == original
    assert len(rows) == 60
    assert rows == expected
    for row, wanted in zip(rows, expected, strict=True):
        assert all(type(row[field]) is type(value) for field, value in wanted.items())
    assert "PRIVATE" not in json.dumps(rows)


@pytest.mark.parametrize(
    "fault",
    [
        "no_lf",
        "projection",
        "contexts",
        "last_missing",
        "extra",
        "shared_seed",
        "wrong_seed",
        "legacy_type",
        "guard_type",
        "roles_type",
        "indent",
    ],
)
def test_broken_boundaries_cannot_return_an_earlier_prefix(fault):
    contexts = _contexts()
    if fault == "last_missing":
        contexts.pop()
    elif fault == "extra":
        contexts.append(contexts[-1].copy())
    elif fault == "shared_seed":
        assert contexts[0]["seed"] == contexts[10]["seed"]
        contexts[10]["family"] = contexts[0]["family"]
    elif fault == "wrong_seed":
        contexts[-1]["seed"] = contexts[-2]["seed"]
    elif fault == "legacy_type":
        contexts[-1]["legacy_train_context"] = []
    elif fault == "guard_type":
        contexts[-1]["supplemental_guards"] = {}
    elif fault == "roles_type":
        contexts[-1]["training_roles"] = {}
    full = _body(contexts)
    if fault == "no_lf":
        full.pop()
    elif fault == "projection":
        full = full.replace(b'"projection": {', b'"projection_copy": {', 1)
    elif fault == "contexts":
        full = full.replace(b'"seed_contexts": [', b'"seed_contexts_copy": [', 1)
    elif fault == "indent":
        last = full.rindex(b'\n          "training_roles": [')
        del full[last + 1]
    before = bytes(full)
    with pytest.raises(ValueError) as refusal:
        spans(full)
    assert "PRIVATE" not in str(refusal.value)
    assert full == before
