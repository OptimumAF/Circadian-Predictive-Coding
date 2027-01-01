"""Invented two-arm records for the byte join. No files, methods or checkpoints are read."""

from copy import deepcopy
from hashlib import sha256
import json
from typing import Any
from unittest.mock import Mock

import pytest

from src.app import historical_context_addresses as addresses
from src.app.historical_cost_input import DECLARATIONS

Row = dict[str, Any]
ROLE = {"family": "sleep", "seed": 101}
POINTER = "/cost_references/projection/seed_contexts/0"
CHILDREN = ("legacy_train_context", "supplemental_guards", "training_roles")
ARMS = ("invented-control", "invented-treatment")


def _encode(value: Row) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("ascii")


def _pin(raw: bytes | bytearray) -> tuple[int, str]:
    return len(raw), sha256(raw).hexdigest()


def _identity(raw: bytes | bytearray) -> Row:
    size, digest = _pin(raw)
    return {"byte_count": size, "sha256": digest}


def _projection() -> Row:
    context = {
        **ROLE,
        "legacy_train_context": {"note": "invented \u03a9\n} {", "events": [None, {}, []]},
        "supplemental_guards": [{"note": "guard", "accepted": False}],
        "training_roles": [{"token": "private-role-a"}, {"token": "private-role-b"}],
    }
    return {
        "schema_id": "p611_confirmation_original_cost_projection_v1",
        "validation_scope": "complete_bound_training_facts_only_not_file_or_execution_proof",
        "final_release_authorized": False,
        "outer_selection_scored": False,
        "training_result": deepcopy(DECLARATIONS["training_result"]),
        "cost_interpretation": deepcopy(DECLARATIONS["cost_interpretation"]),
        "cells": [
            {**ROLE, "arm": name, "method_facts": {"invented": index, "unknown": None}}
            for index, name in enumerate(ARMS)
        ],
        "seed_contexts": [context],
        "work": {
            "by_seed": [{**ROLE, "cells": 2, "wake_updates": 48}],
            "totals": {"cells": 2, "wake_updates": 48},
            "maximum_transient_width": 9,
        },
    }


def _span_row(full: bytearray, context: Row) -> Row:
    # Independently embed only these tiny invented values at the known wire depths.
    row: Row = {**ROLE, "context_index": 0, "json_pointer": POINTER}
    for name in ("context", *CHILDREN):
        item = context if name == "context" else context[name]
        indent = b" " * (8 if name == "context" else 10)
        raw = json.dumps(item, indent=2, sort_keys=True).encode().replace(b"\n", b"\n" + indent)
        assert full.count(raw) == 1
        row[f"{name}_offset"] = full.index(raw)
        row[f"{name}_length"] = len(raw)
        row[f"{name}_sha256"] = sha256(raw).hexdigest()
    return row


def _invented(
    monkeypatch: pytest.MonkeyPatch, fault: str = ""
) -> tuple[bytearray, bytes, Row, Mock, Mock]:
    projection = _projection()
    declared = _identity(_encode(projection))
    context = projection["seed_contexts"][0]
    if fault == "private_proof":
        # Rebind the outer file and spans, leaving the stand-alone projection seal intact.
        context["training_roles"][-1]["token"] = "replacement-role"
    full = bytearray(
        _encode(
            {
                "schema_id": "p611_confirmation_original_cost_inspection_v1",
                "source_sha256": {"invented.py": "e" * 64},
                "cost_references": {
                    "deterministic_cost_repetition": True,
                    "final_release_authorized": False,
                    "outer_selection_scored": False,
                    "projection": projection,
                    "projection_identity": declared,
                    "schema_id": "p611_confirmation_original_cost_references_v1",
                    "scored_bundles_validated": False,
                    "statistical_seed_report_complete": False,
                    "training_references": {"bundles": []},
                    "validation_scope": "two_complete_original_train_readbacks_and_full_raw_cost_join_only",
                },
            }
        )
    )
    span = _span_row(full, context)
    compact = deepcopy(DECLARATIONS)
    for key in ("cells", "work", "training_result", "cost_interpretation"):
        compact[key] = deepcopy(projection[key])
    compact["full_projection_identity"] = declared
    compact["context_references"] = [{**ROLE, "json_pointer": POINTER}]
    for item in compact["complete_context_files"]:
        item["identity"] = _identity(full)

    # Re-admit both small envelopes after each edit so their links must still reconcile.
    if fault == "repeat":
        compact["complete_context_files"][1]["identity"]["byte_count"] += 1
    elif fault == "arm_facts":
        compact["cells"][-1]["method_facts"]["unknown"] = False
    elif fault == "work":
        compact["work"]["totals"]["wake_updates"] = 47
    elif fault == "training_result":
        compact["training_result"]["sha256"] = "b" * 64
    elif fault == "interpretation":
        compact["cost_interpretation"]["optimizer_updates"] = "invented-alternative"
    elif fault == "pointer":
        compact["context_references"][0]["json_pointer"] = (
            "/cost_references/projection/seed_contexts/1"
        )
    elif fault == "seed":
        span["seed"] = 102
    elif fault == "boundary":
        span["training_roles_offset"] += 1

    raw = _encode(compact)
    assert len(full) + len(raw) < 32 * 1024
    monkeypatch.setattr(addresses, "FULL_PIN", _pin(full))
    monkeypatch.setattr(addresses, "COST_PIN", _pin(raw))
    monkeypatch.setattr(addresses, "PROJECTION_PIN", (declared["byte_count"], declared["sha256"]))
    monkeypatch.setattr(addresses, "OFFSET_COUNT", 1)
    cell_rows = [
        {**ROLE, "cell_index": i, "context_index": 0, "arm": arm} for i, arm in enumerate(ARMS)
    ]
    cells = Mock(return_value=cell_rows)
    ranges = Mock(return_value=[span.copy()])
    monkeypatch.setattr(addresses, "compact_rows", cells)
    monkeypatch.setattr(addresses, "spans", ranges)
    decode = addresses._decode

    def compact_only(body: bytes) -> Row:
        assert body == raw
        return decode(body)

    monkeypatch.setattr(addresses, "_decode", compact_only)
    if fault == "full_pin":
        full[0] = ord("!")
    elif fault == "compact_pin":
        raw = b"!" + raw[1:]
    return full, raw, span, cells, ranges


def test_join_two_cells_to_one_public_context_without_decoding_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    full, raw, expected, cells, ranges = _invented(monkeypatch)
    full_pin = _pin(full)
    assert addresses.build_rows(full, raw) == [expected]
    cells.assert_called_once_with(raw)
    ranges.assert_called_once()
    assert ranges.call_args.args[0] is full
    assert _pin(full) == full_pin


@pytest.mark.parametrize(
    "fault",
    [
        "full_pin",
        "compact_pin",
        "private_proof",
        "repeat",
        "arm_facts",
        "work",
        "training_result",
        "interpretation",
        "pointer",
        "seed",
        "boundary",
    ],
)
def test_refuse_unbound_proof_or_changed_compact_fact(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    full, raw, _, cells, ranges = _invented(monkeypatch, fault)
    with pytest.raises(ValueError):
        addresses.build_rows(full, raw)
    if fault in ("full_pin", "compact_pin"):
        cells.assert_not_called()
        ranges.assert_not_called()
