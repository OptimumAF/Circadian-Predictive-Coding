"""Synthetic cost envelope controls. No input files or linked contexts are opened."""

from __future__ import annotations

import json
from copy import deepcopy
from hashlib import sha256
from typing import Any

import pytest

from src.app import historical_cost_input as costs

Record = dict[str, Any]
_UPDATES = {
    "wake_updates": 24,
    "applied_replay_updates": 1,
    "rejected_executed_replay_updates": 0,
    "executed_optimizer_updates": 25,
}
_TOTALS = {
    **_UPDATES,
    "cells": 1,
    "guarded_attempts": 1,
    "guard_evaluations": 2,
    "guard_examples": 48,
    "retained_array_bytes_before_copies": 192,
}
_ROW = {
    **_UPDATES,
    "family": "sleep",
    "seed": 101,
    "arm": "one",
    "cell_index": 0,
    "context_index": 0,
    "width_initial": 8,
    "width_after_a": 10,
    "width_after_b": 9,
}


def _payload() -> Record:
    return {
        **deepcopy(costs.DECLARATIONS),
        "cells": [{"opaque": "private-cell"}],
        "context_references": [
            {
                "family": "sleep",
                "seed": 101,
                "json_pointer": "/cost_references/projection/seed_contexts/0",
            }
        ],
        "work": {
            "by_seed": [{**_TOTALS, "family": "sleep", "seed": 101, "maximum_transient_width": 14}],
            "totals": _TOTALS.copy(),
            "maximum_transient_width": 14,
        },
    }


def _bind(monkeypatch: pytest.MonkeyPatch, value: Record) -> bytes:
    raw = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    assert 0 < len(raw) <= 32 * 1024
    monkeypatch.setattr(costs, "PIN", (len(raw), sha256(raw).hexdigest()))
    monkeypatch.setattr(costs, "FAMILIES", {"sleep": ((101,), ("one",))})
    monkeypatch.setattr(costs, "TOTALS", value["work"]["totals"].copy())
    return raw


def test_declared_pin_and_single_public_handoff(monkeypatch: pytest.MonkeyPatch) -> None:
    assert costs.PIN == (
        1_608_771,
        "865112555b1323aeb873521053e51cc163b142ca82a6aa4a4d72aa08b01a3383",
    )
    value = _payload()
    assert value["complete_context_files"] == [
        {
            "path": f"artifacts/runs/p611-confirmation-costs{suffix}.json",
            "identity": {
                "byte_count": 112_635_395,
                "sha256": "214ce7ad00f61ca1aac8f85ad1381f50e9fc4235baeec59d7daf6043cc7d81dd",
            },
        }
        for suffix in ("", "-repeat")
    ]
    seen: list[Record] = []

    def project(decoded: Record) -> list[Record]:
        seen.append(decoded)
        return [_ROW.copy()]

    monkeypatch.setattr(costs, "project_cells", project)
    assert costs.build_rows(_bind(monkeypatch, value)) == [_ROW]
    assert seen == [value]


@pytest.mark.parametrize("fault", ["mutable", "truncated", "digest"])
def test_pin_admission_precedes_parse(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    raw = _bind(monkeypatch, _payload())
    supplied: Any = {"mutable": bytearray(raw), "truncated": raw[:-1], "digest": b" " + raw[1:]}[
        fault
    ]
    monkeypatch.setattr(costs, "_decode", lambda _: pytest.fail("parsed unbound bytes"))
    with pytest.raises(ValueError):
        costs.build_rows(supplied)


@pytest.mark.parametrize(
    "fault", ["repeat_path", "repeat_digest", "projection", "train", "source", "pointer"]
)
def test_rebound_body_still_requires_original_links(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    value = _payload()
    original, repeat = value["complete_context_files"]
    if fault == "repeat_path":
        repeat["path"] = original["path"]
    elif fault == "repeat_digest":
        repeat["identity"] = {**repeat["identity"], "sha256": "a" * 64}
    elif fault == "projection":
        projection = value["full_projection_identity"]
        projection["byte_count"] = float(projection["byte_count"])
    elif fault == "train":
        value["training_result"]["sha256"] = "b" * 64
    elif fault == "source":
        value["base_source_map_sha256"] = "c" * 64
    else:
        value["context_references"][0]["json_pointer"] = (
            "/cost_references/projection/seed_contexts/1"
        )
    monkeypatch.setattr(costs, "project_cells", lambda _: pytest.fail("projected an unbound input"))
    with pytest.raises(ValueError):
        costs.build_rows(_bind(monkeypatch, value))


@pytest.mark.parametrize("fault", ["bool_counter", "replay_split", "sleep_guard", "peak"])
def test_seed_work_checked_before_release(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    value = _payload()
    seed = value["work"]["by_seed"][0]
    row: Record = _ROW.copy()
    if fault == "bool_counter":
        seed["rejected_executed_replay_updates"] = False
    elif fault == "replay_split":
        # Preserve total optimizer work while swapping paid replay categories.
        row.update(applied_replay_updates=0, rejected_executed_replay_updates=1)
    elif fault == "sleep_guard":
        # Two passes over 12 examples would fit B, but sleep only guards A.
        seed["guard_examples"] = value["work"]["totals"]["guard_examples"] = 24
    else:
        row["width_after_b"] = 15

    raw = _bind(monkeypatch, value)
    seen: list[Record] = []

    def project(decoded: Record) -> list[Record]:
        seen.append(decoded)
        return [row]

    monkeypatch.setattr(costs, "project_cells", project)
    with pytest.raises(ValueError):
        costs.build_rows(raw)
    assert seen == [value]
