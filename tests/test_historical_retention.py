"""Retained-byte view admission on invented envelopes and an inert row projector."""

from copy import deepcopy
from hashlib import sha256
import json
from typing import Any

import pytest

from src.app import historical_retention as retention

Row = dict[str, Any]
CANONICAL = "p610-retention-costs/retention-costs.result.json"
REPEAT = "p610-retention-costs-repeat/retention-costs.result.json"
MARKER = "invented_private_pointer"


def _digest(body: bytes) -> str:
    return sha256(body).hexdigest()


def _pin(body: bytes) -> tuple[int, str]:
    assert 0 < len(body) <= 24 * 1024
    return (len(body), _digest(body))


def _bind(monkeypatch, ledger: Row) -> dict[str, bytes]:
    raw = json.dumps(ledger, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    monkeypatch.setattr(retention, "PINS", dict.fromkeys((CANONICAL, REPEAT), _pin(raw)))
    return {CANONICAL: raw, REPEAT: raw}


def _bundle(name: str, work: Row) -> Row:
    identity = retention.TRAINING_ID
    return {
        "reference": {
            "name": name,
            "result_sha256": identity["sha256"],
            "result_bytes": identity["byte_count"],
        },
        "files": {"result": identity.copy()},
        "complete_readback": True,
        "work": deepcopy(work),
    }


def _proof(monkeypatch, work: Row) -> Row:
    sources = {MARKER: "d" * 64}
    digest = _digest(json.dumps(sources, sort_keys=True, separators=(",", ":")).encode())
    monkeypatch.setattr(retention, "SOURCE_COUNT", 1)
    monkeypatch.setattr(retention, "SOURCE_MAP_SHA256", digest)
    return {
        "validation_scope": "current_source_bound_two_complete_unchanged_original_training_readers_and_full_retention_projection",
        "source_sha256": sources,
        "source_map_sha256": digest,
        "inputs": {
            "inventory_handoff": deepcopy(retention.HANDOFF_ID),
            "inventory_files": [
                {
                    "directory": "artifacts/runs/p610-resource-inventory" + suffix,
                    "files": {"result": deepcopy(retention.INVENTORY_ID)},
                }
                for suffix in ("", "-repeat")
            ],
        },
        "training_references": {
            "schema_id": "p67_confirmation_scoring_train_references_v1",
            "training_cost_facts_reference_sha256": retention.TRAINING_ID["sha256"],
            "final_release_authorized": False,
            "confirmation_source_constructed": False,
            "outer_selection_scored": False,
            "final_released": False,
            "bundles": [_bundle(name, work) for name in ("canonical", "repeat")],
        },
        "complete_original_training_readers": 2,
        "new_measurement_training_or_final_access": False,
    }


@pytest.fixture
def ledger(monkeypatch) -> Row:
    # Tiny literal work declarations exercise seed joins independently of the row grid.
    monkeypatch.setattr(retention, "FAMILIES", {"gating": ((101, 103), ("ordinary_pc",))})
    counts = {
        "cells": 1,
        "wake_updates": 24,
        "applied_replay_updates": 1,
        "rejected_executed_replay_updates": 1,
        "executed_optimizer_updates": 26,
        "guarded_attempts": 1,
        "guard_evaluations": 2,
        "guard_examples": 36,
        "retained_array_bytes_before_copies": 192,
    }
    totals = {name: value * 2 for name, value in counts.items()}
    monkeypatch.setattr(retention, "WORK_TOTALS", totals.copy())
    work = {
        "totals": totals,
        "maximum_transient_width": 14,
        "by_seed": [
            dict(counts, family="gating", seed=seed, maximum_transient_width=14)
            for seed in (101, 103)
        ],
    }
    return {
        **deepcopy(retention.DECLARATIONS),
        "provenance": _proof(monkeypatch, work),
        "work": work,
        "rows": [{"sample_ids": [MARKER], "owned_array_fingerprints": [MARKER]}],
        "contexts": [
            {
                "family": "gating",
                "seed": seed,
                "roles_json_pointer": MARKER,
                "stages": {"after_b": {"owned_plus_shared_array_bytes_before_copies": 192}},
            }
            for seed in (101, 103)
        ],
    }


@pytest.fixture
def projected(monkeypatch):
    seen: list[Row] = []

    def project(source):
        seen.append(source)
        return ([{"family": "gating", "placeholder": 1}], [{"family": "gating", "placeholder": 2}])

    monkeypatch.setattr(retention, "project_rows", project)
    return seen


def test_canonical_and_repeat_declare_exact_inventory_and_ledger_pins():
    identity = (17_804_510, "3338c308a36425a82716e831bd276c46f6d2a2936d27afaec4930c239d04b970")
    assert retention.PINS == {CANONICAL: identity, REPEAT: identity}
    assert retention.INVENTORY_ID == {
        "byte_count": 15_490_091,
        "sha256": "46b923ad046a2c980f60a6d2d6fc16f9415c7cfe1787893c2078c2263091821f",
    }


def test_emit_only_public_branches_and_preserve_all_three_distinct_stages(
    monkeypatch, ledger, projected
):
    bodies = _bind(monkeypatch, ledger)
    view = retention.build_view(bodies)
    assert projected == [ledger]
    assert set(view) == {"pins", "scope", "coverage", "stage_totals", "rows", "contexts"}
    assert view["pins"] == {
        name: {"bytes": len(raw), "sha256": _digest(raw)} for name, raw in bodies.items()
    }
    scope = view["scope"]
    for field in (
        "schema_id",
        "original_training_result_identity",
        "original_resource_inventory_identity",
    ):
        assert scope[field] == ledger[field]
    for key, value in ledger["scope"].items():
        assert scope[key] == value
    assert scope["source_map_sha256"] == ledger["provenance"]["source_map_sha256"]
    assert scope["original_P6_10_acceptance_complete"] is False
    assert scope["new_measurement_training_or_final_access"] is False
    assert scope["stages_are_separate_checkpoints_not_additive_live_memory"] is True
    assert scope["per_arm_RSS_measured"] is scope["checkpoint_copy_bytes_measured"] is False
    assert view["coverage"] == ledger["coverage"]
    assert view["stage_totals"] == ledger["stage_totals"]
    assert set(view["stage_totals"]) == {"initial", "after_a", "after_b"}
    assert view["rows"] == [{"family": "gating", "placeholder": 1}]
    assert view["contexts"] == [{"family": "gating", "placeholder": 2}]
    public = json.dumps(view, allow_nan=False)
    for private in (
        MARKER,
        "artifacts/runs/",
        "roles_json_pointer",
        "owned_array_fingerprints",
        "sample_ids",
        "training_references",
        "source_sha256",
    ):
        assert private not in public


def test_failed_row_seam_cannot_publish_a_header_only_view(monkeypatch, ledger):
    calls = []

    def reject(source):
        calls.append(source)
        raise ValueError("inert row refusal")

    monkeypatch.setattr(retention, "project_rows", reject)
    bodies = _bind(monkeypatch, ledger)
    with pytest.raises(ValueError):
        retention.build_view(bodies)
    assert calls == [ledger]


@pytest.mark.parametrize("fault", ["missing", "truncated", "digest", "repinned_repeat"])
def test_reconcile_both_identities_before_decoding(monkeypatch, ledger, projected, fault):
    bodies = _bind(monkeypatch, ledger)
    if fault == "missing":
        del bodies[REPEAT]
    elif fault == "truncated":
        bodies[REPEAT] = bodies[REPEAT][:-1]
    elif fault == "digest":
        bodies[REPEAT] = b"!" + bodies[REPEAT][1:]
    else:
        bodies[REPEAT] += b" "
        retention.PINS[REPEAT] = _pin(bodies[REPEAT])
    monkeypatch.setattr(retention, "_decode", lambda raw: pytest.fail("premature decode"))
    with pytest.raises(ValueError):
        retention.build_view(bodies)
    assert projected == []


@pytest.mark.parametrize("raw", [b'{"m":{"k":0,"k":0}}', b'{"m":Infinity}', b'{"m":1e999}'])
def test_decoder_refuses_ambiguous_numbers_and_duplicate_nested_fields(raw):
    with pytest.raises(ValueError):
        retention._decode(raw)


@pytest.mark.parametrize(
    "path,value",
    [
        ("new_measurement_training_or_final_access", True),
        ("original_P6_10_acceptance_complete", 0),
        ("scope.stages_are_separate_checkpoints_not_additive_live_memory", False),
        ("coverage.owned_array_pairs", 3200.0),
        ("stage_totals.after_a.shared_fifo_array_bytes", 0),
        ("original_resource_inventory_identity.sha256", "0" * 64),
        ("provenance.source_sha256." + MARKER, "e" * 64),
        ("provenance.inputs.inventory_files.1.files.result.sha256", "a" * 64),
        ("provenance.training_references.final_released", True),
        ("provenance.training_references.bundles.1.reference.name", "canonical"),
        ("provenance.training_references.bundles.1.work.maximum_transient_width", 15),
        ("work.by_seed.0.rejected_executed_replay_updates", True),
        ("work.by_seed.1.guard_evaluations", 3),
        ("contexts.1.stages.after_b.owned_plus_shared_array_bytes_before_copies", 0),
    ],
)
def test_repinning_both_bodies_cannot_change_roles_links_or_work(
    monkeypatch, ledger, projected, path, value
):
    target: Any = ledger
    *trail, field = path.split(".")
    for key in trail:
        target = target[int(key)] if isinstance(target, list) else target[key]
    assert field in target
    target[field] = value
    if field == "guard_evaluations":
        # Keep the grand total intact while swapping one evaluation between seeds.
        ledger["work"]["by_seed"][0]["guard_evaluations"] = 1
    if path.startswith("work."):
        # Keep both embedded reader declarations aligned to isolate the work check.
        for bundle in ledger["provenance"]["training_references"]["bundles"]:
            bundle["work"] = deepcopy(ledger["work"])
    bodies = _bind(monkeypatch, ledger)
    with pytest.raises(ValueError):
        retention.build_view(bodies)
    assert projected == []
