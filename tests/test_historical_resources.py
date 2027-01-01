"""Inventory admission with invented envelopes and inert row validation only."""

from copy import deepcopy
from hashlib import sha256
import json
from typing import Any

import pytest

from src.app import historical_resources as resources

Row = dict[str, Any]
BRANCHES = ("rows", "contexts", "coverage", "work", "measurement_gaps", "field_contract")
PRIVATE_PID = 81924731
ORIGINAL = "p610-resource-inventory/resource-inventory.result.json"
REPEAT = "p610-resource-inventory-repeat/resource-inventory.result.json"
# Public declarations in docs/p610-resource-inventory.md. All host details are fabricated.
DECLARED = (
    ("train", False, 44.2459790, 32.5046013, 462479360),
    ("train", True, 44.6588728, 32.6507508, 462348288),
    ("scored", False, 71.0737686, 68.5221003, 234356736),
    ("scored", True, 70.6688824, 68.2845622, 234295296),
)


def _pin(body: bytes) -> tuple[int, str]:
    assert 0 < len(body) <= 24 * 1024
    return len(body), sha256(body).hexdigest()


def _admit(monkeypatch, inventory: Row) -> dict[str, bytes]:
    body = json.dumps(inventory, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    monkeypatch.setattr(resources, "PINS", dict.fromkeys((ORIGINAL, REPEAT), _pin(body)))
    return {ORIGINAL: body, REPEAT: body}


@pytest.fixture
def accepted(monkeypatch):
    # Separate controls reconcile the actual grid. This seam observes just the handoff.
    calls: list[Row] = []
    monkeypatch.setattr(resources, "validate_rows", calls.append)
    return calls


def _segment(index: int) -> Row:
    kind, repeat, wall, worker, peak = DECLARED[index]
    _, _, start, _, count = resources._OBSERVATIONS[index]
    stem = f"p67-confirmation-{kind}" + ("-repeat" if repeat else "")
    return {
        "kind": kind,
        "repeat": repeat,
        "audit_path": f"artifacts/runs/{stem}/confirmation-{kind}.audit.json",
        "audit_identity": deepcopy(resources._AUDITS[index]),
        "scope": resources._SEGMENT_LABEL,
        "wall_time": dict(
            value=wall, unit="seconds", status="measured", source_pointer="/elapsed_seconds"
        ),
        "worker_time": dict(
            value=worker,
            unit="seconds",
            status="measured",
            source_pointer="/worker_elapsed_seconds",
        ),
        "sampled_RSS": {
            "value": dict(
                pid=PRIVATE_PID + index,
                start_bytes=start,
                peak_bytes=peak,
                sample_count=count,
                interval_seconds=0.005,
            ),
            "unit": "RSS_bytes_and_seconds",
            "status": "measured",
            "source_pointer": "/process_rss",
            "reason": "sampled_absolute_process_segment_not_continuous_peak_or_isolated_model_storage",
        },
        "observed_optimizer_updates": deepcopy(resources._OBSERVED_UPDATES),
    }


def _provenance() -> Row:
    sources = {"private_host": "c" * 64}
    canonical = json.dumps(sources, sort_keys=True, separators=(",", ":")).encode()
    return {
        "validation_scope": resources._PROVENANCE_SCOPE,
        "source_sha256": sources,
        "source_map_sha256": sha256(canonical).hexdigest(),
        "inputs": {"private_invocation": "private_host"},
        "complete_saved_cost_inspections_read": 2,
        "new_measurement_training_or_final_access": False,
    }


@pytest.fixture
def inventory() -> Row:
    return {
        **deepcopy(resources._DECLARATIONS),
        "provenance": _provenance(),
        "rows": [],
        "contexts": [],
        "coverage": deepcopy(resources._COVERAGE),
        "work": {
            "totals": deepcopy(resources._TOTALS),
            "by_seed": [],
            "maximum_transient_width": 14,
        },
        "run_resources": [_segment(index) for index in range(4)],
    }


def test_public_result_pair_matches_both_published_identities():
    identity = (15_490_091, "46b923ad046a2c980f60a6d2d6fc16f9415c7cfe1787893c2078c2263091821f")
    assert resources.PINS == {ORIGINAL: identity, REPEAT: identity}


def test_public_view_is_whitelisted_and_retains_all_four_process_observations(
    monkeypatch, inventory, accepted
):
    bodies = _admit(monkeypatch, inventory)
    expected = deepcopy(inventory)
    view = resources.build_view(bodies)
    assert accepted == [expected]
    assert set(view) == {*BRANCHES, "run_resources", "pins", "scope"}
    for name in BRANCHES:
        assert view[name] == expected[name]
    assert view["pins"] == {
        name: {"bytes": size, "sha256": digest} for name, (size, digest) in resources.PINS.items()
    }
    scope = view["scope"]
    assert scope["historical_only"] is True
    assert scope["source_schema_id"] == expected["schema_id"]
    assert scope["validation_scope"] == expected["validation_scope"]
    assert scope["replication"] == expected["replication"]
    assert scope["input_identities"] == expected["input_identities"]
    assert scope["new_measurement_training_or_final_access"] is False
    assert scope["original_P6_10_acceptance_complete"] is False
    assert scope["source_branch_sha256"] == {
        name: sha256(
            json.dumps(
                expected[name],
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            ).encode()
        ).hexdigest()
        for name in BRANCHES
    }
    for segment in expected["run_resources"]:
        del segment["audit_path"]
        del segment["sampled_RSS"]["value"]["pid"]
    assert view["run_resources"] == expected["run_resources"]
    public = json.dumps(view, allow_nan=False)
    assert '"pid"' not in public and '"audit_path"' not in public
    assert all(str(PRIVATE_PID + i) not in public for i in range(4))
    for label in ("private_host", "private_invocation", "source_sha256", "artifacts/runs/"):
        assert label not in public


def test_grid_refusal_stops_publication(monkeypatch, inventory):
    seen = []

    def refuse(record):
        seen.append(record)
        raise ValueError("inert grid refusal")

    monkeypatch.setattr(resources, "validate_rows", refuse)
    bodies = _admit(monkeypatch, inventory)
    with pytest.raises(ValueError):
        resources.build_view(bodies)
    assert seen == [inventory]


@pytest.mark.parametrize("fault", ["missing", "short", "hash", "repinned_repeat"])
def test_must_admit_the_entire_pair_before_decoding(monkeypatch, inventory, accepted, fault):
    bodies = _admit(monkeypatch, inventory)
    if fault == "missing":
        del bodies[REPEAT]
    elif fault == "short":
        bodies[REPEAT] = bodies[REPEAT][:-1]
    elif fault == "hash":
        bodies[REPEAT] = b"!" + bodies[REPEAT][1:]
    else:
        bodies[REPEAT] += b" "
        resources.PINS[REPEAT] = _pin(bodies[REPEAT])
    monkeypatch.setattr(resources, "_decode", lambda raw: pytest.fail("partial admission"))
    with pytest.raises(ValueError):
        resources.build_view(bodies)
    assert accepted == []


@pytest.mark.parametrize("raw", [b'{"z":{"n":5,"n":5}}', b'{"z":NaN}', b'{"z":1e999}'])
def test_ambiguous_or_unbounded_nested_declarations_are_refused(raw):
    with pytest.raises(ValueError):
        resources._decode(raw)


@pytest.mark.parametrize(
    "path,value",
    [
        ("new_measurement_training_or_final_access", True),
        ("original_P6_10_acceptance_complete", 0),
        ("replication", "repeat_is_another_replication"),
        ("run_resources.3.repeat", 1),
        ("run_resources.3.audit_identity.sha256", "0" * 64),
        ("run_resources.3.scope", "private_host"),
        ("run_resources.3.sampled_RSS.command", "private_invocation"),
        ("run_resources.3.sampled_RSS.value.sample_count", True),
        ("run_resources.3.sampled_RSS.value.peak_bytes", 512),
        ("run_resources.3.sampled_RSS.reason", "private_host"),
        ("run_resources.3.observed_optimizer_updates.by_model_kind.host", "private_host"),
        ("run_resources.3.observed_optimizer_updates.executed_updates", 15210.0),
        ("run_resources.3.wall_time.value", 0.5),
        ("run_resources.3.worker_time.source_pointer", "/command"),
    ],
)
def test_even_freshly_pinned_bodies_refuse_changed_worker_facts_or_scope(
    monkeypatch, inventory, accepted, path, value
):
    owner: Any = inventory
    *parts, leaf = path.split(".")
    for part in parts:
        owner = owner[int(part)] if isinstance(owner, list) else owner[part]
    if leaf not in {"command", "host"}:
        assert leaf in owner
    owner[leaf] = value
    bodies = _admit(monkeypatch, inventory)
    with pytest.raises(ValueError):
        resources.build_view(bodies)
