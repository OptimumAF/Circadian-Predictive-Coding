"""Public register cross-check and invented in-memory P6.3 controls only."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import pytest

import src.app.historical_sleep_preflight as saved

Row = dict[str, Any]
FAMILY = "p63-sleep-factor-preflight"
PREFIX = "artifacts/runs/"
PROTOCOL = "continual_sleep_factor_train_only_v1"
RSS = 256 * 1024 * 1024
SEEDS = [67, 71, 73]
ARMS = [
    "backprop_8",
    "pc_8",
    "neutral_sham",
    "structure_only",
    "homeostasis_only",
    "gating_sham",
    "gating_reset",
    "backprop_12",
    "pc_12",
]
ROLES = {
    "a_train": 72,
    "a_inner_guard": 24,
    "a_outer_selection": 24,
    "b_train": 36,
    "b_inner_guard": 12,
    "b_outer_selection": 12,
}


def _key(index: int, kind: str) -> str:
    run = FAMILY if index == 0 else FAMILY + "-repeat"
    return f"{run}/sleep-factor-preflight.{kind}.json"


KEYS = [_key(i, kind) for i in range(2) for kind in ("request", "result", "audit")]


def test_tracked_register_binds_every_pin() -> None:
    root = Path(__file__).resolve().parents[1]
    register = root / "constraints/published-run-environments-2026-10-06.publications.json"
    with register.open("rb") as stream:
        raw = stream.read(8 * 1024 * 1024)
    assert len(raw) < 8 * 1024 * 1024
    data = json.loads(raw)
    assert data["schema_id"] == "original_publication_register_v2"
    (family,) = [item for item in data["publications"] if item["id"] == FAMILY]
    assert family["kind"] == "development_preflight"
    paths = [PREFIX + key for key in KEYS]
    assert Counter(family["original_paths"]) == Counter(paths)
    members = [
        row
        for row in data["records"]
        if FAMILY in row["publication_ids"] or row["path"].startswith(PREFIX + FAMILY)
    ]
    assert Counter(row["path"] for row in members) == Counter(paths)
    pins = {}
    for row in members:
        assert row["publication_ids"] == [FAMILY]
        metadata = row["original_saved_metadata"]
        assert metadata["path"] == row["path"]
        assert row["identity"] == metadata["identity"]
        identity = row["identity"]
        pins[row["path"].removeprefix(PREFIX)] = (identity["byte_count"], identity["sha256"])
    assert saved.PINS == pins
    assert sum(size for size, _ in pins.values()) == 105_888


def _json(row: Row) -> bytes:
    return json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(body: bytes) -> str:
    return sha256(body).hexdigest()


def _arm(name: str, guard: str) -> Row:
    width = 12 if name.endswith("_12") else 8
    structural = name == "structure_only"
    peak = 9 if structural else width
    backprop = name.startswith("backprop")
    chemistry = 0.45 if name == "gating_reset" else 1.0
    event = None
    if name in ARMS[2:7]:
        event = dict(
            outcome="accepted",
            guard_role_hash=guard,
            guard_pre_accuracy=0.625,
            guard_post_accuracy=0.625,
            guard_evaluations=2,
            replay_updates=0,
            width_before=8,
            proposed_width=8,
            width_after=8,
            transient_peak_width=peak,
            proposed_split_pairs=[[0, 8]] if structural else [],
            applied_split_pairs=[[0, 8]] if structural else [],
            proposed_removed_prune_ids=[1] if structural else [],
            applied_removed_prune_ids=[1] if structural else [],
            chemical_before_mean=1.0,
            chemical_proposed_mean=chemistry,
            chemical_final_mean=chemistry,
        )
    changed = structural or name == "homeostasis_only"
    return dict(
        name=name,
        wake_updates=24,
        wake_presentations=1296,
        latent_inference_loops=0 if backprop else 48,
        example_inference_iterations=0 if backprop else 2592,
        replay_updates=0,
        width_initial=width,
        width_final=width,
        width_peak=peak,
        parameters_initial=4 * width + 1,
        parameters_final=4 * width + 1,
        parameters_peak=4 * peak + 1,
        initial_parameter_sha256=f"{width:064x}",
        pre_sleep_parameter_sha256="1" * 64,
        post_sleep_parameter_sha256="2" * 64 if changed else "1" * 64,
        final_parameter_sha256="3" * 64,
        minimum_a_plasticity=0.912345678901234 if name.startswith("gating_") else None,
        sleep=event,
    )


def _seed(seed: int) -> Row:
    hashes = {key: f"{seed * 10 + i:064x}" for i, key in enumerate(ROLES)}
    arms = [_arm(name, hashes["a_inner_guard"]) for name in ARMS]
    if seed == 73:
        # Keep the proposal and high-water mark even for a refused change.
        structural = arms[3]
        structural["post_sleep_parameter_sha256"] = structural["pre_sleep_parameter_sha256"]
        structural["sleep"].update(
            outcome="rolled_back",
            guard_post_accuracy=0.5,
            applied_split_pairs=[],
            applied_removed_prune_ids=[],
        )
    return dict(
        seed=seed,
        role_hashes=hashes,
        role_counts=dict(ROLES),
        arms=arms,
        final_released=False,
    )


def _result() -> Row:
    source = dict(
        training=dict(
            hidden_dim=8,
            phase_a_epochs=12,
            phase_b_epochs=12,
            circadian_sleep_interval_phase_a=12,
            circadian_sleep_interval_phase_b=12,
        ),
        inner_guard_fraction=0.2,
        outer_selection_fraction=0.2,
        guard_drop_tolerance=0.0,
        protocol_id="continual_arrived_roles_v6",
    )
    manifest = dict(
        source=source,
        seeds=SEEDS,
        confirmation_seeds=[151, 157, 163, 167, 173, 179, 181, 191, 193, 197],
        arms=ARMS,
        width=8,
        planned_width=12,
        epochs_per_phase=12,
        guard_drop_tolerance=0.0,
        max_optimizer_updates=700,
        max_process_rss_bytes=RSS,
        protocol_id=PROTOCOL,
    )
    return dict(
        protocol_id=PROTOCOL,
        manifest=manifest,
        seed_results=[_seed(seed) for seed in SEEDS],
        final_released=False,
        outer_selection_scored=False,
    )


def _request(index: int, manifest: Row) -> Row:
    return dict(
        schema_id="p63_sleep_factor_preflight_request_v1",
        manifest=deepcopy(manifest),
        manifest_sha256=_digest(_json(manifest)),
        source_sha256=dict(saved._SOURCES),
        adapter_sha256=saved._ADAPTER,
        planned_optimizer_updates=648,
        wall_limit_seconds=120,
        max_process_rss_bytes=RSS,
        command=[
            f"D:/PRIVATE-SHELL-{index}/python.exe",
            "-m",
            "scripts.run_p63_sleep_factor_preflight",
            "--worker",
        ],
        python_version="3.11.0",
        numpy_version="1.24.0",
        started_utc=f"2026-01-0{index + 1}T00:00:00+00:00",
    )


def _audit(index: int, request: bytes, result: bytes) -> Row:
    return dict(
        schema_id="p63_sleep_factor_preflight_audit_v1",
        status="completed",
        protocol_id=PROTOCOL,
        seed_count=3,
        cell_count=27,
        guarded_sleep_attempts=15,
        planned_optimizer_updates=648,
        process_rss=dict(
            pid=20 + index,
            start_bytes=1024,
            peak_bytes=1500 + index,
            sample_count=4,
            interval_seconds=0.005,
        ),
        request_sha256=_digest(request),
        result_sha256=_digest(result),
        elapsed_seconds=0.123456789123456 if index == 0 else 0.987654321987654,
    )


def _pair(case: str) -> dict[str, bytes]:
    result = _result()
    seeds = result["seed_results"]
    arms = seeds[-1]["arms"]
    if case == "short":
        arms.pop()
    elif case == "order":
        arms.reverse()
    elif case == "outer":
        result["outer_selection_scored"] = True
    elif case == "release":
        seeds[1]["final_released"] = True
    elif case == "absent":
        arms[2]["sleep"] = None
    elif case == "extra-event":
        arms[1]["sleep"] = arms[2]["sleep"]
    elif case == "role":
        arms[2]["sleep"]["guard_role_hash"] = seeds[-1]["role_hashes"]["a_outer_selection"]
    elif case == "split":
        seeds[0]["arms"][3]["sleep"]["applied_split_pairs"] = []
    elif case == "rollback":
        arms[3]["sleep"]["applied_removed_prune_ids"] = [1]
    elif case == "proposal":
        arms[3]["sleep"]["proposed_split_pairs"] = []
    elif case == "gating":
        arms[6]["minimum_a_plasticity"] = 1.0
    elif case == "parity":
        arms[2]["final_parameter_sha256"] = "f" * 64
    elif case == "updates":
        arms[7]["wake_updates"] -= 1
    elif case == "chemistry":
        arms[6]["sleep"]["chemical_final_mean"] = 1.0

    bodies: dict[str, bytes] = {}
    for i in range(2):
        request = _request(i, result["manifest"])
        if i and case == "manifest":
            request["manifest_sha256"] = "0" * 64
        if i and case == "command":
            request["command"].pop()
        req = _json(request)
        body = _json(result)
        if i and case == "different":
            body += b" "
        audit = _audit(i, req, body)
        if i and case == "cross":
            audit["request_sha256"] = _digest(bodies[_key(0, "request")])
        if i and case == "stale":
            audit["result_sha256"] = "a" * 64
        if i and case == "rss":
            audit["process_rss"]["peak_bytes"] = RSS + 1
        if i and case == "pid":
            audit["process_rss"]["pid"] = True
        if i and case == "attempts":
            audit["guarded_sleep_attempts"] = 14
        raw = _json(audit)
        if i and case == "overflow":
            raw = raw.replace(b"0.987654321987654", b"1e999")
        if i and case == "duplicate":
            raw = b'{"status":"completed",' + raw[1:]
        if i and case == "syntax":
            raw = raw[:-1]
        if i and case == "array":
            raw = b"[]"
        bodies[_key(i, "request")] = req
        bodies[_key(i, "result")] = body
        bodies[_key(i, "audit")] = raw
    return bodies


def _pin(monkeypatch: pytest.MonkeyPatch, bodies: dict[str, bytes]) -> None:
    assert sum(map(len, bodies.values())) < 105_888
    monkeypatch.setattr(saved, "PINS", {k: (len(v), _digest(v)) for k, v in bodies.items()})


def test_preserve_both_costs_and_full_cells_without_private_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bodies = _pair("valid")
    _pin(monkeypatch, bodies)
    view = saved.build_view(bodies)
    assert _json(view["result"]) == bodies[_key(0, "result")]
    audits = [_json(audit) for audit in view["audits"]]
    assert audits == [bodies[_key(i, "audit")] for i in range(2)]
    expected = []
    for i in range(2):
        request = json.loads(bodies[_key(i, "request")])
        del request["command"]
        expected.append(request)
    assert view["requests"] == expected
    assert b"PRIVATE-SHELL" not in _json(view)
    assert view["pins"] == {k: {"bytes": len(v), "sha256": _digest(v)} for k, v in bodies.items()}
    assert view["scope"]["historical_train_only"] is True
    assert view["scope"]["byte_identical_repeat"] is True
    assert view["scope"]["independent_replicates"] is False
    assert view["scope"]["uncertainty_reported"] is False


@pytest.mark.parametrize("key", KEYS)
def test_reject_same_length_byte_change(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    bodies = _pair("valid")
    _pin(monkeypatch, bodies)
    bodies[key] = bodies[key].replace(b"1", b"2", 1)
    with pytest.raises(ValueError, match="byte pin"):
        saved.build_view(bodies)


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "extra",
        "different",
        "overflow",
        "duplicate",
        "syntax",
        "array",
        "manifest",
        "command",
        "cross",
        "stale",
        "rss",
        "pid",
        "attempts",
        "short",
        "order",
        "outer",
        "release",
        "absent",
        "extra-event",
        "role",
        "split",
        "rollback",
        "proposal",
        "gating",
        "parity",
        "updates",
        "chemistry",
    ],
)
def test_refuse_rebound_inconsistency(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    bodies = _pair(case)
    _pin(monkeypatch, bodies)
    if case == "missing":
        del bodies[_key(1, "result")]
    if case == "extra":
        bodies["extra"] = b"0"
    with pytest.raises(ValueError):
        saved.build_view(bodies)
