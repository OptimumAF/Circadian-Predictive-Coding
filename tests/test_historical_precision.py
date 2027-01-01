"""Custody and declaration checks on invented JSON only, without forecasting."""

from copy import deepcopy
from hashlib import sha256
import json
from typing import Any

import pytest

from src.app import historical_precision as projection

Row = dict[str, Any]


def _encode(body: Row) -> bytes:
    return (
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        + "\n"
    ).encode()


def _identity(raw: bytes) -> Row:
    assert 0 < len(raw) <= 12 * 1024
    return {"sha256": sha256(raw).hexdigest(), "byte_count": len(raw)}


def _admit(monkeypatch, pilot: Row, feasibility: Row) -> dict[str, bytes]:
    bodies = {}
    for name in projection.PINS:
        bodies[name] = _encode(pilot if "pilot-variability" in name else feasibility)
    assert len(bodies) == 4
    monkeypatch.setattr(
        projection,
        "PINS",
        {name: (len(raw), _identity(raw)["sha256"]) for name, raw in bodies.items()},
    )
    return bodies


@pytest.fixture
def vectors(monkeypatch):
    # The row validator has separate controls. Check which intact declarations cross the seam.
    calls: list[tuple[Row, Row]] = []

    def validate(pilot, feasibility):
        calls.append((pilot, feasibility))

    monkeypatch.setattr(projection, "validate_vectors", validate)
    return calls


def _digest(row: Row) -> str:
    return sha256(_encode(row).removesuffix(b"\n")).hexdigest()


@pytest.fixture
def declarations(monkeypatch) -> tuple[Row, Row]:
    # Invented arm and role labels, literal work caps from the published specification.
    families: list[Row] = []
    geometry = (
        ("gating", 3, 1, 1, 720),
        ("replay", 8, 3, 1, 2280),
        ("sleep", 9, 3, 4, 2160),
        ("schedule", 11, 9, 7, 3380),
        ("combined", 17, 22, 10, 5160),
        ("parent", 8, 20, 13, 1920),
    )
    for name, width, count, start, cap in geometry:
        arms = [f"a{i}" for i in range(width)]
        contrasts = [[a, b] for b in arms for a in arms if a != b]
        families.append(
            dict(
                name=name,
                arms=arms,
                contrasts=contrasts[:count],
                seeds=list(range(100 * start, 100 * start + 10)),
                development_seeds=[start, start + 1, start + 2],
                expected_final_counts=[40, 40],
                maximum_optimizer_updates=cap,
            )
        )
    manifest: Row = dict(deepcopy(projection._MANIFEST), families=families)
    digest = _digest(manifest)
    monkeypatch.setattr(projection, "_TRAIN_MANIFEST_SHA256", digest)
    analysis: Row = deepcopy(projection._ANALYSIS)
    analysis["train_manifest_sha256"] = digest
    analysis["families"] = [
        {key: family[key] for key in ("name", "arms", "seeds", "contrasts")}
        | {"final_counts": [40, 40]}
        for family in families
    ]
    ledger = _identity(b"invented ledger")
    monkeypatch.setattr(projection, "_LEDGER", ledger.copy())
    pilot: Row = {
        "schema_id": "p67_complete_retrospective_pilot_variability_v1",
        "input_bindings": {
            "complete_development_inputs": _identity(b"invented"),
            "complete_development_ledger": ledger,
            "analysis_contract_sha256": _digest(analysis),
        },
        "original_manifest": manifest,
        "original_analysis_contract": analysis,
        "coverage": deepcopy(projection._COVERAGE),
        "vectors": [{} for _ in range(116)],
        "evidence_timing": "retrospective_after_original_confirmation",
        "prospective_sample_size_justification": False,
        "original_p67_acceptance_complete": False,
        "new_training_scoring_or_final_access": False,
        "interpretation": deepcopy(projection._INTERPRETATION),
    }
    feasibility: Row = {
        "schema_id": "p67_complete_prospective_precision_feasibility_v1",
        "coverage": deepcopy(pilot["coverage"]),
        "contract": deepcopy(projection._PRECISION),
        "original_input_bindings": deepcopy(pilot["input_bindings"]),
        "vectors": [{} for _ in range(116)],
        "work_budget": deepcopy(projection._BUDGET),
        "precision_objective_supported_by_all_bounds": False,
        "conditional_normal_sensitivity_target_met_count": 0,
        "conditional_normal_sensitivity_unresolved_count": 26,
        "interpretation": "model_sensitivity_and_conservative_bounded_feasibility_only_not_necessary_counts_measured_intervals_power_or_prospective_execution_authority",
        "new_confirmation_authorized": False,
        "untouched_role_seed_binding_complete": False,
        "original_p67_acceptance_complete": False,
    }
    return pilot, feasibility


def _link(pilot: Row, feasibility: Row) -> None:
    feasibility["complete_original_pilot_identity"] = _identity(_encode(pilot))


def test_keep_both_complete_declarations_and_the_historical_boundary(
    monkeypatch, declarations, vectors
):
    pilot, feasibility = declarations
    pilot["vectors"][3] = {"opaque": [None, "marker", False]}
    feasibility["vectors"][-1] = {"inert": "retained"}
    _link(pilot, feasibility)
    bodies = _admit(monkeypatch, pilot, feasibility)
    view = projection.build_view(bodies)
    assert vectors == [(pilot, feasibility)]
    assert set(view) == {"scope", "pilot", "feasibility", "pins"}
    assert view["pilot"] == pilot and view["feasibility"] == feasibility
    assert view["pins"] == {
        name: {"bytes": len(body), "sha256": sha256(body).hexdigest()}
        for name, body in bodies.items()
    }
    scope = view["scope"]
    assert scope["schema_id"] == "p67_historical_precision_view_v1"
    assert scope["historical_only"] is True
    assert scope["repeat_adds_replications"] is False
    assert scope["new_confirmation_authorized"] is False
    assert scope["original_p67_acceptance_complete"] is False


def test_vector_refusal_stops_the_projection(monkeypatch, declarations):
    def refuse(pilot, feasibility):
        raise ValueError("inert vector refusal")

    monkeypatch.setattr(projection, "validate_vectors", refuse)
    _link(*declarations)
    bodies = _admit(monkeypatch, *declarations)
    with pytest.raises(ValueError, match="inert vector refusal"):
        projection.build_view(bodies)


@pytest.mark.parametrize("fault", ["missing", "renamed", "short", "digest", "repeat"])
def test_all_four_bodies_are_admitted_before_first_decode(
    monkeypatch, declarations, fault, vectors
):
    _link(*declarations)
    bodies = _admit(monkeypatch, *declarations)
    last = next(reversed(bodies))
    if fault == "missing":
        del bodies[last]
    elif fault == "renamed":
        bodies["unexpected"] = bodies.pop(last)
    elif fault == "short":
        bodies[last] = bodies[last][:-1]
    elif fault == "digest":
        bodies[last] = bodies[last][::-1]
    else:
        bodies[last] += b" "
        projection.PINS[last] = (len(bodies[last]), _identity(bodies[last])["sha256"])
    monkeypatch.setattr(projection, "_decode", lambda raw: pytest.fail("decode before four pins"))
    with pytest.raises(ValueError):
        projection.build_view(bodies)
    assert vectors == []


@pytest.mark.parametrize("bad", [b'{"x":{"k":1,"k":2}}', b'{"x":NaN}', b'{"x":1e999}', b"[]"])
def test_decoder_refuses_ambiguous_or_nonfinite_declarations(bad):
    with pytest.raises(ValueError):
        projection._decode(bad)


@pytest.mark.parametrize(
    "path,value",
    [
        ("pilot.evidence_timing", "prospective"),
        ("pilot.prospective_sample_size_justification", 0),
        ("pilot.new_training_scoring_or_final_access", True),
        ("pilot.coverage.distinct_pilot_source_seeds", 18),
        ("pilot.original_analysis_contract.score_role", "pilot"),
        ("pilot.original_manifest.score_role", "pilot"),
        ("pilot.input_bindings.complete_development_ledger.sha256", "0" * 64),
        ("pilot.vectors", []),
        ("feasibility.complete_original_pilot_identity.byte_count", 1),
        ("feasibility.original_input_bindings.complete_development_inputs.sha256", "b" * 64),
        ("feasibility.work_budget.maximum_optimizer_updates", 16001),
        ("feasibility.work_budget.candidate_replications_per_family", 10.0),
        ("feasibility.contract.target_half_width", 0.5),
        ("feasibility.new_confirmation_authorized", True),
        ("feasibility.precision_objective_supported_by_all_bounds", True),
        ("feasibility.conditional_normal_sensitivity_unresolved_count", 0),
        ("feasibility.untouched_role_seed_binding_complete", True),
    ],
)
def test_repinning_both_attempts_cannot_change_gates_roles_budget_or_lineage(
    monkeypatch, declarations, vectors, path, value
):
    pilot, feasibility = declarations
    owner, *trail, leaf = path.split(".")
    target = pilot if owner == "pilot" else feasibility
    if owner == "feasibility":
        _link(pilot, feasibility)
    for field in trail:
        target = target[field]
    assert leaf in target
    target[leaf] = value
    if owner == "pilot":
        # Keep the second declaration linked when the pilot itself is what changed.
        feasibility["original_input_bindings"] = deepcopy(pilot["input_bindings"])
        _link(pilot, feasibility)
    bodies = _admit(monkeypatch, pilot, feasibility)
    with pytest.raises(ValueError):
        projection.build_view(bodies)
