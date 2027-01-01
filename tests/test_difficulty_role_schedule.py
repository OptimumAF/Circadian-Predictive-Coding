"""Check the v11/v12 A/B intake and global seals with inert provider doubles."""

import ast
from dataclasses import asdict
from hashlib import sha256
from inspect import signature
import json
from pathlib import Path
from typing import Any, Callable, get_type_hints

import pytest

from src.app import difficulty_matched_benchmark as difficulty
from src.app import structural_rank_comparison as rank
from src.infra.continual_roles import PhaseDecisionRoles, PhaseSource
from src.infra.difficulty_streams import DifficultyPhaseSource


def test_provider_ownership_preserves_resolved_public_types_and_defaults():
    assert rank.__file__
    tree = ast.parse(Path(rank.__file__).read_bytes())
    assert not any(
        isinstance(node, ast.ImportFrom) and node.module == "src.infra.continual_roles"
        for node in ast.walk(tree)
    )
    assert not hasattr(rank, "release_final_test")
    assert not hasattr(rank, "split_phase_decision_roles")
    for run in (
        difficulty.run_difficulty_comparison,
        rank.train_unscored_structural_rank_study,
        rank.run_structural_rank_comparison,
    ):
        factory = signature(run).parameters["source_factory"]
        assert factory.kind is factory.KEYWORD_ONLY and factory.default is DifficultyPhaseSource
        assert get_type_hints(run)["source_factory"] == Callable[[int, str], PhaseSource]
    assert (
        get_type_hints(rank.UnscoredRankStudy)["roles_by_seed"]
        == dict[int, dict[str, PhaseDecisionRoles]]
    )


def test_empty_result_envelopes_keep_the_existing_manifest_and_wire_identity():
    # These are empty serialization controls. Neither study accepts zero trials.
    v11 = difficulty.fixed_difficulty_manifest()
    v12 = rank.fixed_structural_rank_manifest()
    controls = (
        (
            difficulty.DifficultyComparison(
                v11.protocol_id, v11, difficulty._manifest_digest(v11), ()
            ),
            "dada4d7d83b0af0a3f3201d7572117e755ad2c3d3ab1dfe59bae7a8b392ab737",
        ),
        (
            rank.StructuralRankComparison(v12.protocol_id, v12, rank._manifest_digest(v12), ()),
            "19c731a13cd1feb1e2a4be60d78f371a0c92425bbc58eef990f3b2dbeaabf83b",
        ),
    )
    for envelope, expected in controls:
        encoded = json.dumps(asdict(envelope), sort_keys=True, separators=(",", ":")).encode()
        assert sha256(encoded).hexdigest() == expected


@pytest.mark.parametrize(("version", "abort_at"), [(11, 1), (11, 0), (12, 1), (12, 2), (12, 0)])
def test_global_freeze_precedes_every_release_and_scoring_waits_for_both_seeds(
    monkeypatch, version, abort_at
):
    # Stop on the fourth release. Success up to that point requires every trial
    # and each applicable preflight to have finished in the prescribed order.
    events: list[tuple[object, ...]] = []
    inputs: dict[tuple[int, str], object] = {}
    bindings: dict[int, dict[str, object]] = {}
    trials: list[object] = []

    def factory(seed, phase):
        events.append(("source", seed, phase))
        inputs[seed, phase] = object()
        return inputs[seed, phase]

    def split(
        source,
        *,
        seed,
        phase,
        split_seed,
        inner_guard_fraction,
        outer_selection_fraction,
        expected_final_count,
    ):
        assert source is inputs[seed, phase]
        assert (
            split_seed,
            inner_guard_fraction,
            outer_selection_fraction,
            expected_final_count,
        ) == (10 * seed + {"a": 1, "b": 2}[phase], 0.2, 0.2, 40)
        events.append(("split", seed, phase))
        role = object()
        bindings.setdefault(seed, {})[phase] = role
        return role

    def train(manifest, phases, *, seed, **kwargs):
        assert list(phases) == ["a", "b"] and phases == bindings[seed]
        events.append(("trial", seed))
        token = object()
        trials.append(token)
        return token

    checks = 0

    def gate(manifest, actual, by_seed):
        nonlocal checks
        checks += 1
        assert list(actual) == trials
        assert by_seed == bindings
        events.append(("gate", len(trials)))
        if checks == abort_at:
            raise FreezeStop("preflight")

    def rank_gate(study):
        gate(study.manifest, study.trials, study.roles_by_seed)

    class FreezeStop(Exception):
        pass

    def release(role):
        events.append(("release", role))
        if role is bindings[seeds[-1]]["b"]:
            raise FreezeStop("release")
        return object()

    def premature(*args, **kwargs):
        raise AssertionError("scoring advanced before release completed")

    monkeypatch.setattr(difficulty, "split_phase_decision_roles", split)
    monkeypatch.setattr(difficulty, "release_final_test", release)
    monkeypatch.setattr(difficulty, "_train_trial", train)
    monkeypatch.setattr(difficulty, "_preflight", gate)
    monkeypatch.setattr(difficulty, "_make_model", premature)
    monkeypatch.setattr(rank, "train_structural_rank_trial", train)
    monkeypatch.setattr(rank, "preflight_unscored_study", rank_gate)
    monkeypatch.setattr(rank, "make_structural_model", premature)
    if version == 11:
        spec = difficulty.fixed_difficulty_manifest()
        seeds = spec.seeds
        with pytest.raises(FreezeStop, match="preflight" if abort_at else "release"):
            difficulty.run_difficulty_comparison(spec, source_factory=factory)
        per_seed, gates = 12, 1
    else:
        rank_spec = rank.fixed_structural_rank_manifest()
        seeds = rank_spec.seeds
        with pytest.raises(FreezeStop, match="preflight" if abort_at else "release"):
            rank.run_structural_rank_comparison(rank_spec, source_factory=factory)
        per_seed, gates = 16, 2

    ordered = [(seed, phase) for seed in seeds for phase in ("a", "b")]
    assert events == [
        *((op, seed, phase) for seed, phase in ordered for op in ("source", "split")),
        *(("trial", seed) for seed in seeds for _ in range(per_seed)),
        *(("gate", len(seeds) * per_seed) for _ in range(abort_at or gates)),
        *(("release", bindings[seed][phase]) for seed, phase in ordered if not abort_at),
    ]


def test_release_binds_original_objects_in_mapping_order_and_stops_at_first_error(monkeypatch):
    records: dict[int, dict[str, Any]] = {9: {"b": object(), "a": object()}, 1: {"a": object()}}
    bound = {id(row): object() for bucket in records.values() for row in bucket.values()}
    seen = []

    def release(row):
        seen.append(row)
        return bound[id(row)]

    monkeypatch.setattr(difficulty, "release_final_test", release)
    result = difficulty.release_difficulty_roles(records)
    assert seen == [records[9]["b"], records[9]["a"], records[1]["a"]]
    assert list(result) == [9, 1] and list(result[9]) == ["b", "a"]
    for seed, phases in records.items():
        for phase, original in phases.items():
            assert result[seed][phase] is bound[id(original)]

    def refuse(row):
        if row is records[9]["a"]:
            raise ValueError("sealed")
        assert row is records[9]["b"]
        return row

    monkeypatch.setattr(difficulty, "release_final_test", refuse)
    with pytest.raises(ValueError, match="sealed"):
        difficulty.release_difficulty_roles(records)


def test_intake_stops_at_the_original_split_error_before_any_later_seed(monkeypatch):
    seen = []
    manifest = difficulty.fixed_difficulty_manifest()
    refusal = ValueError("invalid development rows")

    def factory(seed, phase):
        seen.append(("source", seed, phase))
        return object()

    def split(source, *, seed, phase, **kwargs):
        seen.append(("split", seed, phase))
        if phase == "b":
            raise refusal
        return object()

    monkeypatch.setattr(difficulty, "split_phase_decision_roles", split)
    with pytest.raises(ValueError) as error:
        difficulty.prepare_difficulty_roles(manifest, factory)
    assert error.value is refusal
    assert seen == [
        (op, manifest.seeds[0], phase) for phase in ("a", "b") for op in ("source", "split")
    ]
