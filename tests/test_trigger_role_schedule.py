"""Use opaque phase tokens to check v13 ordering and its two actual release gates."""

import ast
from dataclasses import asdict
from hashlib import sha256
from inspect import Parameter, signature
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, get_type_hints

import pytest

from src.app import difficulty_matched_benchmark as owner
from src.app import sleep_trigger_comparison as trigger
from src.infra.continual_roles import PhaseDecisionRoles, PhaseSource
from src.infra.trigger_streams import TriggerPhaseSource


def test_trigger_comparison_keeps_concrete_defaults_types_and_wire_shape():
    for function in (trigger.train_unscored_trigger_study, trigger.run_trigger_comparison):
        provider = signature(function).parameters["source_factory"]
        assert provider.kind is Parameter.KEYWORD_ONLY
        assert provider.default is TriggerPhaseSource
        assert get_type_hints(function)["source_factory"] == Callable[[int, str, str], PhaseSource]
    assert (
        get_type_hints(trigger.UnscoredTriggerStudy)["roles"]
        == dict[tuple[str, int], dict[str, PhaseDecisionRoles]]
    )
    manifest = trigger.fixed_trigger_manifest()
    # Empty output shell for serialization only. The real preflight refuses an empty grid.
    shell = trigger.TriggerComparison(
        manifest.protocol_id, manifest, trigger.manifest_digest(manifest), ()
    )
    encoded = json.dumps(asdict(shell), sort_keys=True, separators=(",", ":")).encode()
    assert (
        sha256(encoded).hexdigest()
        == "4326220b62166907311793ffb32f8a5498a38b894f47eac54821523f1e3721fb"
    )
    assert trigger.__file__
    tree = ast.parse(Path(trigger.__file__).read_bytes())
    assert not any(
        isinstance(node, ast.ImportFrom) and node.module == "src.infra.continual_roles"
        for node in ast.walk(tree)
    )
    assert not hasattr(trigger, "split_phase_decision_roles")
    assert not hasattr(trigger, "release_final_test")


@pytest.mark.parametrize("stop", ["first_gate", "second_gate", "release", "score"])
def test_condition_pairs_remain_separate_and_all_arms_freeze_before_release(monkeypatch, stop):
    manifest = trigger.fixed_trigger_manifest()
    keys = [(condition, seed) for condition in manifest.conditions for seed in manifest.seeds]
    cells = [(condition, seed, arm) for condition, seed in keys for arm in manifest.arms]
    sequence = [(condition, seed, phase) for condition, seed in keys for phase in ("a", "b")]
    events: list[tuple[object, ...]] = []
    sources = {}
    phases = {}
    gates = 0

    def factory(seed, phase, condition, /):
        key = (condition, seed, phase)
        events.append(("source", *key))
        source = object()
        sources[source] = key
        return source

    def split(
        source,
        *,
        phase,
        seed,
        split_seed,
        inner_guard_fraction,
        outer_selection_fraction,
        expected_final_count,
    ):
        condition, expected_seed, expected_phase = sources[source]
        assert (seed, phase) == (expected_seed, expected_phase)
        assert (
            split_seed,
            inner_guard_fraction,
            outer_selection_fraction,
            expected_final_count,
        ) == (seed * 10 + {"a": 1, "b": 2}[phase], 0.2, 0.2, 40)
        events.append(("split", condition, seed, phase))
        role = SimpleNamespace(final_released=False, final_test=None)
        phases[condition, seed, phase] = role
        return role

    def cell(spec, pair, *, seed, condition, arm):
        assert spec is manifest
        assert list(pair) == ["a", "b"]
        for phase in ("a", "b"):
            assert pair[phase] is phases[condition, seed, phase]
        events.append(("cell", condition, seed, arm))
        return SimpleNamespace(
            facts=SimpleNamespace(
                condition=condition,
                seed=seed,
                arm=arm,
                initial_parameter_digest=seed,
                train_batch_hashes={"a": (), "b": ()},
                post_a_parameter_digest=(seed, arm),
            )
        )

    original_preflight = trigger.preflight_unscored_trigger_study

    def preflight(study):
        nonlocal gates
        gates += 1
        assert list(study.roles) == keys
        events.append(("gate", gates))
        if stop == "first_gate" or (stop == "second_gate" and gates == 2):
            # Alter only the sealed flag on a token to exercise the actual global gate.
            study.roles[keys[-1]]["b"].final_released = True
        original_preflight(study)

    class Halt(Exception):
        pass

    def release(role):
        key = next(key for key, token in phases.items() if role is token)
        events.append(("release", *key))
        if stop == "release" and key == sequence[4]:
            raise Halt("release")
        return SimpleNamespace(final_test=object())

    def before_scoring(*args):
        events.append(("score",))
        raise Halt("score")

    monkeypatch.setattr(owner, "split_phase_decision_roles", split)
    monkeypatch.setattr(owner, "release_final_test", release)
    monkeypatch.setattr(trigger, "train_trigger_trial", cell)
    monkeypatch.setattr(trigger, "_preflight_trial", lambda *_: None)
    monkeypatch.setattr(trigger, "preflight_unscored_trigger_study", preflight)
    monkeypatch.setattr(trigger, "make_trigger_model", before_scoring)
    if stop.endswith("gate"):
        with pytest.raises(ValueError, match="final role opened before preflight"):
            trigger.run_trigger_comparison(manifest, source_factory=factory)
    else:
        with pytest.raises(Halt, match=stop):
            trigger.run_trigger_comparison(manifest, source_factory=factory)

    expected = [
        *((action, *key) for key in sequence for action in ("source", "split")),
        *(("cell", *cell_id) for cell_id in cells),
        ("gate", 1),
    ]
    if stop != "first_gate":
        expected.append(("gate", 2))
    if stop in ("release", "score"):
        expected.extend(
            ("release", *key) for key in (sequence[:5] if stop == "release" else sequence)
        )
    if stop == "score":
        expected.append(("score",))
    assert events == expected
