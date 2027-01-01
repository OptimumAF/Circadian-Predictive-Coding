"""Exercise the development intake contract and both real commands using opaque handles."""

from hashlib import sha256
import json
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import run_sleep_trigger_comparison as cli
from src.app import difficulty_matched_benchmark as owner
from src.app import sleep_trigger_comparison as comparison
from src.infra.continual_roles import PhaseDecisionRoles, split_phase_decision_roles
from src.infra.trigger_streams import TriggerPhaseSource


def test_inner_intake_works_without_outer_packages_or_arrays():
    # A fresh interpreter prevents an earlier application import from satisfying the check.
    program = """
import importlib.abc
from types import SimpleNamespace
import sys

class RefuseOuter(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("src.infra", "src.app", "src.adapters", "src.config", "numpy", "torch")):
            raise AssertionError(fullname)

sys.meta_path.insert(0, RefuseOuter())
sys.path.insert(0, sys.argv[1])
from src.core.phase_intake import prepare_phase_pairs

plan = SimpleNamespace(seeds=(7, 5), inner_guard_fraction=0.125, outer_selection_fraction=0.25, final_count=3)
tokens = [(7,"a"), (7,"b"), (5,"a"), (5,"b")]
seen = []
def source(seed, phase):
    assert (seed,phase) == tokens[len(seen)]
    return object()

def split(source, *, seed, phase, split_seed, inner_guard_fraction, outer_selection_fraction, expected_final_count):
    seen.append((seed,phase,split_seed,inner_guard_fraction,outer_selection_fraction,expected_final_count))
    return source

pairs = prepare_phase_pairs(plan, source, split)
assert seen == [(seed,phase,seed*10+i,0.125,0.25,3) for seed in (7,5) for i,phase in enumerate(("a","b"),1)]
assert list(pairs) == [7,5]
assert all(list(pair)==["a","b"] for pair in pairs.values())
"""
    subprocess.run(
        [sys.executable, "-I", "-B", "-S", "-c", program, str(Path(__file__).resolve().parents[1])],
        check=True,
        timeout=10,
    )


def test_concrete_provider_and_wire_classes_stay_at_their_original_paths():
    assert owner.split_phase_decision_roles is split_phase_decision_roles
    for item in (PhaseDecisionRoles, TriggerPhaseSource, split_phase_decision_roles):
        assert pickle.loads(pickle.dumps(item, protocol=4)) is item
    assert PhaseDecisionRoles.__module__ == "src.infra.continual_roles"
    assert TriggerPhaseSource.__module__ == "src.infra.trigger_streams"


def test_app_supplies_the_original_splitter_and_propagates_factory_failure(monkeypatch):
    from src.core import phase_intake

    failure = LookupError("deferred source refused")
    seen: list[object] = []
    manifest = owner.fixed_difficulty_manifest()
    real_prepare = phase_intake.prepare_phase_pairs

    def factory(seed, phase, /):
        seen.append((seed, phase))
        raise failure

    def bind(spec, source_factory, splitter):
        assert spec is manifest
        assert source_factory is factory
        assert splitter is split_phase_decision_roles
        seen.append("delegate")
        return real_prepare(spec, source_factory, splitter)

    monkeypatch.setattr(phase_intake, "prepare_phase_pairs", bind)
    with pytest.raises(LookupError) as caught:
        owner.prepare_difficulty_roles(manifest, factory)
    assert caught.value is failure
    assert seen == ["delegate", (manifest.seeds[0], "a")]


def run_command(monkeypatch, output, train_only):
    args = ["sleep-trigger", "--result", str(output)]
    if train_only:
        args.append("--train-only")
    monkeypatch.setattr(sys, "argv", args)
    cli.main()


@pytest.mark.parametrize("train_only", [True, False])
def test_adapter_injects_the_conditioned_factory_through_the_real_app_and_intake(
    monkeypatch, tmp_path, train_only
):
    # Distinguish an injected source from the unchanged concrete Python default.
    from src.core import phase_intake

    calls: list[tuple[object, ...]] = []
    token = object()
    stop = ValueError("guarded split")
    real_prepare = phase_intake.prepare_phase_pairs
    route = "train_unscored_trigger_study" if train_only else "run_trigger_comparison"
    application = getattr(comparison, route)
    spec = comparison.fixed_trigger_manifest()

    def factory(seed, phase, condition, /):
        calls.append((seed, phase, condition))
        return token

    def split(source, *, seed, phase, **options):
        assert source is token
        calls.append(("split", seed, phase))
        raise stop

    def bind(manifest, source_factory, splitter):
        assert splitter is split
        calls.append(("core", manifest))
        return real_prepare(manifest, source_factory, splitter)

    def enter(manifest, *, source_factory):
        assert source_factory is factory
        calls.append(("app", manifest))
        return application(manifest, source_factory=source_factory)

    def refuse(*args, **kwargs):
        pytest.fail("provider failure crossed the development boundary")

    monkeypatch.setattr(cli, "TriggerPhaseSource", factory)
    monkeypatch.setattr(cli, route, enter)
    monkeypatch.setattr(phase_intake, "prepare_phase_pairs", bind)
    monkeypatch.setattr(owner, "split_phase_decision_roles", split)
    monkeypatch.setattr(owner, "release_final_test", refuse)
    monkeypatch.setattr(comparison, "train_trigger_trial", refuse)
    output = tmp_path / "report.json"
    with pytest.raises(ValueError) as error:
        run_command(monkeypatch, output, train_only)
    assert error.value is stop
    assert calls == [
        ("app", spec),
        ("core", spec),
        (spec.seeds[0], "a", spec.conditions[0]),
        ("split", spec.seeds[0], "a"),
    ]
    assert not output.exists()


@pytest.mark.parametrize(
    "train_only,expected",
    [
        (True, "88576a1713102c34bfb3fcd74aa5a3310d1758645b34077e30de67df8389a926"),
        (False, "ee5bc275bef34cd7752991eb78a2ec4f11f55d632c13d765d7eb9251907d015f"),
    ],
)
def test_empty_cli_shell_and_exclusive_output_refusal(
    monkeypatch, tmp_path, capsys, train_only, expected
):
    # The shells check serialization only. They cannot pass either actual freeze gate.
    invoked = []

    def stub(spec, *, source_factory):
        invoked.append(source_factory)
        if train_only:
            return SimpleNamespace(trials=())
        return comparison.TriggerComparison(
            spec.protocol_id, spec, comparison.manifest_digest(spec), ()
        )

    route = "train_unscored_trigger_study" if train_only else "run_trigger_comparison"
    monkeypatch.setattr(cli, route, stub)
    output = tmp_path / "receipt.json"
    run_command(monkeypatch, output, train_only)
    assert invoked == [TriggerPhaseSource]
    raw = output.read_bytes()
    assert sha256(raw).hexdigest() == expected
    assert json.loads(capsys.readouterr().out) == {"result": str(output), "sha256": expected}
    payload = json.loads(raw)
    assert payload["protocol_id"] == comparison.PROTOCOL_ID
    assert payload["manifest"]["seeds"] == list(comparison.fixed_trigger_manifest().seeds)
    if train_only:
        assert payload["final_released"] is False
    with pytest.raises(FileExistsError):
        run_command(monkeypatch, output, train_only)
    assert invoked == [TriggerPhaseSource]
    assert output.read_bytes() == raw and capsys.readouterr().out == ""
