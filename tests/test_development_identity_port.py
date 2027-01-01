"""Exercise development identity readback on empty, sealed phase stand-ins."""

import ast
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
import pickle
from types import SimpleNamespace
from typing import get_type_hints
from unittest.mock import Mock

import numpy as np
import pytest

from src.app import continual_trigger_replay_training_study as study
from src.app import sleep_trigger_trial as timing
from src.app.continual_trigger_replay_schedule import fixed_trigger_replay_manifest
from src.core import training_roles
from src.infra.continual_roles import PhaseDecisionRoles
from src.infra.datasets import LabeledData


KEYS = ("train", "inner_guard", "outer_selection")


class _Declared(dict):
    """Only declared development keys can be read, including from a comprehension."""

    def __getitem__(self, key):
        assert key in KEYS, f"unexpected identity lookup: {key}"
        return super().__getitem__(key)

    def __iter__(self):
        raise AssertionError("whole identity catalogue opened")


@dataclass(frozen=True)
class _IdentityOnly:
    phase: str
    seed: int
    sample_ids: dict[str, tuple[str, ...]]
    split_hashes: dict[str, str]


@dataclass(frozen=True)
class _TrainOnly(_IdentityOnly):
    train: LabeledData


def identity() -> _IdentityOnly:
    return _IdentityOnly(
        "a",
        71,
        _Declared({key: (f"{key}-0",) for key in KEYS}),
        _Declared({key: f"{key}-hash" for key in KEYS}),
    )


def test_annotations_resolve_through_the_inner_identity_port():
    for module in (training_roles, timing, study):
        assert module.__file__
        for node in ast.walk(ast.parse(Path(module.__file__).read_bytes())):
            if isinstance(node, ast.ImportFrom):
                assert node.module != "src.infra.continual_roles"
                assert all(name.name != "PhaseDecisionRoles" for name in node.names)
            elif isinstance(node, ast.Import):
                assert all(name.name != "src.infra.continual_roles" for name in node.names)
    assert (
        get_type_hints(timing.train_trigger_trial)["roles"]
        == Mapping[str, training_roles.IdentifiedTrainingPhase]
    )
    observed = {
        name
        for name, member in vars(training_roles.DevelopmentIdentity).items()
        if isinstance(member, property)
    }
    assert observed == {"phase", "seed", "sample_ids", "split_hashes"}
    assert not hasattr(training_roles.DevelopmentIdentity, "train")
    assert get_type_hints(study._validate_roles)["actual"] is training_roles.DevelopmentIdentity
    assert get_type_hints(study._validate_roles)["expected"] is training_roles.DevelopmentIdentity
    assert (
        get_type_hints(timing.build_epoch_batches)["roles"]
        is training_roles.IdentifiedTrainingPhase
    )


def test_v14_identity_requires_only_metadata_and_rejects_phase_or_seed_drift():
    expected = identity()
    study._validate_roles(identity(), expected)
    for wrong in (replace(expected, phase="b"), replace(expected, seed=72)):
        with pytest.raises(ValueError, match="development role differs"):
            study._validate_roles(wrong, expected)


@pytest.mark.parametrize("key", KEYS)
def test_v14_rejects_either_development_identifier_change(key):
    expected = identity()
    wrong_ids = replace(
        expected, sample_ids=_Declared(expected.sample_ids, **{key: ("unrelated",)})
    )
    wrong_hash = replace(
        expected, split_hashes=_Declared(expected.split_hashes, **{key: "unrelated"})
    )
    for changed in (wrong_ids, wrong_hash):
        with pytest.raises(ValueError, match="development role differs"):
            study._validate_roles(changed, expected)


def test_empty_training_phase_keeps_original_canonical_batch_and_digest():
    train = LabeledData(np.empty((0, 2)), np.empty((0, 1)))
    owner = PhaseDecisionRoles("a", 71, train, train, train, {"train": ()}, {}, {}, 40)
    narrow: training_roles.IdentifiedTrainingPhase = owner
    metadata: training_roles.DevelopmentIdentity = narrow
    assert metadata.sample_ids is owner.sample_ids and narrow.train is train
    manifest = timing.TriggerManifest(epochs_per_phase=1, train_jitter_std=0.0)
    limited = _TrainOnly("a", 71, _Declared({"train": ()}), _Declared({}), train)
    batches, hashes = timing.build_epoch_batches(manifest, limited)
    assert timing.build_epoch_batches(manifest, narrow)[1] == hashes
    assert hashes == ("b8c03d6b0c782d4524b0122c387a3c740fabaef947f2c44cc35af238f7796629",)
    assert type(batches[0]) is LabeledData
    assert batches[0].input.shape == (0, 2) and batches[0].target.shape == (0, 1)
    payload = pickle.dumps(owner)
    restored = pickle.loads(payload)
    assert type(restored) is PhaseDecisionRoles and type(restored.train) is LabeledData
    assert restored.phase == owner.phase and restored.seed == owner.seed
    assert restored.sample_ids == owner.sample_ids and restored.split_hashes == owner.split_hashes
    assert restored.train is restored.inner_guard is restored.outer_selection
    assert restored.train.input.shape == (0, 2)
    assert restored.train.target.shape == (0, 1) and restored.final_test is None


@pytest.mark.parametrize("forged", ["release", "payload", "final_access", "selection_access"])
def test_existing_v14_seal_stops_before_role_checks(monkeypatch, forged):
    # Stub the outer session to prevent any source reads in this guard check.
    session = SimpleNamespace(manifest_digest="fixed")
    monkeypatch.setattr(study, "TriggerReplayScheduleSession", lambda *args, **kwargs: session)
    a = SimpleNamespace(final_released=forged == "release", final_test=None)
    b = SimpleNamespace(final_released=False, final_test=object() if forged == "payload" else None)
    role = "final_test" if forged == "final_access" else "outer_selection"
    access = SimpleNamespace(role=role, action="score")
    audit = SimpleNamespace(accesses=(access,) if forged.endswith("access") else ())
    pending = SimpleNamespace(phase_a=a, phase_b=b, seed=71, audit=audit)
    manifest = fixed_trigger_replay_manifest()
    trial = Mock(
        spec=study.TriggerReplayTrainingResult,
        pending=pending,
        seed=71,
        arm=manifest.arms[0],
        protocol_id=study.TRIGGER_REPLAY_TRAINING_PROTOCOL,
        manifest_digest=session.manifest_digest,
    )
    with pytest.raises(ValueError, match="identity or final seal"):
        study._validate_trial(manifest, trial)
