"""Check v8 replay provenance without generating data, fitting a model or opening final roles."""

import ast
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
from numpy.typing import NDArray
import pytest

from src.app import continual_replay_policy_resume as resume
from src.app.continual_replay_policy_checkpoint import (
    ReplayPolicyActiveTransaction,
    ReplayPolicyRunnerCheckpoint,
    replay_exposure_digest,
)
from src.app.continual_shift_benchmark import ContinualGlobalSealConfig
from src.core.replay_retention import ReplayExposureSnapshot, ReplayRetentionPolicy
from src.infra.datasets import LabeledData


def test_resume_resolves_hints_without_its_own_infrastructure_import():
    # The existing orchestrators still build concrete roles. Load them before
    # blocking a new direct import at the resume boundary.
    program = """
import sys
from typing import get_type_hints

sys.path.insert(0, sys.argv[1])
from src.app import continual_arrived_benchmark, continual_shift_benchmark
from src.app import continual_replay_policy_comparison
assert "src.app.continual_replay_policy_resume" not in sys.modules
sys.modules["src.infra.datasets"] = None
from src.app import continual_replay_policy_resume as resume
from src.core.training_roles import TrainingBatch

assert get_type_hints(resume._observed_counts)["role"] is TrainingBatch
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", program, str(Path(__file__).resolve().parents[1])],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert resume.__file__ is not None
    for node in ast.walk(ast.parse(Path(resume.__file__).read_bytes())):
        if isinstance(node, ast.ImportFrom):
            assert "infra" not in (node.module or "").split(".")
            assert all(name.name != "infra" for name in node.names)
        if isinstance(node, ast.Import):
            assert not any(name.name.startswith("src.infra") for name in node.names)


@dataclass(frozen=True)
class _Rows:
    input: NDArray[np.float64]
    target: NDArray[np.float64]


def test_elapsed_wakes_use_identical_labeled_ids_and_format9_digest():
    # The first and third rows share a label. The middle row has identical
    # features and a different target, and is then seen twice more in B.
    batch = LabeledData(np.zeros((3, 2)), np.asarray([[0.0], [1.0], [0.0]]))
    more = _Rows(batch.input[1:2], batch.target[1:2])
    zero_label, one_label = (
        "194662f7ee6e4b16ed34898a819241765c16e14538b7ab5c1875dc7f8a94bed6",
        "173ca48a32736c0512c90fb7e99a86933160686b44dea1a663c77ce99228c095",
    )
    initial = resume._observed_counts(batch, 1)
    assert initial == Counter({zero_label: 2, one_label: 1})
    assert resume._observed_counts(_Rows(batch.input, batch.target), 1) == initial
    counts = initial + resume._observed_counts(more, 2)
    assert counts == Counter({zero_label: 2, one_label: 3})

    ids = tuple(sorted(initial))
    after_a = ReplayExposureSnapshot(ids, (zero_label,), 1, (), 0)
    after_b = ReplayExposureSnapshot(ids, ids, 3, ids, 2)
    resume._validate_exposure(after_a, initial, 0)
    resume._validate_exposure(after_b, counts, 2)
    with pytest.raises(ValueError, match="provenance"):
        resume._validate_exposure(replace(after_b, duplicate_occurrences=2), counts, 2)
    assert (
        replay_exposure_digest(after_a, after_b)
        == "621941d87b048a951b7fa194875acef8be8c4cc36343ea30faf395b8a95c554a"
    )


def test_unobserved_batches_stay_closed():
    class Unreadable:
        @property
        def input(self) -> NDArray[np.float64]:
            raise AssertionError("unobserved input opened")

        @property
        def target(self) -> NDArray[np.float64]:
            raise AssertionError("unobserved labels opened")

    assert resume._observed_counts(Unreadable(), 0) == Counter()


def test_format9_active_cursor_preserves_observation_order_and_module_identity():
    config = ContinualGlobalSealConfig(
        phase_a_epochs=3, phase_b_epochs=2, replay_max_examples=4, replay_max_bytes=96
    )
    manifest = resume.comparison.ReplayPolicyComparisonManifest(
        arrived=resume.arrived.ContinualArrivedRolesConfig(config, 0.2, 0.2),
        seeds=(17,),
        policies=(
            ReplayRetentionPolicy("recent_fifo"),
            ReplayRetentionPolicy("seeded_reservoir", seed=53),
        ),
    )
    active = ReplayPolicyActiveTransaction(
        format_version=9,
        config_digest="a" * 64,
        seeds=(17,),
        seed_index=0,
        policy_index=0,
        phase="a",
        phase_epoch_completed=1,
        stage="wake",
        next_model_index=config.model_order.index("circadian_predictive_coding"),
        unscored_seeds=(),
    )
    # Only the cursor and envelope are needed here. These synthetic bytes
    # are never supplied to an actual learner or a checkpoint store.
    wire = pickle.dumps(ReplayPolicyRunnerCheckpoint(9, active.config_digest, 0, (), active))
    record = pickle.loads(wire)
    assert type(record) is resume.ReplayPolicyRunnerCheckpoint is ReplayPolicyRunnerCheckpoint
    assert type(record).__module__ == "src.app.continual_replay_policy_checkpoint"
    assert pickle.dumps(record) == wire
    assert type(record.active) is ReplayPolicyActiveTransaction
    assert resume._circadian_wake_epochs(record.active, "b", manifest) == 0
    assert resume._circadian_wake_epochs(record.active, "a", manifest) == 1
    woke = replace(active, next_model_index=active.next_model_index + 1)
    assert resume._circadian_wake_epochs(woke, "a", manifest) == 2
    moved = replace(active, phase="b")
    assert resume._circadian_wake_epochs(moved, "a", manifest) == config.phase_a_epochs
