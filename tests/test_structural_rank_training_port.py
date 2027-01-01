"""Exercise the v12 training port with sealed stand-ins and preserved wire formats."""

import ast
from dataclasses import asdict
from hashlib import sha256
from importlib.util import resolve_name
import json
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace
from typing import get_type_hints

import numpy as np

from src.app import structural_rank_comparison as comparison
from src.app import structural_rank_trial as trial
from src.core import training_roles
from src.infra import datasets
from src.infra.continual_roles import PhaseDecisionRoles
from src.infra.datasets import LabeledData


def test_port_and_consumer_keep_guarded_imports_inward():
    for module, forbidden in (
        (training_roles, {"app", "infra", "adapters", "config"}),
        (trial, {"infra"}),
    ):
        assert module.__file__ is not None
        for node in ast.walk(ast.parse(Path(module.__file__).read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                package = resolve_name("." * node.level + (node.module or ""), module.__package__)
                names = [f"{package}.{item.name}" for item in node.names]
            elif isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            else:
                continue
            for name in names:
                root, _, child = name.partition(".")
                assert root != "src" or child.split(".")[0] not in forbidden


def test_training_module_imports_with_infrastructure_blocked():
    program = """
import sys
from typing import get_type_hints

sys.path.insert(0, sys.argv[1])
sys.modules["src.infra"] = None
from src.app import structural_rank_trial as trial

get_type_hints(trial.train_rank_update)
get_type_hints(trial.train_structural_rank_trial)
assert not any(name.startswith("src.infra.") for name in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", program, str(Path(__file__).resolve().parents[1])],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_existing_role_and_batch_keep_their_concrete_serialization_paths():
    batch = LabeledData(np.ones((1, 2)), np.ones((1, 1)))
    role = PhaseDecisionRoles("a", 23, batch, batch, batch, {}, {}, {}, 40)
    # Explicit assignments let mypy verify existing concrete callers without casts.
    view: training_roles.TrainingPhase = role
    assert view.train is batch and view.split_hashes is role.split_hashes
    saved = pickle.dumps(role)
    restored = pickle.loads(saved)
    assert type(restored) is comparison.PhaseDecisionRoles is PhaseDecisionRoles
    assert type(restored.train) is datasets.LabeledData is LabeledData
    assert b"src.infra.datasets" in saved and b"LabeledData" in saved
    assert PhaseDecisionRoles.__module__ == "src.infra.continual_roles"
    assert LabeledData.__module__ == "src.infra.datasets"
    assert pickle.dumps(restored) == saved
    assert (
        get_type_hints(comparison.UnscoredRankStudy)["roles_by_seed"]
        == dict[int, dict[str, PhaseDecisionRoles]]
    )


class _TrainingOnly:
    def __init__(self, phase: str, value: float):
        self.train = LabeledData(np.full((1, 2), value), np.zeros((1, 1)))
        self.split_hashes = {
            key: f"{phase}-{key}" for key in ("train", "inner_guard", "outer_selection")
        }

    def __getattr__(self, name: str) -> None:
        raise AssertionError(f"unexpected role access: {name}")


def test_training_reads_only_train_rows_and_declared_hashes(monkeypatch):
    # No model construction, updates or final data. Preserve the existing trial
    # loop and wire format while substituting an inert model at the factory.
    roles = {"a": _TrainingOnly("a", 1.0), "b": _TrainingOnly("b", 2.0)}
    manifest = trial.fixed_structural_rank_manifest()
    assert (
        comparison._manifest_digest(manifest)
        == "7ef8e0cf5b27074fcae4425538bdb981dce89b824eed6799b6751635ce2e5491"
    )
    batches: list[tuple[np.ndarray, np.ndarray]] = []
    changes = SimpleNamespace(applied_split_pairs=((0, 8),), applied_removed_prune_ids=(1,))
    event = SimpleNamespace(
        performed=True, telemetry=SimpleNamespace(outcome="applied", changes=changes)
    )
    model = SimpleNamespace(
        weight_input_hidden=np.zeros((2, 8)),
        bias_hidden=np.zeros((1, 8)),
        weight_hidden_output=np.zeros((8, 1)),
        bias_output=np.zeros((1, 1)),
        _importance_ema=np.zeros(8),
        hidden_dim=8,
        train_epoch=lambda x, y, *_: batches.append((x, y)),
        get_last_reward_scale=lambda: 1.0,
        sleep_event=lambda **kwargs: event,
        snapshot_state=lambda: "untouched",
        get_sleep_clocks=lambda: SimpleNamespace(
            wake_batches=len(batches), wake_examples=len(batches), replay_updates=0, sleep_events=1
        ),
    )
    monkeypatch.setattr(trial, "make_structural_model", lambda *args: model)
    cell = trial.train_structural_rank_trial(
        manifest, roles, seed=23, backend="numpy", factors=trial.RankFactors(True, True, True)
    )
    expected = [roles[phase].train for phase in ("a", "b") for _ in range(8)]
    for (x, y), train in zip(batches, expected, strict=True):
        assert x is train.input and y is train.target
    assert cell.post_a_state == "untouched" and cell.post_b_model is model
    assert cell.facts.role_hashes == {
        f"{phase}/{name}": value
        for phase, role in roles.items()
        for name, value in role.split_hashes.items()
    }
    # Fixed synthetic fixture captured before migrating the annotation imports.
    payload = json.dumps(asdict(cell.facts), sort_keys=True, indent=2, allow_nan=False) + "\n"
    assert (
        sha256(payload.encode("utf-8")).hexdigest()
        == "0f1bf7e83afdc0c695753bacb2ff2a840e081fb41c6ba68386e1b06cf783445b"
    )
