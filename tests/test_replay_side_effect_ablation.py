"""Fixed two-policy replay side-effect comparison keeps matched controls."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.run_continual_matched_replay_outcomes import _fixed_manifest
from src.app import continual_replay_side_effect_ablation as ablation
from src.app.continual_matched_replay_runner import (
    MATCHED_REPLAY_TRAINING_PROTOCOL,
    SIDE_EFFECT_TRAINING_PROTOCOL,
    run_matched_replay_training,
)
from src.core.circadian_predictive_coding import CircadianPredictiveCodingNetwork
from src.core.replay_retention import ReplayRetentionPolicy


def test_ablation_uses_matched_outcomes_as_its_release_boundary() -> None:
    tree = ast.parse(Path(ablation.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("src.infra")
            assert not (node.module == "src" and any(item.name == "infra" for item in node.names))
        if isinstance(node, ast.Import):
            assert all(not item.name.startswith("src.infra") for item in node.names)
    assert "release_final_test" not in vars(ablation)


@pytest.mark.parametrize(
    "version,failure",
    [
        (protocol, failure)
        for protocol in ("v9", "v10")
        for failure in ("none", "audit", "release", "identity")
    ]
    + [("v10", "work")],
)
def test_matched_release_order_and_seal_without_training(
    monkeypatch: pytest.MonkeyPatch, version: str, failure: str
) -> None:
    """Use only opaque phase handles and declared identities for both entry points."""
    outcomes = ablation.outcomes
    manifest = _fixed_manifest()
    expected: list[object] = []
    opened: list[object] = []
    scored: list[object] = []
    audits = 0
    comparisons = 2 if version == "v10" else 1
    count = len(manifest.policies) * len(manifest.seeds) * comparisons

    def train(bound: Any, *, seed: int, side_effect_policy: str = "historical") -> SimpleNamespace:
        model = SimpleNamespace(get_replay_side_effect_policy=lambda: side_effect_policy)
        phase_a, phase_b = object(), object()
        expected.extend((phase_a, phase_b))
        pending = SimpleNamespace(
            phase_a=phase_a, phase_b=phase_b, state=SimpleNamespace(circadian_model=model)
        )
        return SimpleNamespace(pending=pending)

    def audit(*args: Any, **kwargs: Any) -> None:
        nonlocal audits
        audits += 1
        if failure == "audit" and audits == count:
            raise ValueError("last trial rejected")

    def release(handle: object) -> SimpleNamespace:
        assert audits == count
        assert handle is expected[len(opened)]
        opened.append(handle)
        if failure == "release" and len(opened) == 3:
            raise ValueError("release refused")
        seed = manifest.seeds[((len(opened) - 1) // 2) % len(manifest.seeds)]
        digest = "changed" if failure == "identity" and len(opened) == 2 * count else "fixed"
        return SimpleNamespace(
            seed=seed,
            sample_ids={"final_test": ()},
            split_hashes={"final_test": digest},
            handle=handle,
        )

    def score(config: Any, policy: Any, trials: Any, roles: Any) -> Any:
        assert opened == expected
        for trial, (left, right) in zip(trials, roles, strict=True):
            assert left.handle is trial.pending.phase_a
            assert right.handle is trial.pending.phase_b
        scored.append(policy)
        return policy

    owner = ablation if version == "v10" else outcomes
    monkeypatch.setattr(owner, "run_matched_replay_training", train)
    monkeypatch.setattr(outcomes, "_validate_unscored_trial", audit)
    monkeypatch.setattr(outcomes, "release_final_test", release)
    monkeypatch.setattr(outcomes, "_score_policy", score)

    def audit_work(groups: Any) -> None:
        assert len(groups) == comparisons
        assert audits == count
        assert not opened
        if failure == "work":
            raise ValueError("work mismatch")

    monkeypatch.setattr(ablation, "_validate_matched_work", audit_work)

    def run() -> None:
        if version == "v10":
            ablation.run_replay_side_effect_ablation(
                ablation.ReplaySideEffectAblationManifest(manifest)
            )
        else:
            outcomes.run_matched_replay_outcomes(manifest)

    if failure == "none":
        run()
        assert scored == list(manifest.policies) * comparisons
    else:
        message = {
            "work": "work mismatch",
            "audit": "last trial rejected",
            "release": "release refused",
            "identity": "final roles differ",
        }[failure]
        with pytest.raises(ValueError, match=message):
            run()
        assert not scored
    assert len(opened) == {"work": 0, "audit": 0, "release": 3}.get(failure, 2 * count)


def test_should_keep_historical_identity_and_score_all_eight_matched_trials() -> None:
    manifest = _fixed_manifest()
    historical = run_matched_replay_training(
        ablation.outcomes._schedule_manifest(manifest, manifest.policies[0]), seed=17
    )
    assert historical.protocol_id == MATCHED_REPLAY_TRAINING_PROTOCOL
    assert historical.pending.state.circadian_model.get_replay_side_effect_policy() == "historical"

    result = ablation.run_replay_side_effect_ablation(
        ablation.ReplaySideEffectAblationManifest(manifest)
    )
    assert result.protocol_id == ablation.SIDE_EFFECT_ABLATION_PROTOCOL
    assert [item.side_effect_policy for item in result.outcomes] == [
        "historical",
        "wake_only_adaptive_v1",
    ]
    for side in result.outcomes:
        assert [retention.policy.name for retention in side.retention] == [
            "recent_fifo",
            "seeded_reservoir",
        ]
        for retention in side.retention:
            assert [seed.arrived.seed for seed in retention.seeds] == [17, 19]
            for seed in retention.seeds:
                assert len(seed.boundaries) == 4
                assert all(boundary.sleep_outcome == "accepted" for boundary in seed.boundaries)
                assert all(work.optimizer_updates == 8 for work in seed.applied_work)
                assert all(
                    event.role != "final_test"
                    or event.action in {"source_release", "label_release"}
                    for event in seed.arrived.role_accesses
                )
    for old, new in zip(result.outcomes[0].retention, result.outcomes[1].retention, strict=True):
        for old_seed, new_seed in zip(old.seeds, new.seeds, strict=True):
            assert old_seed.boundaries == new_seed.boundaries
            assert old_seed.arrived.role_ids == new_seed.arrived.role_ids
            assert old_seed.arrived.role_hashes == new_seed.arrived.role_hashes
            assert old_seed.arrived.metrics.backprop == new_seed.arrived.metrics.backprop
            assert (
                old_seed.arrived.metrics.predictive_coding
                == new_seed.arrived.metrics.predictive_coding
            )


def test_should_release_final_sources_only_after_all_trials_train(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trained = 0
    releases = 0
    original_train = ablation.run_matched_replay_training
    original_release = ablation.outcomes.release_final_test

    def record_train(*args: Any, **kwargs: Any) -> Any:
        nonlocal trained
        result = original_train(*args, **kwargs)
        trained += 1
        return result

    def record_release(*args: Any, **kwargs: Any) -> Any:
        nonlocal releases
        assert trained == 8
        releases += 1
        return original_release(*args, **kwargs)

    monkeypatch.setattr(ablation, "run_matched_replay_training", record_train)
    monkeypatch.setattr(ablation.outcomes, "release_final_test", record_release)
    ablation.run_replay_side_effect_ablation(
        ablation.ReplaySideEffectAblationManifest(_fixed_manifest())
    )
    assert trained == 8
    assert releases == 16


def test_should_reject_unmatched_replay_work_before_final_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_train = ablation.run_matched_replay_training

    def forge(*args: Any, **kwargs: Any) -> Any:
        trial = original_train(*args, **kwargs)
        if kwargs.get("side_effect_policy") != "wake_only_adaptive_v1":
            return trial
        boundary = trial.boundaries[0]
        changed = replace(boundary, selected_ids=("0" * 64, *boundary.selected_ids[1:]))
        return replace(trial, boundaries=(changed, *trial.boundaries[1:]))

    monkeypatch.setattr(ablation, "run_matched_replay_training", forge)
    monkeypatch.setattr(
        ablation.outcomes,
        "release_final_test",
        lambda *_: (_ for _ in ()).throw(AssertionError("final source opened")),
    )
    with pytest.raises(ValueError, match="boundary differs"):
        ablation.run_replay_side_effect_ablation(
            ablation.ReplaySideEffectAblationManifest(_fixed_manifest())
        )


def test_should_commit_no_replay_work_after_guard_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scores = iter([1.0, 0.0] * 4)
    monkeypatch.setattr(
        CircadianPredictiveCodingNetwork, "compute_accuracy", lambda *_, **__: next(scores)
    )
    manifest = ablation.outcomes._schedule_manifest(
        _fixed_manifest(), ReplayRetentionPolicy("recent_fifo")
    )
    trial = run_matched_replay_training(
        manifest, seed=17, side_effect_policy="wake_only_adaptive_v1"
    )
    assert trial.protocol_id == SIDE_EFFECT_TRAINING_PROTOCOL
    assert all(boundary.sleep_outcome == "rolled_back" for boundary in trial.boundaries)
    assert all(
        work.optimizer_updates == 0
        for boundary in trial.boundaries
        for work in boundary.applied_by_method
    )
    assert trial.pending.state.circadian_model.get_sleep_clocks().replay_updates == 0


def test_should_restore_opt_in_model_after_sleep_core_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = ablation.outcomes._schedule_manifest(
        _fixed_manifest(), ReplayRetentionPolicy("recent_fifo")
    )
    original_sleep = CircadianPredictiveCodingNetwork.sleep_event
    captured: dict[str, Any] = {}

    def fail_after_sleep(self: CircadianPredictiveCodingNetwork, *args: Any, **kwargs: Any) -> Any:
        captured["model"] = self
        captured["before"] = self.snapshot_state()
        original_sleep(self, *args, **kwargs)
        raise RuntimeError("injected after sleep")

    monkeypatch.setattr(CircadianPredictiveCodingNetwork, "sleep_event", fail_after_sleep)
    with pytest.raises(RuntimeError, match="injected after sleep"):
        run_matched_replay_training(manifest, seed=17, side_effect_policy="wake_only_adaptive_v1")
    model = captured["model"]
    before = captured["before"]
    assert model._epoch_count == before.state["_epoch_count"]
    assert model._replay_updates == before.state["_replay_updates"]
    assert model._sleep_events == before.state["_sleep_events"]
    assert model.get_replay_exposure().replay_updates == before.state["_replay_exposure_updates"]
    assert model.get_replay_side_effect_policy() == "wake_only_adaptive_v1"
