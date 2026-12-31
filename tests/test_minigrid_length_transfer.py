"""Check length isolation, step accounting and post-close choice timing without native resets."""

from hashlib import sha256

import pytest

from scripts import minigrid_length_probes as corridors
from scripts import run_minigrid_turn_transfer as study
from src.adapters.minigrid_exit_sensor import _pixel
from src.adapters.minigrid_exit_switchback import RouteRecall
from src.infra.minigrid_memory import _MiniGridEpisode


def test_lengths_preserve_the_strict_split_and_exact_episode_caps():
    protocol = study.describe(lengths=True)
    assert protocol["study"] == "R4.2-654"
    assert protocol["heads"] == ("aligned",)
    assert tuple(protocol["partitions"]) == corridors.SPLITS
    assert study.describe()["study"] == "R4.2-648"
    assert study.describe(factors=True)["study"] == "R4.2-651"
    with pytest.raises(ValueError):
        study.describe(lengths=True, factors=True)
    limits = protocol["limits"]
    assert limits["resets"] == 72 + 24 * (64 + 3 * 160)
    assert limits["steps"] == 72 * 16 + 24 * (64 * 16 + 3 * 3248)
    assert limits["updates"] == 12 * (768 + 2 * 192)
    batches = corridors.batches()
    assert max(r.action_limit for batch in batches.values() for _, r, _ in batch) == 26
    original = {r.context for r, _ in study.TRAIN} | {r.context for _, r, _ in study.PROBES}
    for group, batch in batches.items():
        for i, (_, r, cue) in enumerate(batch):
            assert r.context not in original
            assert protocol["lengths"][group]["actions"] == r.action_limit
            _, other, other_cue = batch[i ^ 4]
            assert cue == other_cue and r.swap_keys == other.swap_keys
            assert study.fold(r) != study.fold(other)
            mirror = study.pattern(r).translate(str.maketrans("LR", "RL"))
            assert mirror in study.seen(study.fold(r))


def test_preflight_rejects_drift_in_even_one_seed(monkeypatch):
    def bucket():
        return {i: {"weights": str(i)} for i in study.SEEDS}

    report = dict(backbone=bucket(), fits={s + "_aligned": bucket() for s in corridors.SPLITS})
    expected = sha256(("".join(map(str, study.SEEDS)) * 3).encode()).hexdigest()
    monkeypatch.setattr(corridors, "REFERENCE", expected)
    corridors.verify_weights(report)
    report["fits"]["repeated_aligned"][75]["weights"] = "different"
    with pytest.raises(ValueError, match="reconstructed weights"):
        corridors.verify_weights(report)


def test_post_close_exit_choice_at_variable_distances():
    for batch in corridors.batches().values():
        for _, room, cue in batch:
            double = bool(room.switch_side)
            camera = study.routes.Camera(RouteRecall.__new__(RouteRecall), double, "intact")
            delay = room.start_row - room.branch_row
            key = int((cue == "red") ^ room.swap_keys)
            first, second, third = (int(t == "R") for t in study.pattern(room))
            actions = [2] * delay + [key, 3, 1 - key] + [2] * (room.branch_row - room.corner_row)
            if double:
                actions += [first, 2, second] + [2] * (room.corner_row - 1) + [third]
            else:
                actions += [first, 2, 2, second, 2, third]
            actions += [5, 2, 2]
            assert len(actions) == room.action_limit
            # One synthetic peripheral signal at the key row. Audit timing only.
            blank = [-1.0] * 147 + [1.0]
            frame = blank.copy()
            for x in (2, 4):
                frame[_pixel(x, 6)] = [0.0, -1.0, -1.0]
            frame[_pixel(3, 3)] = [-0.6, 1.0, -1.0]
            frame[_pixel(0, 2)] = [-0.2, 1.0, 1.0]
            trace = tuple(
                (tuple(frame if i == delay else blank), a, 0.0) for i, a in enumerate(actions)
            )
            row = dict(cue=cue, actions=actions)
            study.routes._audit(trace, row, room, camera)
            assert row["correct_on_time"] and row["reached"] and row["correct"]
            assert row["lag"] == room.action_limit - delay - (4 if double else 6)
            actions[delay + 3] = 0
            study.routes._audit(trace, row, room, camera)
            assert not row["reached"] and row["lag"] is None


@pytest.mark.parametrize("role,ceiling", [("train", 17), ("probe_train", 17), ("probe_test", 27)])
def test_extended_ceiling_refused_outside_bounded_probes(role, ceiling):
    with pytest.raises(ValueError, match="step ceiling"):
        _MiniGridEpisode(
            17,
            17,
            role=role,
            step_ceiling=ceiling,
            mission="test",
            environment_id="test",
            encoding_id="test",
            factory=lambda _: pytest.fail("no allocation"),
        )


def test_incomplete_lengths_withhold_scores(monkeypatch):
    def stop():
        raise RuntimeError("before native work")

    monkeypatch.setattr(study, "require_torch", stop)
    report = study.run(lengths=True)
    assert report["status"] == "incomplete" and "scores" not in report
    assert "before native work" in report["reason"]
