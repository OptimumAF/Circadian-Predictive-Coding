"""Verify lateral camera and choice alignment without allocating a native simulator."""

import numpy as np
import pytest

from scripts import minigrid_length_probes as corridors
from scripts import run_minigrid_turn_transfer as study
from src.adapters.minigrid_exit_switchback import RouteRecall, split_route
from src.core.minigrid_key_door import MISSION, predefined_lateral_probe_layouts
from src.infra import minigrid_key_door as port
from src.infra.minigrid_lateral_camera import register_glimpse
from test_minigrid_lateral_layouts import _key_image

ROOMS = predefined_lateral_probe_layouts()


def _frame(image):
    return port.encode_key_door_observation(dict(image=image, direction=3, mission=MISSION))


def test_lateral_schedule_separates_original_registered_and_interventions():
    protocol = study.describe(lateral=True)
    assert protocol["study"] == "R4.2-657"
    assert protocol["reference"] == corridors.REFERENCE
    assert protocol["heads"] == ("aligned",)
    assert protocol["limits"]["resets"] == 72 + 24 * (64 + 128 * 5)
    assert protocol["limits"]["steps"] == 72 * 16 + 24 * (64 * 16 + 2528 * 5)
    assert protocol["limits"]["steps_per_episode"] == 24
    assert protocol["limits"]["updates"] == 13824
    assert len(protocol["lengths"]) == 8
    assert len(set(protocol["interventions"])) == 5
    for i, r in enumerate(ROOMS):
        assert study.fold(r) != study.fold(ROOMS[i ^ 2])
        order = study.pattern(r)
        assert order.translate(str.maketrans("LR", "RL")) == study.pattern(ROOMS[i ^ 4])
        assert protocol["lengths"][r.geometry]["lateral_steps"] == r.lateral_steps
    with pytest.raises(ValueError):
        study.describe(lengths=True, lateral=True)


def test_registered_glimpse_reuses_the_eight_channels_and_hides_the_other_exit():
    for i, room in enumerate(ROOMS):
        near = _key_image(room, 7)
        field = _key_image(room, 13)
        before = near.copy(), field.copy()
        registered = register_glimpse(near, field)
        assert np.array_equal(near, before[0]) and np.array_equal(field, before[1])
        assert np.array_equal(near[:, 6], registered[:, 6])
        view, bits, context = split_route(_frame(registered), 3)
        expected = 4 * int(bool(room.switch_side)) + (i % 8) // 2
        assert sum(bits) == bits[expected] == 1
        other = ROOMS[i ^ 2]
        opposite = register_glimpse(_key_image(other, 7), _key_image(other, 13))
        center, alt, other_context = split_route(_frame(opposite), 3)
        assert view == center and context == other_context
        assert alt[expected ^ 1] == 1
        small = register_glimpse(near, near)
        if room.switch_side and room.lateral_steps == 2:
            assert split_route(_frame(small), 3)[1] == bits
        else:
            assert np.array_equal(small, near) and not any(split_route(_frame(small), 3)[1])


def test_no_key_or_clipped_endpoint_does_not_create_door_evidence():
    for room in ROOMS:
        near = _key_image(room, 7)
        blind = _key_image(room, 13)
        blind[blind[:, :, 0] == 4] = (2, 4, 0)
        assert not any(split_route(_frame(register_glimpse(near, blind)), 3)[1])
        near[2, 6] = (1, 0, 0)
        assert register_glimpse(near, _key_image(room, 13)) is near
    with pytest.raises(ValueError):
        register_glimpse(near, near.astype(float))


def test_post_close_audit_advances_by_actual_lateral_distance():
    for room in ROOMS:
        double = bool(room.switch_side)
        camera = study.routes.Camera(RouteRecall.__new__(RouteRecall), double, "intact")
        delay = room.start_row - room.branch_row
        key = int(room.swap_keys)
        first, second, third = (int(c == "R") for c in study.pattern(room))
        actions = [2] * delay + [key, 3, 1 - key, 2, 2, first] + [2] * room.lateral_steps
        actions += [second] + [2] * (2 if double else 1) + [third, 5, 2, 2]
        assert len(actions) == room.action_limit
        glimpse = _frame(register_glimpse(_key_image(room, 7), _key_image(room, 13)))
        blank = (-1.0,) * 147 + (1.0,)
        trace = tuple((glimpse if i == delay else blank, a, 0.0) for i, a in enumerate(actions))
        row = dict(actions=actions, cue="blue")
        study.routes._audit(trace, row, room, camera)
        assert row["correct_on_time"] and row["correct"] and row["reached"]
        assert row["lag"] == room.action_limit - delay - (4 if double else 6)
        actions[delay + 6 + room.lateral_steps - 1] = first
        study.routes._audit(trace, row, room, camera)
        assert row["turned"] and not row["reached"] and not row["second"]


def test_camera_is_opt_in_on_lateral_probes_only(monkeypatch):
    monkeypatch.setattr(port, "_require_minigrid", lambda: pytest.fail("no simulator"))
    for room, opt in [(study.PROBES[0][1], "registered13"), (ROOMS[0], "invalid")]:
        with pytest.raises(ValueError, match="glimpse"):
            port.MiniGridKeyDoor(room, "blue", role="probe_test", glimpse=opt)
        with pytest.raises(ValueError, match="glimpse"):
            port._make_key_door_environment(room, "blue", 16, glimpse=opt)

    def stop():
        raise RuntimeError("before episodes")

    monkeypatch.setattr(study, "require_torch", stop)
    report = study.run(lateral=True)
    assert report["status"] == "incomplete" and "scores" not in report
    assert "before episodes" in report["reason"]


def test_native_view_adapter_expands_only_the_visible_key_frame(monkeypatch):
    from types import SimpleNamespace
    from test_minigrid_switchback_layouts import _synthetic_grid

    _synthetic_grid(monkeypatch)
    from minigrid.minigrid_env import MiniGridEnv

    room = ROOMS[-1]
    frame = _key_image(room, 7)
    wide = _key_image(room, 13)
    calls = []

    def view(self, size):
        calls.append(size)
        return SimpleNamespace(encode=lambda mask: wide if mask == "visible" else None), "visible"

    monkeypatch.setattr(MiniGridEnv, "gen_obs_grid", view, raising=False)
    monkeypatch.setattr(MiniGridEnv, "gen_obs", lambda self: {"image": frame}, raising=False)
    for camera in ("original", "registered7", "registered13"):
        seen: list[int] = []
        env = port._make_key_door_environment(
            room, "red", room.action_limit, glimpse=camera, seen=seen
        )
        image = env.gen_obs()["image"]
        assert np.array_equal(
            image, register_glimpse(frame, wide) if camera == "registered13" else frame
        )
        assert seen == [int(camera == "registered13")]
        frame[2, 6, 0] = 1
        assert np.array_equal(env.gen_obs()["image"], frame)
        frame[2, 6, 0] = 5
        assert len(seen) == 1
    assert calls == [13]
