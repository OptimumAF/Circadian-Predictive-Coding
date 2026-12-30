"""Synthetic frames exercise cue timing without a native environment or fitted model."""

from src.adapters.minigrid_cue_timing import TimingPolicy
from src.adapters.minigrid_return_gru import Observation, ReturnGRU


def frame(*objects: tuple[int, int, int, int]) -> Observation:
    values = [-1.0] * 148
    for x, y, obj, color in objects:
        offset = (7 * x + y) * 3
        values[offset : offset + 2] = [obj / 5 - 1, 2 * color / 5 - 1]
    return tuple(values)


BLANK = frame()
BLUE = frame((2, 6, 6, 2))
RED = frame((2, 6, 6, 0))
LEFT = (2, 6, 5, 2)
RIGHT = (4, 6, 5, 0)
BRANCH = frame(LEFT, RIGHT)


class ScriptedGRU(ReturnGRU):
    def __init__(self, *actions: int) -> None:
        self.actions = iter(actions)
        self.calls: list[tuple[Observation, object]] = []

    def act(self, observation: Observation, hidden: object) -> tuple[int, object]:
        self.calls.append((observation, hidden))
        return next(self.actions), object()


def test_blank_repeat_preserves_memory_until_public_features_change() -> None:
    model = ScriptedGRU(2, 1, 0, 3)
    policy = TimingPolicy(model, repeat_blank=True, guided=False)
    _, cue = policy.act(BLUE, None)
    assert policy.act(BLANK, cue)[0] == 1
    # A floor pixel changes the raw frame without changing the model's features.
    previous = object()
    action, held = policy.act(frame((3, 5, 2, 2)), previous)
    assert action == 1 and held is previous
    assert policy.act(BLANK, held) == (1, previous)
    turn, branch = policy.act(BRANCH, held)
    assert turn == 0 and branch is not held
    assert policy.act(BLANK, branch)[0] == 3
    assert model.calls == [(BLUE, None), (BLANK, cue), (BRANCH, previous), (BLANK, branch)]
    assert policy.proposals == [2, 1, 1, 1, 0, 3]
    assert policy.repeated == [False, False, True, True, False, False]
    assert policy.branch_index == 4 and policy.guided_steps == 0


def test_ordinary_clock_advances_on_every_frame_and_preserves_first_branch() -> None:
    model = ScriptedGRU(2, 2, 1, 0, 0)
    policy = TimingPolicy(model, repeat_blank=False, guided=False)
    hidden = None
    for observation in (RED, BLANK, BLANK, BRANCH, BRANCH):
        action, updated = policy.act(observation, hidden)
        assert updated is not hidden and model.calls[-1] == (observation, hidden)
        assert action == policy.proposals[-1]
        hidden = updated
    assert policy.proposals == [2, 2, 1, 0, 0]
    assert policy.repeated == [False] * 5
    assert policy.branch_index == 3 and policy.guided_steps == 0


def test_guidance_repeats_raw_proposal_then_releases_at_first_pair_permanently() -> None:
    model = ScriptedGRU(2, 1, 3, 0, 1, 3, 5)
    policy = TimingPolicy(model, repeat_blank=True, guided=True)
    hidden = None
    frames = (RED, BLANK, BLANK, frame(LEFT), frame(RIGHT), BRANCH, frame((3, 5, 5, 0)), BRANCH)
    realized = []
    for observation in frames:
        action, hidden = policy.act(observation, hidden)
        realized.append(action)
    assert realized == [2, 2, 2, 2, 2, 1, 3, 5]
    assert policy.proposals == [2, 1, 1, 3, 0, 1, 3, 5]
    assert policy.repeated == [False, False, True, False, False, False, False, False]
    assert policy.guided_steps == policy.branch_index == 5


def test_fresh_episode_starts_with_empty_history_even_on_a_blank_frame() -> None:
    model = ScriptedGRU(0, 1, 3)
    first = TimingPolicy(model, repeat_blank=True, guided=True)
    assert first.act(BRANCH, None)[0] == 0
    assert first.branch_index == 0
    assert first.act(BLANK, None)[0] == 1
    second = TimingPolicy(model, repeat_blank=True, guided=True)
    assert second.act(BLANK, None)[0] == 2
    assert second.proposals == [3] and second.repeated == [False]
    assert second.branch_index is None and second.guided_steps == 1
