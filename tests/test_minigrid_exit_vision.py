"""Synthetic public pixels and neural updates, with no native environment."""

import pytest

from src.adapters.minigrid_exit_vision import ExitVision, exit_features
from src.adapters.minigrid_return_gru import ReturnGRU, public_features


def frame(*cells: tuple[int, int, int, int]) -> tuple[float, ...]:
    data = [-1.0] * 148
    for x, y, kind, state in cells:
        start = (7 * x + y) * 3
        data[start : start + 3] = [kind / 5 - 1, -1.0, float(state - 1)]
    return tuple(data)


@pytest.mark.parametrize(
    "slot,x,y,kind",
    [
        (0, 3, 5, 2),
        (1, 2, 6, 4),
        (2, 4, 6, 4),
        (3, 1, 5, 4),
        (3, 2, 5, 4),
        (4, 4, 5, 4),
        (4, 5, 5, 4),
    ],
)
def test_visual_channels_are_egocentric_and_maskable(slot, x, y, kind):
    obs = frame((x, y, kind, 2))
    bits = [0.0] * 5
    bits[slot] = 1.0
    assert exit_features(obs, rich=True) == public_features(obs) + tuple(bits)
    assert exit_features(obs, rich=False) == public_features(obs) + (0.0,) * 5
    if kind == 4:
        assert exit_features(frame((x, y, 4, 0)), rich=True)[12:] == (0.0,) * 5


def test_paired_heads_learn_from_pixels_without_changing_recurrent_state():
    torch = pytest.importorskip("torch")
    base = ReturnGRU(seed=64, association=True)
    before = base.digest()
    rng = torch.get_rng_state().clone()
    masked, rich = [ExitVision(base, seed=64, rich=flag) for flag in (False, True)]
    assert torch.equal(rng, torch.get_rng_state())
    assert masked.digest() == rich.digest()
    assert sum(p.numel() for p in rich.head.parameters()) == 768
    left, right = [frame((3, 5, 2, 0), (x, 5, 4, 2), (3, 6, 5, 0)) for x in (2, 4)]
    assert public_features(left) == public_features(right)
    assert rich.act(left, None)[0] == base.act(left, None)[0]
    demos = (((left, 0, 0.5),), ((right, 1, 0.5),))
    for head in (masked, rich):
        result = head.fit(demos, lambda: None)
        assert result["updates"] == head.updates_attempted == head.updates == 192
        assert result["transitions"] == 2
        with pytest.raises(ValueError, match="bounded"):
            head.fit(demos, lambda: None)
    assert [rich.act(obs, None)[0] for obs in (left, right)] == [0, 1]
    assert masked.act(left, None)[0] == masked.act(right, None)[0]
    assert base.digest() == before and base.updates == 0
    assert all(p.grad is None for p in base._parameters)
    original = adapted = None
    for obs in (left, frame(), right):
        _, original = base.act(obs, original)
        _, adapted = rich.act(obs, adapted)
        assert all(torch.equal(a, b) for a, b in zip(original, adapted, strict=True))


def test_failed_or_interrupted_demonstrations_do_not_step():
    pytest.importorskip("torch")
    head = ExitVision(ReturnGRU(), seed=64, rich=True)
    before = head.digest()
    with pytest.raises(ValueError, match="successful"):
        head.fit((((frame(), 0, -1.0),),), lambda: None)

    def stop():
        raise RuntimeError("limit")

    with pytest.raises(RuntimeError, match="limit"):
        head.fit((((frame(), 0, 1.0),),), stop)
    assert head.updates_attempted == 0 and head.digest() == before
