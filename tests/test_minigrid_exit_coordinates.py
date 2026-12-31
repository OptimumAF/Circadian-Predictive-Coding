"""Synthetic pixel and tensor checks for the separated glimpse coordinates."""

import pytest

from src.adapters.minigrid_exit_coordinates import components, rotate_xy
from src.adapters.minigrid_exit_sensor import _pixel
from src.adapters.minigrid_exit_switchback import manipulate, split_route, switch_view

# Camera fixtures give the passage column, exit column, exit row relative to the
# stem wall, and expected edge/beyond mass, side, horizontal and depth offsets.
PIXELS = (
    (2, 0, -1, (1, 0, -1, 0, -1)),
    (2, 0, 1, (1, 0, -1, 0, 1)),
    (4, 6, -1, (1, 0, 1, 0, -1)),
    (4, 6, 1, (1, 0, 1, 0, 1)),
    (2, 1, -1, (0, 1, -1, -1, 0)),
    (2, 3, -1, (0, 1, -1, 1, 0)),
    (4, 5, -1, (0, 1, 1, 1, 0)),
    (4, 3, -1, (0, 1, 1, -1, 0)),
)


def _glimpse(lane, column, offset, plane, heading):
    data = [-1.0] * 148
    data[-1] = heading * 2 / 3 - 1
    for x in range(7):
        for y in range(7):
            data[_pixel(x, y)] = [-0.6, 1.0, -1.0]
    for y in range(plane + 1, 7):
        data[_pixel(3, y)] = [-0.8, -1.0, -1.0]
    data[_pixel(lane, plane + 1)] = [-0.8, -1.0, -1.0]
    data[_pixel(2, 6)] = [0.0, -0.2, -1.0]
    data[_pixel(4, 6)] = [0.0, -1.0, -1.0]
    data[_pixel(column, plane + offset)] = [-0.2, 1.0, 1.0]
    return switch_view(tuple(data))


@pytest.mark.parametrize("plane", (2, 3))
def test_relative_door_pixels_keep_their_components_across_absolute_headings(plane):
    torch = pytest.importorskip("torch")
    for heading in range(4):
        for i, (lane, column, offset, expected) in enumerate(PIXELS):
            obs = _glimpse(lane, column, offset, plane, heading)
            _, preview, _ = split_route(obs, heading)
            assert sum(preview) == preview[i] == 1
            assert components(torch.tensor(preview)).tolist() == list(expected)


def test_pooled_and_swapped_preserve_side_and_change_the_exit_displacement_only():
    torch = pytest.importorskip("torch")
    for i, bits in enumerate(torch.eye(8).tolist()):
        preview = tuple(bits)
        original = components(torch.tensor(preview))
        pooled = components(torch.tensor(manipulate(preview, "pooled")))
        swapped = components(torch.tensor(manipulate(preview, "swapped")))
        assert torch.equal(original[:3], pooled[:3]) and torch.equal(original[:3], swapped[:3])
        assert pooled[3:].count_nonzero() == 0
        assert torch.equal(swapped[3:], -original[3:])
        assert torch.equal(swapped, components(torch.eye(8)[i ^ 1]))
    assert components(torch.zeros(8)).count_nonzero() == 0


def test_reflection_and_linear_mixtures_preserve_batch_axes_and_gradients():
    torch = pytest.importorskip("torch")
    x = torch.eye(8, dtype=torch.float64).reshape(2, 4, 8).requires_grad_()
    features = components(x)
    assert features.shape == (2, 4, 5)
    assert features.dtype == x.dtype and features.device == x.device
    mirror = components(x[..., [2, 3, 0, 1, 6, 7, 4, 5]])
    torch.testing.assert_close(mirror, features * x.new_tensor([1, 1, -1, -1, 1]))
    torch.testing.assert_close(features.mean(1), components(x.mean(1)))
    features.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for shape in ((), (4,), (2, 9)):
        with pytest.raises(ValueError, match="eight"):
            components(torch.zeros(shape))


def test_clockwise_relative_heading_reexpresses_right_and_down():
    torch = pytest.importorskip("torch")
    x = torch.tensor([[2.0], [-3.0]], dtype=torch.float64)
    y = torch.tensor([[3.0], [2.0]], dtype=torch.float64)
    headings = torch.arange(4)[None, :]
    a, b = rotate_xy(x, y, headings)
    torch.testing.assert_close(a, torch.cat((x, y, -x, -y), dim=1))
    torch.testing.assert_close(b, torch.cat((y, -x, -y, x), dim=1))
    restored_x, restored_y = rotate_xy(a, b, (-headings) % 4)
    torch.testing.assert_close(restored_x, x.expand_as(a))
    torch.testing.assert_close(restored_y, y.expand_as(b))
    mx, my = rotate_xy(-x, y, (-headings) % 4)
    torch.testing.assert_close(mx, -a)
    torch.testing.assert_close(my, b)
