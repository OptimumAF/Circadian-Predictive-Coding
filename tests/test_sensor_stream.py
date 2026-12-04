"""The recurring public sensor fixture's shape, label law, and ownership."""

import numpy as np
import pytest

from src.core.sensor_stream import SensorBatch, make_sensor_stream


def test_should_produce_twelve_finite_balanced_four_frame_batches():
    batches = make_sensor_stream()

    assert type(batches) is tuple
    assert len(batches) == 12
    for batch in batches:
        assert type(batch) is SensorBatch
        assert batch.features.shape == (4, 16)
        assert batch.targets.shape == (4, 1)
        assert batch.features.dtype == np.dtype(np.float64)
        assert batch.targets.dtype == np.dtype(np.float64)
        assert np.isfinite(batch.features).all()
        assert np.isfinite(batch.targets).all()
        assert ((0.0 <= batch.features) & (batch.features <= 1.0)).all()
        np.testing.assert_array_equal(batch.targets[:, 0], [0.0, 1.0, 0.0, 1.0])


def test_should_label_every_frame_by_its_public_left_right_contrast():
    for batch in make_sensor_stream():
        frames = batch.features.reshape(4, 4, 4)
        left = frames[:, :, :2].mean(axis=(1, 2))
        right = frames[:, :, 2:].mean(axis=(1, 2))

        assert np.all(np.abs(left - right) > 0.49)
        np.testing.assert_array_equal((right > left).astype(np.float64), batch.targets[:, 0])


def test_should_shift_only_brightness_for_four_middle_batches():
    batches = make_sensor_stream()

    for index in range(4):
        np.testing.assert_array_equal(batches[index].features, batches[0].features)
        np.testing.assert_array_equal(batches[index + 4].features, batches[index].features + 0.25)
        np.testing.assert_array_equal(batches[index + 4].targets, batches[index].targets)
    np.testing.assert_array_equal(np.unique(batches[0].features), [0.1, 0.6])
    np.testing.assert_array_equal(np.unique(batches[4].features), [0.35, 0.85])


def test_should_return_exactly_to_the_original_pixels_and_targets():
    batches = make_sensor_stream()

    for index in range(4):
        np.testing.assert_array_equal(batches[index + 8].features, batches[index].features)
        np.testing.assert_array_equal(batches[index + 8].targets, batches[index].targets)


def test_should_own_every_array_without_cross_batch_or_target_aliases():
    batches = make_sensor_stream()
    arrays = tuple(array for batch in batches for array in (batch.features, batch.targets))

    for index, array in enumerate(arrays):
        assert array.flags.owndata
        for other in arrays[index + 1 :]:
            assert not np.shares_memory(array, other)
    batches[0].features[:] = -1.0
    batches[0].targets[:] = -1.0
    np.testing.assert_array_equal(np.unique(batches[1].features), [0.1, 0.6])
    np.testing.assert_array_equal(batches[1].targets[:, 0], [0.0, 1.0, 0.0, 1.0])


def test_should_reproduce_the_fixture_with_independent_arrays_on_each_call():
    first = make_sensor_stream()
    second = make_sensor_stream()

    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(left.features, right.features)
        np.testing.assert_array_equal(left.targets, right.targets)
        assert not np.shares_memory(left.features, right.features)
        assert not np.shares_memory(left.targets, right.targets)
    first[4].features[:] = -1.0
    np.testing.assert_array_equal(np.unique(second[4].features), [0.35, 0.85])


def test_should_increase_brightness_in_four_steps_and_keep_the_labels_and_return():
    abrupt = make_sensor_stream()
    gradual = make_sensor_stream(gradual_brightness=True)
    offsets = (0.0,) * 4 + (0.0625, 0.125, 0.1875, 0.25) + (0.0,) * 4

    for batch, reference, offset in zip(gradual, abrupt, offsets, strict=True):
        np.testing.assert_array_equal(batch.features, abrupt[0].features + offset)
        np.testing.assert_array_equal(batch.targets, reference.targets)
        assert not np.shares_memory(batch.features, reference.features)
        assert not np.shares_memory(batch.targets, reference.targets)
    np.testing.assert_array_equal(gradual[7].features, abrupt[7].features)
    gradual[5].targets[0, 0] = -1.0
    gradual[5].features[0, 0] = -1.0
    assert gradual[4].targets[0, 0] == gradual[6].targets[0, 0] == 0.0
    assert gradual[4].features[0, 0] >= 0.0 and gradual[6].features[0, 0] >= 0.0


@pytest.mark.parametrize("condition", ["stationary", "contrast_inversion"])
def test_should_refuse_mixing_the_gradual_fixture_with_another_condition(condition):
    with pytest.raises(ValueError, match="its own sensor condition"):
        make_sensor_stream(gradual_brightness=True, **{condition: True})


def test_should_require_an_exact_gradual_brightness_flag():
    with pytest.raises(ValueError, match="exact boolean"):
        make_sensor_stream(gradual_brightness=1)  # type: ignore[arg-type]


def test_should_use_one_original_inverted_frame_per_shifted_batch():
    full = make_sensor_stream(contrast_inversion=True)
    low = make_sensor_stream(low_data_inversion=True)
    assert [len(batch.features) for batch in low] == [4] * 4 + [1] * 4 + [4] * 4
    for tick, batch in enumerate(low):
        source = full[tick]
        selection = slice(None)
        if 4 <= tick < 8:
            row = (0, 1, 0, 1)[tick - 4]
            selection = slice(row, row + 1)
            assert batch.targets.tolist() == [[float(row)]]
        np.testing.assert_array_equal(batch.features, source.features[selection])
        np.testing.assert_array_equal(batch.targets, source.targets[selection])
        assert batch.features.flags.owndata and batch.targets.flags.owndata
    for index, batch in enumerate(low):
        for later in low[index + 1 :]:
            assert not np.shares_memory(batch.features, later.features)
            assert not np.shares_memory(batch.targets, later.targets)


@pytest.mark.parametrize("condition", ["stationary", "contrast_inversion", "gradual_brightness"])
def test_should_keep_low_data_inversion_distinct_from_other_conditions(condition):
    with pytest.raises(ValueError, match="own sensor condition"):
        make_sensor_stream(low_data_inversion=True, **{condition: True})


def test_should_visit_both_fixed_shifts_then_return_with_owned_rows():
    original = make_sensor_stream()
    negative = make_sensor_stream(contrast_inversion=True)
    longer = make_sensor_stream(three_context=True)
    expected = original[:8] + negative[4:8] + original[8:]
    assert len(longer) == 16
    for actual, prior in zip(longer, expected, strict=True):
        np.testing.assert_array_equal(actual.features, prior.features)
        np.testing.assert_array_equal(actual.targets, prior.targets)
    assert len({id(row.features) for row in longer}) == 16
    assert len({id(row.targets) for row in longer}) == 16
    longer[0].features[0, 0] = -1.0
    longer[0].targets[0, 0] = -1.0
    np.testing.assert_array_equal(longer[12].features, original[0].features)
    np.testing.assert_array_equal(longer[12].targets, original[0].targets)


def test_should_refuse_three_context_fixture_with_a_conflicting_condition():
    with pytest.raises(ValueError, match="its own sensor condition"):
        make_sensor_stream(three_context=True, low_data_inversion=True)
