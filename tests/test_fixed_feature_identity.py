"""Small CPU identity checks using literal inputs without a feature extraction run."""

from dataclasses import replace
from typing import Any

import pytest

from scripts.fixed_feature_identity import View, checked_bank, identity
from src.app.matched_head_benchmark import _hash_batches

TRAIN = View("train", "raw-v1", "none", 17)


@pytest.fixture
def frozen(torch):
    model = torch.nn.Sequential(torch.nn.BatchNorm2d(1)).eval().requires_grad_(False)
    model.register_buffer("offset", torch.zeros(1), persistent=False)
    return model


@pytest.fixture
def inputs(torch):
    pixels = torch.arange(8, dtype=torch.float32).reshape(4, 1, 1, 2)
    labels = torch.tensor([0, 1, 1, 0])
    return ((pixels[:2], labels[:2]), (pixels[2:], labels[2:]))


def test_identity_binds_the_view_and_both_kinds_of_backbone_state(frozen, inputs):
    original = identity(frozen, inputs, TRAIN)
    assert len(bytes.fromhex(original)) == 32
    copied = tuple((x.clone(), y.clone()) for x, y in inputs)
    assert identity(frozen, copied, TRAIN) == original
    for view in (
        replace(TRAIN, role="guard"),
        replace(TRAIN, role="validation"),
        replace(TRAIN, seed=18),
        replace(TRAIN, preprocessing="scaled"),
    ):
        assert identity(frozen, inputs, view) != original
    for state in (frozen[0].weight, frozen[0].running_mean, frozen.offset):
        state.add_(1)
        assert identity(frozen, inputs, TRAIN) != original
        state.sub_(1)
        assert identity(frozen, inputs, TRAIN) == original


def test_identity_binds_pixels_labels_and_order(frozen, inputs):
    original = identity(frozen, inputs, TRAIN)
    assert identity(frozen, inputs[::-1], TRAIN) != original
    pixels, labels = inputs[0]
    pixels[0, 0, 0, 0] += 1
    changed = identity(frozen, inputs, TRAIN)
    assert changed != original
    labels[0] = 1
    assert identity(frozen, inputs, TRAIN) != changed


@pytest.mark.parametrize(
    "change",
    [
        {"role": "test"},
        {"preprocessing": " "},
        {"augmentation": "random-crop"},
        {"seed": True},
        {"seed": -1},
        {"seed": 2**64},
    ],
)
def test_reject_invalid_or_online_views(change):
    with pytest.raises(ValueError):
        replace(TRAIN, **change)


def test_reject_mutable_and_non_cpu_backbones(frozen, inputs):
    frozen[0].train()
    with pytest.raises(ValueError, match="evaluation"):
        identity(frozen, inputs, TRAIN)
    frozen.eval().requires_grad_(True)
    with pytest.raises(ValueError, match="detached"):
        identity(frozen, inputs, TRAIN)
    frozen.requires_grad_(False).to("meta")
    with pytest.raises(ValueError, match="CPU"):
        identity(frozen, inputs, TRAIN)


def test_reject_invalid_batches(frozen, inputs):
    pixels, labels = inputs[0]
    malformed: tuple[Any, ...] = (
        (),
        list(inputs),
        ((pixels,),),
        ((pixels[:0], labels[:0]),),
        ((pixels, labels[:1]),),
        ((pixels, labels.float()),),
        ((pixels, labels - 1),),
        ((pixels, labels.to("meta")),),
        ((pixels.to("meta"), labels),),
        ((pixels.clone().requires_grad_(), labels),),
        ((pixels * float("nan"), labels),),
    )
    for invalid in malformed:
        with pytest.raises(ValueError):
            identity(frozen, invalid, TRAIN)


def test_checked_bank_isolates_consumers_and_rejects_changed_content(inputs):
    bank = tuple((pixels.flatten(1), labels) for pixels, labels in inputs)
    digest = _hash_batches(bank)
    first = checked_bank(bank, digest)
    second = checked_bank(bank, digest)
    assert _hash_batches(first) == _hash_batches(second) == digest
    first[0][0].zero_()
    first[1][1].fill_(2)
    assert _hash_batches(bank) == _hash_batches(second) == digest
    for corrupted in (bank[::-1], bank[:-1], first):
        with pytest.raises(ValueError, match="digest"):
            checked_bank(corrupted, digest)
    bank[0][1][0] = 2
    assert _hash_batches(second) == digest
    with pytest.raises(ValueError, match="digest"):
        checked_bank(bank, digest)


def test_checked_bank_requires_cpu_features_even_with_matching_digest(inputs):
    with pytest.raises(ValueError, match="float32"):
        checked_bank(inputs, _hash_batches(inputs))
    features, labels = inputs[0]
    with pytest.raises(ValueError, match="CPU"):
        checked_bank(((features.flatten(1).to("meta"), labels),), "0" * 64)


def test_revalidate_view_at_consumption(frozen, inputs):
    view = replace(TRAIN)
    object.__setattr__(view, "augmentation", "random-crop")
    with pytest.raises(ValueError, match="augmentation"):
        identity(frozen, inputs, view)
