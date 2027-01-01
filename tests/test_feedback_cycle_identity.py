"""Literal schedule identities at the observation and label boundaries, without a runner."""

from dataclasses import replace
from struct import pack
from typing import Any

import numpy as np
import pytest

from scripts.feedback_packet_writer import _arrival, _observation
from scripts.feedback_train_blocks import Matrix
from src.core.experience import Experience, ExperiencePermissions, LabelArrival

_TRAIN = ExperiencePermissions(training=True)


def _pair(
    number: int, observed: int, arrived: int
) -> tuple[Experience[Matrix], LabelArrival[Matrix]]:
    features = np.array([[-0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]], dtype=np.float64)
    labels = np.array([[1.0], [-0.0], [0.0], [1.0]], dtype=np.float64)
    sample = f"packet-{number}"
    return (
        Experience(sample, "pilot", observed, "pilot-base", features, "train", _TRAIN),
        LabelArrival(f"label-{number}", sample, "pilot", arrived, "pilot-base", labels),
    )


@pytest.mark.parametrize(
    ("number", "observed", "arrived"),
    [(1, 0, 2), (2, 24, 28), (3, 48, 54)],
)
def test_global_identity_and_independent_detached_rows(
    number: int, observed: int, arrived: int
) -> None:
    source, label = _pair(number, observed, arrived)
    observation = _observation(source, number)
    source.features.fill(99.0)
    arrival = _arrival(label, number)
    label.targets.fill(42.0)
    assert observation.key == arrival.key == ("pilot", f"packet-{number}")
    assert observation.model_version == arrival.model_version == "pilot-base"
    assert observation.role == arrival.role == "train"
    assert observation.permissions == _TRAIN
    assert observation.observed_at == observed
    assert arrival.arrived_at == arrived
    assert arrival.event_id == f"label-{number}"
    assert observation.features.data == pack("=8d", -0.0, 1, 2, 3, 4, 5, 6, 7)
    assert arrival.targets.data == pack("=4d", 1, -0.0, 0, 1)


def test_original_call_shape_still_admits_only_packet_one() -> None:
    first, label = _pair(1, 0, 2)
    assert _observation(first) == _observation(first, 1)
    assert _arrival(label) == _arrival(label, 1)
    later, other = _pair(2, 24, 28)
    with pytest.raises(ValueError):
        _observation(later)
    with pytest.raises(ValueError):
        _arrival(other)


@pytest.mark.parametrize("selector", [True, 1.0, 0, 4])
def test_require_an_exact_integer_in_the_three_packet_prefix(selector: Any) -> None:
    # Packet four is valid in the longer schedule and outside this shorter authorization.
    source, label = _pair(4, 72, 74) if selector == 4 else _pair(1, 0, 2)
    with pytest.raises(ValueError, match="packet number"):
        _observation(source, selector)
    with pytest.raises(ValueError, match="packet number"):
        _arrival(label, selector)


def test_packet_two_cannot_reuse_an_earlier_sample_or_label_event() -> None:
    source, label = _pair(2, 24, 28)
    with pytest.raises(ValueError):
        _observation(replace(source, sample_id="packet-1"), 2)
    with pytest.raises(ValueError):
        _arrival(replace(label, event_id="label-1"), 2)
    with pytest.raises(ValueError):
        _arrival(replace(label, sample_id="packet-1"), 2)


def test_third_packet_requires_global_ticks_even_when_a_relative_delay_matches() -> None:
    source, label = _pair(3, 0, 6)
    with pytest.raises(ValueError):
        _observation(source, 3)
    with pytest.raises(ValueError):
        _arrival(label, 3)


def test_candidate_identity_cannot_replace_the_original_source() -> None:
    source, label = _pair(3, 48, 54)
    with pytest.raises(ValueError):
        _observation(replace(source, model_version="pilot-new"), 3)
    with pytest.raises(ValueError):
        _arrival(replace(label, model_version="pilot-new"), 3)


def test_later_packets_do_not_add_replay_permission_or_change_training_role() -> None:
    source, label = _pair(2, 24, 28)
    mixed = ExperiencePermissions(training=True, replay=True)
    with pytest.raises(ValueError):
        _observation(replace(source, permissions=mixed), 2)
    with pytest.raises(ValueError):
        _arrival(replace(label, role="inner_guard"), 2)
