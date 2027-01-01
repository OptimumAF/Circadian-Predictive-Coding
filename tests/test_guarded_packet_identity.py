"""An index in the long arm must never widen the original prefix port."""

from dataclasses import replace

import pytest
from test_feedback_cycle_identity import _pair

from scripts.feedback_packet_writer import (
    _arrival,
    _observation,
    _scheduled_arrival,
    _scheduled_observation,
)
from scripts.long_feedback_schedule import SCHEDULE


@pytest.mark.parametrize(("number", "tick", "label_tick"), [(4, 72, 74), (512, 12264, 12268)])
def test_only_canonical_long_schedule_may_supply_later_packets(number, tick, label_tick):
    source, label = _pair(number, tick, label_tick)
    packet = SCHEDULE.packets[number - 1]
    assert _scheduled_observation(source, packet).key == source.key
    assert _scheduled_arrival(label, packet).event_id == label.event_id
    with pytest.raises(ValueError, match="packet number"):
        _observation(source, number)
    with pytest.raises(ValueError, match="packet number"):
        _arrival(label, number)
    for other in (replace(packet), replace(packet, number=0), replace(packet, number=513)):
        with pytest.raises(ValueError, match="original scheduled packet"):
            _scheduled_observation(source, other)
        with pytest.raises(ValueError, match="original scheduled packet"):
            _scheduled_arrival(label, other)
