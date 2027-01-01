"""Check handoff argument binding without constructing a recurrence."""

from inspect import signature

import pytest

from scripts import run_compact_handoff as handoff
from src.core.partitioned_recurrence import PartitionedRecurrence


def test_setup_binds_the_initial_vector_and_drive_table_by_name():
    width = object()
    sources, destinations, weights = object(), object(), object()
    initial, drives = object(), object()
    packed = (sources, destinations, weights, initial, drives)
    tier = {"width": width, "arms": []}

    class SetupIntercepted(Exception):
        pass

    class InertMeter:
        def call(self, scope, phase, operation, *args, **kwargs):
            assert phase == "source_setup"
            assert operation is PartitionedRecurrence
            assert args == (width, sources, destinations, weights)
            assert kwargs["drives"] is drives
            assert kwargs["initial"] is initial
            signature(operation).bind(*args, **kwargs)
            raise SetupIntercepted

    with pytest.raises(SetupIntercepted):
        handoff._arm(InertMeter(), tier, packed, None, ("full", "compact"), None)
