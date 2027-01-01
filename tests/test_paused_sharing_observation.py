"""Gate-local observations with synthetic callbacks, no model operations."""

from concurrent.futures import ThreadPoolExecutor
from sys import maxsize
from threading import Event, Lock

import pytest

from src.app.expiry_release_proof import require_cleanup_release_dispatch
from src.app.managed_composite_capture import capture_managed_composite
from src.app.managed_composite_sources import SourceReader
from src.app.managed_record_capture import capture_managed_records
from src.app.payload_ownership import PayloadOwnershipBusy
from src.app.resource_sharing import ServingPriorityGate
from src.core.managed_composite_state import CompositeCaptureLimits
from src.core.managed_lifecycle_state import LifecycleCaptureLimits
from src.core.resource_sharing import SharingLimits
from test_managed_data_lifecycle import install
from test_resource_sharing import shared


def test_explicit_pause_is_distinct_from_hold_and_checkpoint():
    gate = ServingPriorityGate(SharingLimits(1, 0, 1), resource_available=lambda: pytest.fail())
    with pytest.raises(ValueError, match="manual pause"):
        gate.observe_paused()
    token = object()
    gate._hold_retention(token)
    assert gate.snapshot().paused
    with pytest.raises(PayloadOwnershipBusy):
        gate.observe_paused()
    with gate._checkpoint_lease(), gate.serving():
        assert gate.snapshot().active_serving_requests == 1
    gate.pause()
    with pytest.raises(PayloadOwnershipBusy):
        gate.observe_paused()
    gate._release_retention(token)
    with gate._checkpoint_lease():
        with pytest.raises(PayloadOwnershipBusy):
            gate.observe_paused()
        with gate.serving():
            assert gate.snapshot().paused
    with gate._gate, pytest.raises(PayloadOwnershipBusy):
        gate.observe_paused()
    assert gate.observe_paused() == gate.snapshot()


def test_observation_preserves_all_deferrals_and_paid_attempts():
    results = iter((False, True))
    gate = ServingPriorityGate(SharingLimits(1, 2, 1), resource_available=lambda: next(results))
    with gate.training() as refused:
        assert refused.reason == "resource_unavailable"
    with gate.serving():
        with gate.training() as refused:
            assert refused.reason == "serving_active"
        gate.pause()
        with pytest.raises(PayloadOwnershipBusy):
            gate.observe_paused()
    gate.resume()
    with gate.training(attempts=2) as paid:
        assert paid.allowed
        with gate.training() as refused:
            assert refused.reason == "training_active"
        gate.pause()
        with pytest.raises(PayloadOwnershipBusy):
            gate.observe_paused()
    gate.resume()
    with gate.training() as refused:
        assert refused.reason == "work_quota"
    gate.pause()
    with gate.training() as refused:
        assert refused.reason == "paused"
    view = gate.observe_paused()
    assert view == gate.snapshot() and view.limits is not gate._limits
    assert view.admitted_updates == 2
    assert view.deferrals == (
        ("paused", 1),
        ("resource_unavailable", 1),
        ("serving_active", 1),
        ("training_active", 1),
        ("work_quota", 1),
    )
    gate.resume()
    with gate.training() as refused:
        assert refused.reason == "work_quota"
    assert dict(view.deferrals)["work_quota"] == 1


@pytest.mark.parametrize("failure", [KeyboardInterrupt, RuntimeError, None])
def test_failed_or_malformed_probe_releases_only_its_reservation(failure):
    def probe():
        gate.pause()
        with pytest.raises(PayloadOwnershipBusy, match="probe"):
            gate.observe_paused()
        if failure is not None:
            raise failure("synthetic failure")
        return 1

    gate = ServingPriorityGate(SharingLimits(1, 1, 1), resource_available=probe)
    with pytest.raises(failure or ValueError, match="synthetic failure|exact boolean"):
        with gate.training():
            pytest.fail("invalid probe reached training")
    view = gate.observe_paused()
    assert view.admitted_updates == 0 and view.deferrals == ()


def test_both_pending_probes_must_finish_before_observation_or_complete_capture():
    entered = (Event(), Event())
    release = (Event(), Event())
    order = iter(range(2))

    def probe():
        index = next(order)
        entered[index].set()
        assert release[index].wait(5)
        return True

    wrapper, _, _, gate, _, _ = shared(resource=probe)
    owner, cleanup = install(wrapper)
    limits = CompositeCaptureLimits(LifecycleCaptureLimits(64, 128), 8192, 64, 65536, 32)

    def reserve():
        with gate.training() as decision:
            return decision.reason

    def forbidden(*args, **kwargs):
        pytest.fail("projection, measurement or copying before probe completion")

    gate.pause()
    before = capture_managed_records(owner, limits=limits.records)
    gate.resume()
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            first = pool.submit(reserve)
            assert entered[0].wait(3)
            second = pool.submit(reserve)
            assert entered[1].wait(3)
            gate.pause()
            with gate._checkpoint_lease(), gate.serving():
                assert gate.snapshot().active_serving_requests == 1
            for index, pending in enumerate((first, second)):
                assert gate.snapshot().paused and not gate.snapshot().training_active
                with pytest.raises(PayloadOwnershipBusy, match="probe"):
                    gate.observe_paused()
                with pytest.raises(PayloadOwnershipBusy, match="probe"):
                    capture_managed_composite(
                        owner,
                        limits=limits,
                        project_native=forbidden,
                        preflight=forbidden,
                        copy_state=forbidden,
                        replay_inventory=None,
                    )
                require_cleanup_release_dispatch(cleanup)
                assert cleanup.admitted_payload_bytes == 0
                release[index].set()
                assert pending.result(timeout=3) == "paused"
        finally:
            for signal in release:
                signal.set()
    view = gate.observe_paused()
    assert view.admitted_updates == 0 and view.deferrals == (("paused", 2),)
    after = capture_managed_records(owner, limits=limits.records)
    assert after.metadata == before.metadata
    with gate._gate:
        record = SourceReader(forbidden, limits).record(gate, "composite.sharing")
        assert dict(record.fields).keys() == vars(gate).keys() - {"_probing"}
        gate._unknown = 1
        with pytest.raises(ValueError, match="schema"):
            SourceReader(forbidden, limits).record(gate, "composite.sharing")


@pytest.mark.parametrize(
    "field,value",
    [
        ("_probing", False),
        ("_probing", -1),
        ("_probing", maxsize + 1),
        ("_paused", 1),
        ("_serving", False),
        ("_checkpointing", 0),
        ("_training", 0),
        ("_admitted", 2),
        ("_admitted", True),
        ("_deferrals", {"unknown": 1}),
        ("_deferrals", {"paused": False}),
        ("_deferrals", {"paused": 0}),
    ],
)
def test_malformed_metadata_cannot_masquerade_as_paused_idle(field, value):
    gate = ServingPriorityGate(SharingLimits(1, 1, 1), resource_available=lambda: pytest.fail())
    gate.pause()
    setattr(gate, field, value)
    with pytest.raises(ValueError, match="invalid sharing"):
        gate.observe_paused()
    assert not gate._gate.locked()


def test_probe_cleans_up_under_original_lock_after_replacement():
    replacement = Lock()

    def probe():
        gate._gate = replacement
        return True

    gate = ServingPriorityGate(SharingLimits(1, 1, 1), resource_available=probe)
    original = gate._gate
    with replacement, pytest.raises(ValueError, match="lock changed"):
        with gate.training():
            pytest.fail("admitted under replacement lock")
    assert not original.locked() and gate._gate is replacement
    assert gate._probing == 0 and not gate._training and gate._admitted == 0
