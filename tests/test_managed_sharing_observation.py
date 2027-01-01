"""Single-source managed observations using finite fake learners and ports."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event, Lock

import pytest

from src.app.managed_data_lifecycle import ManagedDataLifecycle
from src.app.managed_experience import ManagedExperienceOwner
from src.app.managed_record_capture import capture_managed_records
from src.app.managed_sharing_observation import observe_managed_pause
from src.app.payload_ownership import PayloadOwnershipBusy
from src.app.resource_sharing import ResourceSharedRuntime, ServingPriorityGate
from src.app.retention_expiry import RetentionExpiryDriver
from src.core.data_erasure import ReplayPayloadErasure
from src.core.data_lifecycle import LifecycleLimits
from src.core.managed_lifecycle_state import LifecycleCaptureLimits
from src.core.payload_bytes import PayloadCopyLimits
from src.core.resource_sharing import SharingLimits
from src.core.retention_driver import RetentionDriverLimits
from test_candidate_checkpoint import controller
from test_managed_data_lifecycle import install, policy
from test_resource_sharing import shared

LIMITS = LifecycleCaptureLimits(64, 128)


def fixture(probe=None, *, optional=False):
    def forbidden():
        pytest.fail("observation invoked the original resource probe")

    resource = forbidden if probe is None else probe
    declared = SharingLimits(1, 3, 1)
    wrapper, _, _, gate, _, _ = shared(limits=declared, resource=resource)
    if optional:
        owner = ManagedExperienceOwner(wrapper, limits=LifecycleLimits(4, 4))
        life = ManagedDataLifecycle(
            owner,
            policy=replace(
                policy(), owned_payload_copies=PayloadCopyLimits(1024), max_retention_seconds=2.0
            ),
            measure_payload_bytes=lambda data: pytest.fail("measurement"),
            native_footprint=lambda model: ReplayPayloadErasure(0, 0, 0),
            native_erase=lambda model: pytest.fail("erase"),
            measure_auxiliary_bytes=lambda state: 0,
            measure_checkpoint_bytes=lambda state: 0,
            native_growth_bytes=lambda *args: 0,
            prepare_model_bytes=lambda *args: 0,
            prediction_cache_bytes=lambda *args: 0,
        )
        RetentionExpiryDriver(life, limits=RetentionDriverLimits(0.1, 4, 2.0))
    else:
        owner, life = install(wrapper)
    gate.pause()
    return dict(
        owner=owner,
        lifecycle=life,
        shared=wrapper,
        gate=gate,
        resource_available=resource,
        policy=declared,
        limits=LIMITS,
    )


def test_observation_keeps_paid_work_and_accepts_original_in_process_handoff():
    source = fixture(lambda: True)
    gate, wrapper, owner = source["gate"], source["shared"], source["owner"]
    gate.resume()
    with gate.training(attempts=2) as paid:
        assert paid.allowed
    gate.pause()
    with gate.training() as deferred:
        assert deferred.reason == "paused"
    old = wrapper._runtime
    control = controller(wrapper)
    before = capture_managed_records(owner, limits=LIMITS)
    view = observe_managed_pause(**source)
    assert view == gate.snapshot() and view.limits is not gate._limits
    assert view.admitted_updates == 2 and view.deferrals == (("paused", 1),)
    assert capture_managed_records(owner, limits=LIMITS).metadata == before.metadata
    current = control.restore(control.capture())
    assert current is wrapper._runtime and old._retired
    assert observe_managed_pause(**source) == view
    gate.resume()
    with gate.training() as last:
        assert last.allowed
    gate.pause()
    assert observe_managed_pause(**source).admitted_updates == 3
    assert view.admitted_updates == 2


def test_busy_owner_interval_releases_prior_leases_and_never_reserves_bytes(monkeypatch):
    source = fixture(optional=True)
    gate, life, owner = source["gate"], source["lifecycle"], source["owner"]
    runtime = source["shared"]._runtime
    control = controller(source["shared"])
    driver, copies = life._retention_driver, life._copy_budget
    locks = (
        driver._operation_gate,
        owner._gate,
        life._registry._gate,
        life._actor._read_gate,
        runtime._write_gate,
        control._gate,
        life._time_gate,
        copies._gate,
        gate._gate,
    )
    before = capture_managed_records(owner, limits=LIMITS)
    for lock in locks:
        with lock, pytest.raises(PayloadOwnershipBusy):
            observe_managed_pause(**source)
        assert observe_managed_pause(**source) == gate.snapshot()
    # Refusal at every site alone would not prove that the final read still
    # occurs during the common interval. Observe that boundary directly.
    original = ServingPriorityGate._observe_paused_locked
    observed = []

    def project(value):
        assert value is gate and all(lock.locked() for lock in locks)
        observed.append(True)
        return original(value)

    with monkeypatch.context() as patch:
        patch.setattr(ServingPriorityGate, "_observe_paused_locked", project)
        assert observe_managed_pause(**source) == gate.snapshot()
    assert observed == [True] and all(not lock.locked() for lock in locks)
    assert copies._charged == 0
    assert capture_managed_records(owner, limits=LIMITS).metadata == before.metadata


def test_independent_witness_refuses_alias_and_joint_port_or_lock_substitution(monkeypatch):
    source = fixture()
    owner, life, gate, wrapper = (source[key] for key in ("owner", "lifecycle", "gate", "shared"))
    alias = ResourceSharedRuntime(wrapper._runtime, gate)
    other = fixture()
    for key in ("owner", "lifecycle", "gate", "shared", "resource_available"):
        with pytest.raises(ValueError, match="original owner"):
            observe_managed_pause(**{**source, key: other[key]})
    with pytest.raises(ValueError, match="independent limits"):
        observe_managed_pause(**{**source, "policy": SharingLimits(2, 3, 1)})
    with pytest.raises(ValueError, match="independent limits"):
        observe_managed_pause(**{**source, "policy": gate._limits})
    with monkeypatch.context() as patch:
        patch.setattr(owner, "_shared", alias)
        patch.setattr(life, "_shared", alias)
        with pytest.raises(ValueError):
            observe_managed_pause(**{**source, "shared": alias})
    with monkeypatch.context() as patch:
        replacement = other["resource_available"]
        patch.setattr(gate, "_resource", replacement)
        patch.setattr(life, "_resource", replacement)
        with pytest.raises(ValueError, match="original owner"):
            observe_managed_pause(**source)
        with pytest.raises(ValueError, match="roots/ports"):
            observe_managed_pause(**{**source, "resource_available": replacement})
    with monkeypatch.context() as patch:
        replacement_gate = ServingPriorityGate(
            source["policy"], resource_available=source["resource_available"]
        )
        replacement_gate.pause()
        patch.setattr(life, "_sharing", replacement_gate)
        patch.setattr(life, "_sharing_limits", replacement_gate._limits)
        patch.setattr(wrapper, "_sharing", replacement_gate)
        with pytest.raises(ValueError, match="original owner"):
            observe_managed_pause(**source)
        with pytest.raises(ValueError, match="roots/ports"):
            observe_managed_pause(**{**source, "gate": replacement_gate})
    with monkeypatch.context() as patch:
        alternate = replace(source["policy"])
        patch.setattr(gate, "_limits", alternate)
        patch.setattr(life, "_sharing_limits", alternate)
        with pytest.raises(ValueError, match="roots/ports"):
            observe_managed_pause(**source)
    with monkeypatch.context() as patch:
        patch.setattr(gate, "_gate", Lock())
        with pytest.raises(ValueError, match="roots/ports"):
            observe_managed_pause(**source)
    assert observe_managed_pause(**source) == gate.snapshot()


def test_rebinding_alias_before_installation_cannot_relabel_original_lineage():
    declared = SharingLimits(2, 8, 2)

    def available():
        return True

    wrapper, runtime, _, gate, _, _ = shared(resource=available, limits=declared)
    alias = ResourceSharedRuntime(runtime, gate)
    owner, life = install(alias)
    gate.pause()
    with pytest.raises(ValueError, match="original sharing wrapper"):
        observe_managed_pause(
            owner,
            lifecycle=life,
            shared=alias,
            gate=gate,
            resource_available=available,
            policy=declared,
            limits=LIMITS,
        )
    assert wrapper._runtime is runtime and gate.snapshot().paused


def test_busy_gate_and_unsupported_source_never_confer_observation(monkeypatch):
    source = fixture()
    gate, wrapper = source["gate"], source["shared"]
    for value, field, replacement in (
        (gate, "_foreign", object()),
        (source["lifecycle"], "_failed", True),
        (source["lifecycle"], "_retention_fault", True),
        (wrapper, "_foreign", object()),
        (wrapper._runtime._payload_lineage, "_sharing", (lambda: wrapper, lambda: gate)),
        (gate, "_probing", False),
        (wrapper, "_action_authority", (wrapper._runtime, gate, object())),
        (wrapper, "_action_envelope", object()),
        (wrapper._runtime, "_retired", True),
        (wrapper._runtime, "_stopped", True),
        (wrapper._runtime._inbox, "_draining", True),
        (wrapper, "_action_limits", (SharingLimits(1, 2, 1), object())),
        (wrapper._runtime, "_foreign", object()),
        (wrapper._runtime._inbox, "_registration_guard", None),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(value, field, replacement, raising=False)
            with pytest.raises(ValueError):
                observe_managed_pause(**source)
    with monkeypatch.context() as patch:
        patch.delattr(gate, "_resource")
        with pytest.raises(ValueError, match="schema"):
            observe_managed_pause(**source)
    token = object()
    gate._hold_retention(token)
    with pytest.raises(PayloadOwnershipBusy):
        observe_managed_pause(**source)
    gate.resume()
    assert gate.snapshot().paused
    with pytest.raises(PayloadOwnershipBusy):
        observe_managed_pause(**source)
    gate._release_retention(token)
    with pytest.raises(ValueError, match="manual pause"):
        observe_managed_pause(**source)
    gate.pause()
    with gate._checkpoint_lease(), pytest.raises(PayloadOwnershipBusy):
        observe_managed_pause(**source)
    with gate.serving(), pytest.raises(PayloadOwnershipBusy):
        observe_managed_pause(**source)
    with pytest.raises(ValueError, match="bound"):
        observe_managed_pause(**{**source, "limits": LifecycleCaptureLimits(1, 128)})
    assert observe_managed_pause(**source) == gate.snapshot()


def test_parked_probe_remains_visible_with_no_candidate_writer():
    entered, release = Event(), Event()

    def resource():
        entered.set()
        assert release.wait(5)
        return True

    source = fixture(resource)
    gate = source["gate"]
    gate.resume()

    def reserve():
        with gate.training() as decision:
            return decision

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(reserve)
        try:
            assert entered.wait(3)
            gate.pause()
            with pytest.raises(PayloadOwnershipBusy, match="probe"):
                observe_managed_pause(**source)
        finally:
            release.set()
        assert pending.result(timeout=3).reason == "paused"
    view = observe_managed_pause(**source)
    assert view.admitted_updates == 0 and view.deferrals == (("paused", 1),)


def test_retention_state_lock_contention_is_nonblocking_across_threads():
    source = fixture(optional=True)
    driver = source["lifecycle"]._retention_driver
    with ThreadPoolExecutor(max_workers=1) as pool:
        with driver._state_gate:
            future = pool.submit(observe_managed_pause, **source)
            with pytest.raises(PayloadOwnershipBusy, match="retention state"):
                future.result(timeout=3)
    assert observe_managed_pause(**source) == source["gate"].snapshot()


def test_source_dispatch_is_checked_before_a_foreign_lease_can_run(monkeypatch):
    source = fixture()
    runtime = source["shared"]._runtime

    def foreign():
        pytest.fail("unexpected lease callback")

    with monkeypatch.context() as patch:
        # Patch the actual dict slot so undo removes the shadow on every Python version.
        patch.setitem(vars(runtime), "_payload_exclusive", foreign)
        with pytest.raises(ValueError, match="dispatch"):
            observe_managed_pause(**source)
    assert observe_managed_pause(**source) == source["gate"].snapshot()


def test_gate_in_training_cannot_be_reported_as_an_idle_managed_pause():
    source = fixture(lambda: True)
    gate = source["gate"]
    gate.resume()
    with gate.training() as reservation:
        assert reservation.allowed
        gate.pause()
        with pytest.raises(PayloadOwnershipBusy):
            observe_managed_pause(**source)
    assert observe_managed_pause(**source).admitted_updates == 1
