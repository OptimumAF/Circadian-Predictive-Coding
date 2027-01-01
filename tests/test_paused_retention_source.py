"""Real nonblocking owner leases over empty, inert records. No examples or consent."""

import pytest
from paused_retention_fixture import assert_no_grant, options
from test_actor_shadow import PausableLearner
from test_managed_data_lifecycle import policy
from test_managed_sharing_observation import fixture

from src.adapters.paused_retention_check import require_current_paused_retention
from src.app import managed_sharing_observation as pause
from src.app.payload_ownership import PayloadOwnershipBusy
from src.core.consolidation_codec_policy import ConsolidationCodecPolicy
from src.core.data_lifecycle import LifecycleLimits
from src.core.lifecycle_codec_policy import LifecycleCodecPolicy
from src.core.managed_lifecycle_state import LifecycleCaptureLimits
from src.core.managed_record_codec_policy import ManagedRecordCodecPolicy
from src.core.managed_record_state import ManagedRecordCapture


@pytest.fixture
def paused(monkeypatch):
    # Construction uses two list-only forks. No later access to the model ports.
    source = fixture()

    def forbidden(*args, **kwargs):
        pytest.fail("metadata observation crossed a learner port")

    for name in ("fork", "predict", "train_batch", "restore_state", "snapshot_state"):
        monkeypatch.setattr(PausableLearner, name, forbidden)

    original = pause.capture_managed_paused_records(**source)
    bounds = source.pop("limits")
    # Retain installation inputs apart from the observation and its public pins.
    kwargs = options(original)
    kwargs.update(source)
    kwargs["record_policy"] = ManagedRecordCodecPolicy(
        LifecycleCodecPolicy(LifecycleLimits(4, 4), policy(), None, bounds),
        ConsolidationCodecPolicy(2, 128),
    )
    kwargs["tick"] = 0
    return kwargs


def _locks(ports):
    life = ports["lifecycle"]
    return (
        ports["owner"]._gate,
        life._registry._gate,
        life._actor._read_gate,
        ports["shared"]._runtime._write_gate,
        life._time_gate,
        ports["gate"]._gate,
    )


def test_new_detachment_keeps_the_original_owner_interval_and_returns_no_permission(
    paused, monkeypatch
):
    locks = _locks(paused)
    prior = paused["original"]
    capture = pause._capture_managed_records_leased
    repeats: list[ManagedRecordCapture] = []

    def trace(owner, lifecycle, holders, limits):
        assert not repeats and all(lock.locked() for lock in locks)
        assert owner is paused["owner"] and lifecycle is paused["lifecycle"]
        assert limits == LifecycleCaptureLimits(63, 128)  # One record already pays for the gate.
        records = capture(owner, lifecycle, holders, limits)
        assert all(lock.locked() for lock in locks)
        repeats.append(records)
        return records

    monkeypatch.setattr(pause, "_capture_managed_records_leased", trace)
    assert_no_grant(require_current_paused_retention, **paused)
    (fresh,) = repeats
    assert fresh is not prior.records and fresh.metadata is not prior.records.metadata
    assert fresh.metadata == prior.records.metadata
    for current, original in zip(fresh.authority, prior.records.authority, strict=True):
        assert current.path == original.path and current.value is original.value
    assert paused["gate"].snapshot() == prior.sharing
    assert paused["owner"].declarations == () and paused["lifecycle"]._admitted_bytes == 0
    assert paused["shared"]._runtime._budget.updates_completed == 0
    assert not any(lock.locked() for lock in locks)


def test_one_refused_request_changes_the_pinned_history_without_admitting_an_update(paused):
    gate = paused["gate"]
    with gate.training() as refusal:
        assert not refusal.allowed and refusal.reason == "paused"
    changed = gate.snapshot()
    assert changed.paused and changed.admitted_updates == 0
    assert changed.deferrals == (("paused", 1),)
    with pytest.raises(ValueError, match="sharing state differs"):
        require_current_paused_retention(**paused)
    assert gate.snapshot() == changed and paused["original"].sharing.deferrals == ()
    assert not any(lock.locked() for lock in _locks(paused))


def test_contention_on_last_gate_unwinds_the_other_leases_without_retry(paused):
    *earlier, sharing = _locks(paused)
    with sharing:
        with pytest.raises(PayloadOwnershipBusy, match="sharing payload owner"):
            require_current_paused_retention(**paused)
        assert sharing.locked() and not any(lock.locked() for lock in earlier)
    assert not sharing.locked()
    assert paused["gate"].snapshot() == paused["original"].sharing
