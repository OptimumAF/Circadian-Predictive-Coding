"""Invented paired provenance and authority records. No live owners or physical ports."""

from dataclasses import replace
from hashlib import sha256
from importlib import import_module
from unittest.mock import Mock

import pytest

from src.core.checkpoint_codec import CodecBinding, CodecLimits
from src.core.consolidation_codec_policy import ConsolidationCodecPolicy
from src.core.consolidation_cursor import ConsolidationCursor
from src.core.data_lifecycle import LifecycleLimits
from src.core.data_retention import DataRetentionPolicy
from src.core.lifecycle_codec_policy import LifecycleCodecPolicy
from src.core.managed_composite_state import (
    AuthorityPath,
    CompositeCaptureLimits,
    ManagedCompositeCapture,
    ManagedCompositeState,
    SourceRecord,
)
from src.core.managed_lifecycle_state import (
    AuthorityReference,
    LifecycleAccountingState,
    LifecycleCaptureLimits,
    LifecycleMetadata,
    ManagedOwnerState,
    OwnershipEnrollment,
    OwnershipRegistryState,
)
from src.core.managed_paused_capture import ManagedPausedCapture
from src.core.managed_record_codec_policy import ManagedRecordCodecPolicy
from src.core.managed_record_state import (
    RECORD_AUTHORITY_PATHS,
    ManagedRecordCapture,
    ManagedRecordMetadata,
    RuntimeRecordObservation,
)
from src.core.payload_ownership import PayloadOwnershipLimits
from src.core.recovery_admission import (
    RecoveryLimits,
    RecoveryManifest,
    RecoveryMetadata,
    RecoveryUsage,
)
from src.core.recovery_authority import AuthorityRecord
from src.core.recovery_observation import RecoveryProcessIdentity, anchored_clock_epoch
from src.core.resource_sharing import SharingLimits, SharingSnapshot

adapter = import_module("src.adapters.paused_composite_manifest")
GRAPH, PAIR, GATE = b"graph", b"pair", b"g" * 144


def digest(raw):
    return sha256(raw).hexdigest()


def original():
    return RecoveryManifest(*(char * 64 for char in "123456789"))


def bound():
    return replace(
        original(),
        payload_sha256=digest(GRAPH),
        lifecycle_sha256=digest(PAIR),
        sharing_sha256=digest(GATE),
    )


def resource():
    raise AssertionError("offline binding must not call an authority port")


def records():
    holders = PayloadOwnershipLimits(1, 1)
    policy = ManagedRecordCodecPolicy(
        LifecycleCodecPolicy(
            LifecycleLimits(0, 0),
            DataRetentionPolicy(1, 1, holders),
            None,
            LifecycleCaptureLimits(8, 64),
        ),
        ConsolidationCodecPolicy(1, 64),
    )
    lifecycle = LifecycleMetadata(
        1,
        ManagedOwnerState(policy.lifecycle.owner_limits, (), (), (), (), ()),
        LifecycleAccountingState(policy.lifecycle.lifecycle_policy, 0, 0, False, None, None, False),
        OwnershipRegistryState(holders, 1, (OwnershipEnrollment(1, "candidate", True),)),
        None,
        None,
    )
    metadata = ManagedRecordMetadata(
        1,
        RuntimeRecordObservation("a", "a", "b", 0, 1, False, False, True, 0, 0, 0, False, 1),
        ConsolidationCursor(1, "a", "b", 1, (), (), False, False, 0, True),
        lifecycle,
    )
    return policy, metadata


def capture(case, gate, policy, metadata):
    sharing = SharingSnapshot(replace(policy), 0, False, True, 1, (("paused", 2),))
    path = "composite.sharing."
    lock = object()
    pins = {name: object() for name in RECORD_AUTHORITY_PATHS}
    pins.update(
        {
            "lifecycle._sharing": gate,
            "lifecycle._resource": resource,
            "lifecycle._sharing_limits": replace(policy),
            "sharing._retention_hold": None,
            "sharing._gate": lock,
            path + "original": gate,
            path + "_gate": lock,
            path + "_resource": resource,
            path + "_retention_hold": None,
        }
    )
    refs = tuple(AuthorityReference(key, pins[key]) for key in sorted(pins))
    subset = tuple(ref for ref in refs if ref.path in RECORD_AUTHORITY_PATHS)
    if case == "reference":
        subset = (replace(subset[0]), *subset[1:])
    record = ManagedRecordCapture(replace(metadata) if case == "metadata" else metadata, subset)
    fields = dict(
        _serving=0,
        _training=False,
        _checkpointing=False,
        _paused=True,
        _admitted=sharing.admitted_updates,
        _deferrals=dict(sharing.deferrals),
        _limits=sharing.limits,
        _resource=AuthorityPath(path + "_resource", True),
        _gate=AuthorityPath(path + "_gate", True),
        _retention_hold=AuthorityPath(path + "_retention_hold", False),
    )
    if case == "deferrals":
        fields["_deferrals"] = {"paused": 1}
    source = SourceRecord(
        "src.app.resource_sharing.ServingPriorityGate", tuple(sorted(fields.items()))
    )
    state = ManagedCompositeState(
        1, metadata, (), source, SourceRecord("budget", ()), SourceRecord("clock", ()), 0
    )
    return adapter.PausedCompositeCapture(
        ManagedCompositeCapture(state, refs), ManagedPausedCapture(sharing, record)
    )


@pytest.mark.parametrize(
    "case",
    ["healthy", "original", "metadata", "reference", "deferrals", "graph", "resource", "native"],
)
def test_bind_only_the_retained_pair_with_original_reference_graph(monkeypatch, case):
    gate = object.__new__(adapter.ServingPriorityGate)
    policy = SharingLimits(1, 2, 1)
    record_policy, metadata = records()
    pair = capture(case, gate, policy, metadata)
    limits = CodecLimits(512, 64, 2, 4)
    binding = CodecBinding("1" * 64, "2" * 64)
    cap = CompositeCaptureLimits(record_policy.lifecycle.capture_limits, 128, 12, 64, 4)
    graph, paired, shared = Mock(), Mock(), Mock()
    graph.return_value.encode.return_value = b"graph-edited" if case == "graph" else GRAPH
    paired.return_value.encode.return_value = PAIR
    shared.return_value.encode.return_value = GATE
    monkeypatch.setattr(adapter, "CoupledCompositeCheckpointCodec", graph)
    monkeypatch.setattr(adapter, "ManagedPausedCheckpointCodec", paired)
    monkeypatch.setattr(adapter, "SharingCheckpointCodec", shared)
    prior = original()
    if case == "native":
        prior = replace(prior, native_sha256=digest(GRAPH))

    def bind():
        return adapter.bind_paused_manifest(
            pair,
            original=replace(pair) if case == "original" else pair,
            gate=gate,
            resource_available=(lambda: True) if case == "resource" else resource,
            binding=binding,
            original_manifest=prior,
            policy=policy,
            record_policy=record_policy,
            capture_limits=cap,
            limits=limits,
            authority_sha256="a" * 64,
            capture_sha256=digest(GRAPH),
        )

    if case != "healthy":
        with pytest.raises(ValueError):
            bind()
        paired.assert_not_called()
        assert graph.return_value.encode.call_count == int(case == "graph")
        assert shared.return_value.encode.call_count == int(case in ("graph", "deferrals"))
        return

    assert bind() == bound()
    reduced = replace(cap, records=replace(cap.records, max_records=6))
    graph.assert_called_once_with(capture_limits=reduced)
    paired.assert_called_once_with(
        policy,
        record_policy,
        original=pair.paused,
        capture_sha256=digest(GRAPH),
        authority_sha256="a" * 64,
    )
    shared.assert_called_once_with(policy)
    assert shared.return_value.encode.call_args.kwargs["limits"] == CodecLimits(144, 1, 1, 1)
    assert graph.return_value.encode.call_args.kwargs["limits"] == limits
    for codec, state in (
        (graph, pair.composite.state),
        (paired, pair.paused),
        (shared, pair.paused.sharing),
    ):
        codec.return_value.encode.assert_called_once()
        args, kwargs = codec.return_value.encode.call_args
        assert args[0] is state
        assert kwargs["binding"] == binding
    assert paired.return_value.encode.call_args.kwargs["limits"].max_encoded_bytes == 512 - len(
        GRAPH
    )


@pytest.mark.parametrize(
    "case",
    [
        "healthy",
        "advanced",
        "stale",
        "clock",
        "rss",
        "underpaid",
        "spent",
        "stopped",
        "uncertain",
        "expired",
    ],
)
def test_only_fresh_observation_can_acknowledge_the_independent_initial_record(case):
    anchor = RecoveryProcessIdentity(1, 1)
    worker = RecoveryProcessIdentity(2, 2)
    manifest = bound()
    limits = CodecLimits(512, 64, 2, 4)
    usage = RecoveryUsage(0, 0, 655 if case == "underpaid" else 656, 0, 1, 20)
    metadata = RecoveryMetadata(
        1,
        "session",
        anchored_clock_epoch(anchor),
        "owner",
        0,
        0,
        10,
        12,
        0,
        manifest,
        RecoveryLimits(1, 100, 1024, 1, 3, 100),
        usage,
        False,
        False,
    )
    initial = AuthorityRecord(metadata, anchor, worker)
    next_usage = replace(
        usage,
        peak_rss_bytes=19 if case == "rss" else 21,
        checkpoint_attempts=2 if case == "spent" else 1,
    )
    observed = {"clock": 11, "expired": 110}.get(case, 13)
    after = replace(
        metadata,
        sequence=2 if case == "advanced" else 1,
        observed_ns=observed,
        stopped=case == "stopped",
        uncertain_work=case == "uncertain",
        usage=next_usage,
    )
    receipt = replace(initial, metadata=after)
    # No initializer, lease, process registration, journal or wall clock.
    coordinator = object.__new__(adapter.RecoveryCoordinator)
    coordinator._closed = coordinator._failed = False
    coordinator._attempt = None
    coordinator._current = initial if case == "stale" else replace(receipt)
    coordinator._now = observed
    coordinator._peak = next_usage.peak_rss_bytes

    def acknowledge():
        return adapter.acknowledge_paused_manifest(
            coordinator, initial=initial, manifest=manifest, acknowledged=receipt, limits=limits
        )

    if case == "healthy":
        assert acknowledge() is receipt
    else:
        with pytest.raises(ValueError):
            acknowledge()
