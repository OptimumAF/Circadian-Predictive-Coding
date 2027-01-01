"""Literal paired observations with opaque references. No actual service or learning."""

from dataclasses import replace
from hashlib import sha256
from struct import Struct

import pytest

from src.adapters.managed_paused_checkpoint_codec import ManagedPausedCheckpointCodec
from src.core.checkpoint_codec import CheckpointCodec, CodecBinding, CodecLimits
from src.core.consolidation_codec_policy import ConsolidationCodecPolicy
from src.core.consolidation_cursor import ConsolidationCursor
from src.core.data_lifecycle import LifecycleLimits
from src.core.data_retention import DataRetentionPolicy
from src.core.lifecycle_codec_policy import LifecycleCodecPolicy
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
from src.core.resource_sharing import SharingLimits, SharingSnapshot

BINDING = CodecBinding("1" * 64, "2" * 64)
LIMITS = CodecLimits(16384, 1, 1, 1)
GATE = SharingLimits(1, 9, 2)
CAPTURE = "3" * 64
AUTHORITY = "4" * 64
FRAME = Struct(">8s32sQQ32s32s")


class Opaque:
    def __call__(self):
        raise AssertionError("invoked a retained port")

    def __eq__(self, other):
        raise AssertionError("compared a retained port")


def invented() -> ManagedPausedCapture:
    # One gate, one deferral reason, one record owner and one enrollment.
    holders = PayloadOwnershipLimits(3, 5)
    life = LifecycleMetadata(
        1,
        ManagedOwnerState(LifecycleLimits(2, 2), (), (), (), (), ()),
        LifecycleAccountingState(
            DataRetentionPolicy(256, 5, holders), 16, 4, False, None, None, False
        ),
        OwnershipRegistryState(holders, 1, (OwnershipEnrollment(1, "candidate", True),)),
        None,
        None,
    )
    cursor = ConsolidationCursor(1, "base", "candidate", 2, (), (), False, False, 2, True)
    owner = RuntimeRecordObservation(
        "base", "base", "candidate", 2, 2, False, False, True, 1, 1, 2, False, 1
    )
    refs: dict[str, object] = {key: Opaque() for key in RECORD_AUTHORITY_PATHS}
    for path in refs:
        if path.startswith("driver.") or path in (
            "root.copy",
            "root.driver",
            "owner._issuing",
            "copy._gate",
            "sharing._retention_hold",
        ):
            refs[path] = None
    refs["lifecycle._sharing_limits"] = GATE
    refs["owner._lifecycle"] = refs["registry._lifecycle"] = refs["root.lifecycle"]
    refs["lifecycle._owner"] = refs["root.owner"]
    refs["lifecycle._registry"] = refs["root.registry"]
    refs["lifecycle._copy_budget"] = refs["lifecycle._retention_driver"] = None
    refs["owner._shared"] = refs["lifecycle._shared"]
    refs["runtime.actor"] = refs["lifecycle._actor"]
    refs["runtime.budget"] = refs["inbox.budget"] = refs["lifecycle._budget"]
    refs["runtime.lineage"] = refs["lifecycle._lineage"]
    refs["inbox.learner"] = refs["runtime.candidate"]
    refs["inbox.clock"] = refs["lifecycle._clock"]
    refs["shared.runtime"] = refs["runtime.root"]
    return ManagedPausedCapture(
        SharingSnapshot(replace(GATE), 0, False, True, 3, (("paused", 2),)),
        ManagedRecordCapture(
            ManagedRecordMetadata(1, owner, cursor, life),
            tuple(AuthorityReference(path, refs[path]) for path in sorted(refs)),
        ),
    )


def codec(original, *, cap=4, identity=CAPTURE, authority=AUTHORITY):
    life = original.records.metadata.lifecycle
    policy = ManagedRecordCodecPolicy(
        LifecycleCodecPolicy(
            life.owner.limits, life.lifecycle.policy, None, LifecycleCaptureLimits(cap, 64)
        ),
        ConsolidationCodecPolicy(2, 64),
    )
    return ManagedPausedCheckpointCodec(
        GATE, policy, original=original, capture_sha256=identity, authority_sha256=authority
    )


def decode(port, raw, *, limits=LIMITS, binding=BINDING):
    return port.decode(raw, binding=binding, expected_sha256=sha256(raw).hexdigest(), limits=limits)


def test_exact_bytes_and_original_authority():
    state = invented()
    port: CheckpointCodec[ManagedPausedCapture] = codec(state)
    raw = port.encode(state, binding=BINDING, limits=LIMITS)
    tag, identity, gate_size, record_size, gate_hash, record_hash = FRAME.unpack_from(raw)
    assert tag == b"CPCPAUS1" and identity.hex() == CAPTURE
    assert gate_size == 144 and FRAME.size + gate_size + record_size == len(raw)
    assert gate_hash == sha256(raw[FRAME.size : FRAME.size + 144]).digest()
    assert record_hash == sha256(raw[FRAME.size + 144 :]).digest()
    exact = replace(LIMITS, max_encoded_bytes=len(raw))
    result = decode(port, raw, limits=exact)
    assert result.sharing == state.sharing and result.sharing is not state.sharing
    assert result.records.authority is state.records.authority
    assert result.records.metadata == state.records.metadata
    assert result.records.metadata is not state.records.metadata
    life = result.records.metadata.lifecycle
    assert life.registry.limits is life.lifecycle.policy.holders
    assert port.encode(result, binding=BINDING, limits=exact) == raw


def test_aggregate_limits_charge_header_gate_and_history():
    state = invented()
    port = codec(state)
    raw = port.encode(state, binding=BINDING, limits=LIMITS)
    for allowance in (FRAME.size, FRAME.size + 144, len(raw) - 1):
        small = replace(LIMITS, max_encoded_bytes=allowance)
        with pytest.raises(ValueError):
            port.encode(state, binding=BINDING, limits=small)
        with pytest.raises(ValueError):
            decode(port, raw, limits=small)
    with pytest.raises(ValueError):
        codec(state, cap=3).encode(state, binding=BINDING, limits=LIMITS)


def test_substitution_after_recomputing_envelope_and_component_hashes():
    witness = invented()
    port = codec(witness)
    raw = port.encode(witness, binding=BINDING, limits=LIMITS)
    life = witness.records.metadata.lifecycle
    advanced = replace(life, lifecycle=replace(life.lifecycle, last_tick=5))
    records = replace(
        witness.records, metadata=replace(witness.records.metadata, lifecycle=advanced)
    )
    for other in (
        replace(witness, sharing=replace(witness.sharing, admitted_updates=4)),
        replace(witness, sharing=replace(witness.sharing, deferrals=(("paused", 3),))),
        replace(witness, records=records),
    ):
        # Each proposed substitution passes both original component schemas in isolation.
        spliced = codec(other).encode(other, binding=BINDING, limits=LIMITS)
        assert len(spliced) == len(raw) and spliced != raw
        with pytest.raises(ValueError):
            decode(port, spliced)
        with pytest.raises(ValueError):
            port.encode(other, binding=BINDING, limits=LIMITS)


def test_foreign_references_with_matching_topology_and_unchanged_values():
    state = invented()
    port = codec(state)
    with pytest.raises(ValueError):
        port.encode(invented(), binding=BINDING, limits=LIMITS)
    changed = tuple(
        replace(ref, value=replace(GATE, max_serving_requests=2))
        if ref.path == "lifecycle._sharing_limits"
        else ref
        for ref in state.records.authority
    )
    bad = replace(state, records=replace(state.records, authority=changed))
    with pytest.raises(ValueError):
        codec(bad).encode(bad, binding=BINDING, limits=LIMITS)


def test_pair_requires_independent_bindings_and_full_digest():
    state = invented()
    port = codec(state)
    raw = port.encode(state, binding=BINDING, limits=LIMITS)
    with pytest.raises(ValueError):
        port.decode(raw, binding=BINDING, expected_sha256="9" * 64, limits=LIMITS)
    for field in ("source_sha256", "policy_sha256"):
        with pytest.raises(ValueError):
            decode(port, raw, binding=replace(BINDING, **{field: "a" * 64}))
    for key in ("identity", "authority"):
        with pytest.raises(ValueError):
            decode(codec(state, **{key: "b" * 64}), raw)
    with pytest.raises(ValueError):
        codec(state, identity="F" * 64)


def test_strict_framing_and_component_digests_even_with_a_fresh_outer_hash():
    state = invented()
    port = codec(state)
    raw = port.encode(state, binding=BINDING, limits=LIMITS)
    for offset in (0, 8, 47, 55, 56, 88, FRAME.size, -1):
        altered = bytearray(raw)
        altered[offset] ^= 1
        with pytest.raises(ValueError):
            decode(port, bytes(altered))
    for other in (raw[: FRAME.size - 1], raw[:-1], raw + b"x", bytearray(raw)):
        with pytest.raises(ValueError):
            decode(port, other)
