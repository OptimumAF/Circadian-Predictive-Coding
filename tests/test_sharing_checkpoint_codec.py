"""A sharing record is a bounded observation, never a live work allowance."""

from dataclasses import replace
from hashlib import sha256

import pytest

from src.adapters.sharing_checkpoint_codec import SharingCheckpointCodec
from src.app.resource_sharing import ServingPriorityGate
from src.core.checkpoint_codec import CheckpointCodec, CodecBinding, CodecLimits
from src.core.resource_sharing import SharingLimits, SharingSnapshot

POLICY = SharingLimits(1, 2, 1)
BINDING = CodecBinding("a" * 64, "b" * 64)
LIMITS = CodecLimits(144, 1, 1, 1)
EMPTY = SharingSnapshot(POLICY, 0, False, True, 0, ())
CODEC: CheckpointCodec[SharingSnapshot] = SharingCheckpointCodec(POLICY)


def encode(snapshot=EMPTY, limits=LIMITS):
    return CODEC.encode(snapshot, binding=BINDING, limits=limits)


def decode(raw, *, codec=CODEC, binding=BINDING, limits=LIMITS):
    return codec.decode(
        raw, binding=binding, limits=limits, expected_sha256=sha256(raw).hexdigest()
    )


def test_paid_gate_roundtrip_preserves_every_deferral_without_new_probes():
    available = iter((False, True))
    gate = ServingPriorityGate(POLICY, resource_available=lambda: next(available))
    with gate.training() as unavailable:
        assert unavailable.reason == "resource_unavailable"
    with gate.serving(), gate.training() as serving:
        assert serving.reason == "serving_active"
    with gate.training(attempts=2) as paid, gate.training() as busy:
        assert paid.allowed and busy.reason == "training_active"
    with gate.training() as quota:
        assert quota.reason == "work_quota"
    gate.pause()
    with gate.training() as paused:
        assert paused.reason == "paused"
    observed = gate.snapshot()
    raw = encode(observed)
    assert len(raw) == 144
    detached = decode(raw)
    assert detached == gate.snapshot() == observed
    assert detached.limits is not observed.limits and detached.limits is not POLICY
    assert detached.admitted_updates == 2 and len(detached.deferrals) == 5
    assert encode(detached) == raw
    gate.resume()
    with gate.training() as denied:
        assert denied.reason == "work_quota"
    assert gate.snapshot().deferrals != detached.deferrals


def test_exact_empty_and_counter_boundaries():
    assert decode(encode()) == EMPTY
    high = replace(EMPTY, deferrals=(("paused", 2**63 - 1),))
    assert decode(encode(high)) == high


@pytest.mark.parametrize(
    "changes",
    [
        {"active_serving_requests": 1},
        {"active_serving_requests": False},
        {"training_active": True},
        {"training_active": 0},
        {"paused": False},
        {"paused": 1},
        {"admitted_updates": True},
        {"admitted_updates": -1},
        {"admitted_updates": 3},
        {"limits": SharingLimits(2, 2, 1)},
        {"deferrals": []},
        {"deferrals": (["paused", 1],)},
        {"deferrals": (("paused", 1),) * 6},
        {"deferrals": (("paused", 1), ("paused", 1))},
        {"deferrals": (("work_quota", 1), ("paused", 1))},
        {"deferrals": (("unknown", 1),)},
        {"deferrals": (("paused", 0),)},
        {"deferrals": (("paused", True),)},
        {"deferrals": (("paused", 2**63),)},
        {"deferrals": (("paused",),)},
    ],
)
def test_noncanonical_observations_refuse(changes):
    with pytest.raises(ValueError):
        encode(replace(EMPTY, **changes))


@pytest.mark.parametrize("record", [EMPTY, POLICY, BINDING, LIMITS])
def test_extra_fields_cannot_be_dropped(record):
    altered = replace(record)
    object.__setattr__(altered, "unobserved", 1)
    with pytest.raises(ValueError):
        if record is POLICY:
            SharingCheckpointCodec(altered)
        else:
            CODEC.encode(
                altered if record is EMPTY else EMPTY,
                binding=altered if record is BINDING else BINDING,
                limits=altered if record is LIMITS else LIMITS,
            )


def test_original_limits_and_external_binding_are_required():
    raw = encode()
    with pytest.raises(ValueError):
        decode(raw, codec=SharingCheckpointCodec(SharingLimits(1, 3, 1)))
    for binding in (
        replace(BINDING, source_sha256="c" * 64),
        replace(BINDING, policy_sha256="c" * 64),
    ):
        with pytest.raises(ValueError):
            decode(raw, binding=binding)
    with pytest.raises(ValueError):
        CODEC.decode(raw, binding=BINDING, limits=LIMITS, expected_sha256="0" * 64)
    short = replace(LIMITS, max_encoded_bytes=143)
    with pytest.raises(ValueError):
        decode(raw, limits=short)
    with pytest.raises(ValueError):
        encode(limits=short)


def test_untrusted_bytes_refuse_even_with_matching_digest():
    raw = encode()
    for invalid in (
        raw[:-1],
        raw + b"x",
        bytearray(raw),
        b"X" + raw[1:],
        raw[:96] + (3).to_bytes(8, "big") + raw[104:],
        raw[:-8] + (2**63).to_bytes(8, "big"),
    ):
        with pytest.raises(ValueError):
            decode(invalid)


@pytest.mark.parametrize("reason,slot", [("training_active", 3), ("work_quota", 4)])
def test_impossible_deferral_history_refuses_on_both_sides(reason, slot):
    with pytest.raises(ValueError):
        encode(replace(EMPTY, deferrals=((reason, 1),)))
    raw = bytearray(encode())
    raw[104 + 8 * slot + 7] = 1
    with pytest.raises(ValueError):
        decode(bytes(raw))


def test_quota_denial_can_precede_exhaustion_but_zero_quota_never_probes():
    # A request for two attempts cannot fit in the one remaining slot.
    gate = ServingPriorityGate(POLICY, resource_available=lambda: True)
    with gate.training() as admitted:
        assert admitted.allowed
    with gate.training(attempts=2) as refused:
        assert refused.reason == "work_quota"
    gate.pause()
    assert decode(encode(gate.snapshot())) == gate.snapshot()
    zero = SharingLimits(1, 0, 1)
    codec = SharingCheckpointCodec(zero)
    invalid = replace(EMPTY, limits=zero, deferrals=(("resource_unavailable", 1),))
    with pytest.raises(ValueError):
        codec.encode(invalid, binding=BINDING, limits=LIMITS)
