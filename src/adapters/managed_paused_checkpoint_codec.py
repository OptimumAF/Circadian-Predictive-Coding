"""In-memory bytes for a trusted same-lease observation. No owner or restore path."""

from dataclasses import replace
from hashlib import sha256
from struct import Struct
from typing import get_args

from src.adapters.managed_record_checkpoint_codec import ManagedRecordCheckpointCodec
from src.adapters.sharing_checkpoint_codec import SharingCheckpointCodec
from src.core.checkpoint_codec import CodecBinding, CodecLimits, require_codec_digest
from src.core.managed_lifecycle_validation import require_state_record
from src.core.managed_paused_capture import ManagedPausedCapture
from src.core.managed_record_codec_policy import ManagedRecordCodecPolicy
from src.core.resource_sharing import DeferReason, SharingLimits, SharingSnapshot

_TAG = b"CPCPAUS1"
_HEADER = Struct(">8s32sQQ32s32s")


class ManagedPausedCheckpointCodec:
    """Check both components against one independently retained paused capture."""

    def __init__(
        self,
        sharing_limits: SharingLimits,
        policy: ManagedRecordCodecPolicy,
        *,
        original: ManagedPausedCapture,
        capture_sha256: str,
        authority_sha256: str,
    ) -> None:
        require_codec_digest(capture_sha256)
        require_state_record(original, ManagedPausedCapture)
        require_state_record(original.sharing, SharingSnapshot)
        require_state_record(policy, ManagedRecordCodecPolicy)
        ManagedRecordCodecPolicy.__post_init__(policy)
        self._sharing = SharingCheckpointCodec(sharing_limits)
        self._identity = bytes.fromhex(capture_sha256)
        self._original = original

        # Exactly the same aggregate charge as the single-lease projection.
        reasons = original.sharing.deferrals
        if type(reasons) is not tuple or len(reasons) > len(get_args(DeferReason)):
            raise ValueError("invalid paused sharing history")
        aggregate = policy.lifecycle.capture_limits
        remaining = aggregate.max_records - 1 - len(reasons)
        if remaining < 1:
            raise ValueError("paused gate exceeds aggregate record capacity")
        lifecycle = replace(
            policy.lifecycle, capture_limits=replace(aggregate, max_records=remaining)
        )
        self._records = ManagedRecordCheckpointCodec(
            replace(policy, lifecycle=lifecycle),
            original=original.records,
            authority_sha256=authority_sha256,
        )

        # Check the captured policy reference without consulting the gate or
        # invoking equality on arbitrary authority objects.
        refs = {item.path: item.value for item in original.records.authority}
        pinned = refs["lifecycle._sharing_limits"]
        if type(pinned) is not SharingLimits:
            raise ValueError("expected the retained sharing policy")
        require_state_record(pinned, SharingLimits)
        SharingLimits.__post_init__(pinned)
        owner = original.records.metadata.owner
        if (
            pinned != sharing_limits
            or refs["sharing._retention_hold"] is not None
            or owner.stopped
            or owner.retired
            or owner.inbox_stopped
        ):
            raise ValueError("paused capture requires the original live policy and explicit pause")

    def _components(self, binding: CodecBinding, limits: CodecLimits) -> tuple[bytes, CodecLimits]:
        require_state_record(limits, CodecLimits)
        CodecLimits.__post_init__(limits)
        available = limits.max_encoded_bytes - _HEADER.size
        if available <= 0:
            raise ValueError("paused header exhausts the byte allowance")
        gate = self._sharing.encode(
            self._original.sharing,
            binding=binding,
            limits=replace(limits, max_encoded_bytes=available),
        )
        if available <= len(gate):
            raise ValueError("paused gate leaves no bytes for managed records")
        return gate, replace(limits, max_encoded_bytes=available - len(gate))

    def encode(
        self, state: ManagedPausedCapture, *, binding: CodecBinding, limits: CodecLimits
    ) -> bytes:
        require_state_record(state, ManagedPausedCapture)
        gate, remaining = self._components(binding, limits)
        # Why this: another valid gate can omit work paid since an earlier capture.
        if self._sharing.encode(state.sharing, binding=binding, limits=limits) != gate:
            raise ValueError("sharing state differs from the original paused capture")
        records = self._records.encode(state.records, binding=binding, limits=remaining)
        header = _HEADER.pack(
            _TAG,
            self._identity,
            len(gate),
            len(records),
            sha256(gate).digest(),
            sha256(records).digest(),
        )
        return header + gate + records

    def decode(
        self, raw: bytes, *, binding: CodecBinding, expected_sha256: str, limits: CodecLimits
    ) -> ManagedPausedCapture:
        require_state_record(limits, CodecLimits)
        CodecLimits.__post_init__(limits)
        if type(raw) is not bytes or not _HEADER.size < len(raw) <= limits.max_encoded_bytes:
            raise ValueError("invalid paused envelope type or size")
        require_codec_digest(expected_sha256)
        if sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("paused envelope digest differs")
        tag, identity, gate_size, record_size, gate_hash, record_hash = _HEADER.unpack_from(raw)
        if tag != _TAG or identity != self._identity:
            raise ValueError("paused capture version or identity differs")
        gate, remaining = self._components(binding, limits)
        split = _HEADER.size + len(gate)
        if (
            gate_size != len(gate)
            or record_size != len(raw) - split
            or not record_size
            or raw[_HEADER.size : split] != gate
        ):
            raise ValueError("paused component sizes or original gate differ")
        # Each component checks its own digest and binding. The record codec
        # checks the entire original metadata, alias graph and authority manifest.
        sharing = self._sharing.decode(
            gate, binding=binding, expected_sha256=gate_hash.hex(), limits=limits
        )
        records = self._records.decode(
            raw[split:], binding=binding, expected_sha256=record_hash.hex(), limits=remaining
        )
        return ManagedPausedCapture(sharing, records)
