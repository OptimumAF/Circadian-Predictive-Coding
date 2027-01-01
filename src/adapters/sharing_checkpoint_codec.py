"""Fixed-size paused sharing observations. Decoding cannot grant live authority."""

from hashlib import sha256
from struct import Struct

from src.core.checkpoint_codec import CodecBinding, CodecLimits, require_codec_digest
from src.core.resource_sharing import DeferReason, SharingLimits, SharingSnapshot

# The tag implies paused, zero serving requests and no active trainer. Fixed
# slots bound every allocation and give each deferral exactly one encoding.
_TAG = b"CPCGATE1"
_WIRE = Struct(">8s32s32s9Q")
_REASONS: tuple[DeferReason, ...] = (
    "paused",
    "resource_unavailable",
    "serving_active",
    "training_active",
    "work_quota",
)


def _exact(value: object, record: type, *names: str) -> None:
    if type(value) is not record or vars(value).keys() != set(names):
        raise ValueError("unsupported sharing record or fields")


def _counter(value: int) -> int:
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("sharing counts must be exact nonnegative signed 64-bit integers")
    return value


def _policy(policy: SharingLimits) -> tuple[int, int, int]:
    _exact(
        policy,
        SharingLimits,
        "max_serving_requests",
        "max_admitted_updates",
        "max_updates_per_poll",
    )
    policy.__post_init__()
    return (
        _counter(policy.max_serving_requests),
        _counter(policy.max_admitted_updates),
        _counter(policy.max_updates_per_poll),
    )


def _header(binding: CodecBinding, limits: CodecLimits) -> tuple[bytes, bytes]:
    _exact(
        limits, CodecLimits, "max_encoded_bytes", "max_array_bytes", "max_layers", "max_dimension"
    )
    limits.__post_init__()
    if limits.max_encoded_bytes < _WIRE.size:
        raise ValueError("sharing record exceeds original byte allowance")
    _exact(binding, CodecBinding, "source_sha256", "policy_sha256")
    binding.__post_init__()
    return bytes.fromhex(binding.source_sha256), bytes.fromhex(binding.policy_sha256)


def _counts(state: SharingSnapshot) -> list[int]:
    entries = state.deferrals
    if type(entries) is not tuple or len(entries) > len(_REASONS):
        raise ValueError("invalid sharing deferrals")
    counts = [0] * len(_REASONS)
    last = -1
    for pair in entries:
        if type(pair) is not tuple or len(pair) != 2:
            raise ValueError("invalid deferral pair")
        reason, count = pair
        if type(reason) is not str or reason not in _REASONS:
            raise ValueError("unsupported sharing reason")
        slot = _REASONS.index(reason)
        if slot <= last or not _counter(count):
            raise ValueError("expected sorted unique positive deferral counts")
        counts[slot] = count
        last = slot
    return counts


def _check_history(admitted: int, quota: int, counts: list[int]) -> None:
    # A training attempt reserves one or two updates. Reservations never decrease.
    if counts[_REASONS.index("training_active")] and admitted == 0:
        raise ValueError("training deferral requires a paid admission")
    if counts[_REASONS.index("work_quota")] and quota - admitted >= 2:
        raise ValueError("quota deferral requires fewer than two remaining slots")
    if counts[_REASONS.index("resource_unavailable")] and quota == 0:
        raise ValueError("a zero quota precludes a resource probe")


class SharingCheckpointCodec:
    """Bind detached observations to a separately supplied original sharing policy."""

    def __init__(self, original_limits: SharingLimits) -> None:
        self._original = _policy(original_limits)

    def encode(
        self, state: SharingSnapshot, *, binding: CodecBinding, limits: CodecLimits
    ) -> bytes:
        source, policy = _header(binding, limits)
        _exact(
            state,
            SharingSnapshot,
            "limits",
            "active_serving_requests",
            "training_active",
            "paused",
            "admitted_updates",
            "deferrals",
        )
        if (
            state.paused is not True
            or state.training_active is not False
            or _counter(state.active_serving_requests) != 0
        ):
            raise ValueError("sharing observation must be paused and idle")
        if (
            _policy(state.limits) != self._original
            or _counter(state.admitted_updates) > self._original[1]
        ):
            raise ValueError("sharing observation exceeds or changes original policy")
        counts = _counts(state)
        _check_history(state.admitted_updates, self._original[1], counts)
        return _WIRE.pack(_TAG, source, policy, *self._original, state.admitted_updates, *counts)

    def decode(
        self, raw: bytes, *, binding: CodecBinding, expected_sha256: str, limits: CodecLimits
    ) -> SharingSnapshot:
        source, policy = _header(binding, limits)
        if type(raw) is not bytes or len(raw) != _WIRE.size:
            raise ValueError("expected one exact sharing record")
        require_codec_digest(expected_sha256)
        if sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("sharing content digest mismatch")
        tag, saved_source, saved_policy, serving, quota, poll, admitted, *counts = _WIRE.unpack(raw)
        if (tag, saved_source, saved_policy) != (_TAG, source, policy):
            raise ValueError("sharing version or binding mismatch")
        if (serving, quota, poll) != self._original or admitted > quota:
            raise ValueError("sharing limits or paid count mismatch")
        _check_history(admitted, quota, counts)
        deferrals = tuple((key, _counter(n)) for key, n in zip(_REASONS, counts, strict=True) if n)
        return SharingSnapshot(SharingLimits(*self._original), 0, False, True, admitted, deferrals)
