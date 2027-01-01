"""Only invented paired metadata, independent digests and opaque retained references."""

from dataclasses import replace
from hashlib import sha256

import pytest

from paused_retention_fixture import literal, options
from src.adapters import paused_retention_check as check
from src.adapters.managed_paused_checkpoint_codec import ManagedPausedCheckpointCodec
from test_managed_paused_checkpoint_codec import AUTHORITY, BINDING, CAPTURE, LIMITS


@pytest.fixture
def pinned(monkeypatch):
    original = literal()
    monkeypatch.setattr(
        check, "capture_managed_paused_records", lambda *args, **kwargs: replace(original)
    )
    return options(original)


@pytest.mark.parametrize(
    "field",
    ["source_sha256", "policy_sha256", "payload_sha256", "lifecycle_sha256", "sharing_sha256"],
)
def test_each_independent_wire_pin_matters_even_for_unchanged_metadata(pinned, field):
    manifest = pinned["manifest"]
    old = getattr(manifest, field)
    # Keep the replacement digest well formed and change just one nibble.
    other = ("1" if old[0] == "0" else "0") + old[1:]
    pinned["manifest"] = replace(manifest, **{field: other})
    with pytest.raises(ValueError):
        check.require_current_paused_retention(**pinned)


@pytest.mark.parametrize("short_by", [0, 1])
def test_capacity_charges_the_complete_pair_including_header_and_gate(pinned, short_by):
    original = pinned["original"]
    codec = ManagedPausedCheckpointCodec(
        pinned["policy"],
        pinned["record_policy"],
        original=original,
        capture_sha256=CAPTURE,
        authority_sha256=AUTHORITY,
    )
    raw = codec.encode(original, binding=BINDING, limits=LIMITS)
    assert sha256(raw).hexdigest() == pinned["manifest"].lifecycle_sha256
    pinned["limits"] = replace(LIMITS, max_encoded_bytes=len(raw) - short_by)
    if short_by:
        with pytest.raises(ValueError):
            check.require_current_paused_retention(**pinned)
    else:
        check.require_current_paused_retention(**pinned)


def test_gate_and_deferral_history_leave_no_capacity_for_managed_records(pinned):
    policy = pinned["record_policy"]
    life = policy.lifecycle
    # The gate and its one deferral reason fill both slots before the owner.
    assert len(pinned["original"].sharing.deferrals) == 1
    limits = replace(life.capture_limits, max_records=2)
    pinned["record_policy"] = replace(policy, lifecycle=replace(life, capture_limits=limits))
    with pytest.raises(ValueError):
        check.require_current_paused_retention(**pinned)
