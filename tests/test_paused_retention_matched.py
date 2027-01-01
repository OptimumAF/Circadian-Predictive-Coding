"""Matching digests cannot renew a withdrawn or expired declaration."""

from dataclasses import replace
from math import nextafter

import pytest
from paused_retention_fixture import assert_no_grant, literal, options

from src.adapters import paused_retention_check as adapter


@pytest.mark.parametrize(
    ("withdrawal", "tick", "seconds", "reason"),
    [
        ("opted_out", 4, 4.0, "opt-out"),
        ("revoked_keys", 4, 4.0, "revoked"),
        (None, 7, 4.0, "tick retention expired"),
        (None, 4, 7.0, "elapsed retention deadline"),
        (None, 6, nextafter(7.0, 0.0), None),
    ],
)
def test_pinned_declaration_still_requires_current_authority(
    monkeypatch, withdrawal, tick, seconds, reason
):
    original = literal(elapsed=True)
    if withdrawal:
        metadata = original.records.metadata
        lifecycle = metadata.lifecycle
        declaration = lifecycle.owner.catalog[0]
        owner = (
            replace(lifecycle.owner, opted_out=(declaration.provenance.subject_id,))
            if withdrawal == "opted_out"
            else replace(lifecycle.owner, revoked_keys=(declaration.key,))
        )
        updated = replace(metadata, lifecycle=replace(lifecycle, owner=owner))
        original = replace(original, records=replace(original.records, metadata=updated))
    kwargs = options(original)
    kwargs.update(tick=tick, seconds=seconds)
    monkeypatch.setattr(
        adapter, "capture_managed_paused_records", lambda *args, **kw: replace(original)
    )
    if reason is None:
        assert_no_grant(adapter.require_current_paused_retention, **kwargs)
    else:
        with pytest.raises(ValueError, match=reason):
            adapter.require_current_paused_retention(**kwargs)
