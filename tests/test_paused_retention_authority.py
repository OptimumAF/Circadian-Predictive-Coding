"""Opaque authority must survive a fresh paused observation by identity."""

from dataclasses import replace

import pytest
from paused_retention_fixture import assert_no_grant, literal, options

from src.adapters import paused_retention_check as adapter


class _DigestAlias(str):
    pass


def _observe(monkeypatch, repeat):
    seen: list[bool] = []

    def capture(*args, **kwargs):
        assert not seen, "a refusal must never trigger a second observation"
        seen.append(True)
        return repeat

    monkeypatch.setattr(adapter, "capture_managed_paused_records", capture)
    return seen


def test_fresh_reference_slots_can_still_name_the_original_ports(monkeypatch):
    original = literal()
    refs = tuple(replace(ref) for ref in original.records.authority)
    repeat = replace(original, records=replace(original.records, authority=refs))
    seen = _observe(monkeypatch, repeat)
    assert_no_grant(adapter.require_current_paused_retention, **options(original))
    assert seen == [True]


def test_another_canonical_authority_digest_cannot_rebind_the_same_records(monkeypatch):
    original = literal()
    ports = options(original)
    substitute = "f" * 64
    assert ports["authority_sha256"] != substitute
    ports["authority_sha256"] = substitute
    _observe(monkeypatch, replace(original))
    with pytest.raises(ValueError):
        adapter.require_current_paused_retention(**ports)


def test_digest_lookalike_is_refused_before_requesting_a_lease(monkeypatch):
    original = literal()
    ports = options(original)
    ports["authority_sha256"] = _DigestAlias(ports["authority_sha256"])
    seen = _observe(monkeypatch, replace(original))
    with pytest.raises(ValueError):
        adapter.require_current_paused_retention(**ports)
    assert not seen


@pytest.mark.parametrize("fault", ["foreign", "replaced_pair", "split_pair"])
def test_identical_observations_cannot_substitute_live_references(monkeypatch, fault):
    original = literal()
    records = original.records
    if fault == "foreign":
        refs = literal().records.authority
    else:
        # Replacing both ends preserves the entire alias pattern on the wire.
        # Keeping just one old end also violates the local owner relationship.
        paths = {"runtime.candidate"}
        if fault == "replaced_pair":
            paths.add("inbox.learner")
        substitute = object()
        refs = tuple(
            replace(ref, value=substitute) if ref.path in paths else ref
            for ref in records.authority
        )
        assert sum(ref.value is substitute for ref in refs) == len(paths)
    repeat = replace(original, records=replace(records, authority=refs))
    seen = _observe(monkeypatch, repeat)
    with pytest.raises(ValueError):
        adapter.require_current_paused_retention(**options(original))
    assert seen == [True]
