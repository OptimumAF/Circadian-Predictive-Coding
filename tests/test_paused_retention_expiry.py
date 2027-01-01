"""Scripted logical and elapsed witnesses on tiny paused metadata only."""

from dataclasses import replace
from math import inf, nan, nextafter
from sys import float_info

from paused_retention_fixture import assert_no_grant, literal
import pytest

from src.core.paused_retention import require_paused_retention


def test_logical_clock_alone_allows_floor_and_refuses_unconfigured_elapsed():
    metadata = literal().records.metadata
    assert_no_grant(require_paused_retention, metadata, tick=4, seconds=None)
    with pytest.raises(ValueError):
        require_paused_retention(metadata, tick=4, seconds=4.0)


def test_joint_clocks_allow_last_observation_and_last_instant_before_expiry():
    metadata = literal(elapsed=True).records.metadata
    assert_no_grant(require_paused_retention, metadata, tick=4, seconds=4.0)
    assert_no_grant(require_paused_retention, metadata, tick=6, seconds=nextafter(7.0, 0.0))


def test_inbox_can_hold_the_later_logical_floor():
    metadata = literal().records.metadata
    current = replace(metadata, owner=replace(metadata.owner, inbox_last_tick=6))
    with pytest.raises(ValueError):
        require_paused_retention(current, tick=5, seconds=None)
    assert_no_grant(require_paused_retention, current, tick=6, seconds=None)


@pytest.mark.parametrize(("tick", "seconds"), [(7, 4.0), (8, 4.0), (4, 7.0), (4, 8.0)])
def test_either_declaration_cap_expires_at_equality_and_beyond(tick, seconds):
    metadata = literal(elapsed=True).records.metadata
    with pytest.raises(ValueError):
        require_paused_retention(metadata, tick=tick, seconds=seconds)


@pytest.mark.parametrize("empty", [False, True])
def test_auxiliary_epoch_zero_expires_first_even_without_declarations(empty):
    metadata = literal(elapsed=True).records.metadata
    life = metadata.lifecycle
    owner = life.owner
    if empty:
        owner = replace(owner, catalog=(), declaration_ticks=(), declaration_seconds=())
    accounting = replace(life.lifecycle, auxiliary_started_at=0.0)
    current = replace(metadata, lifecycle=replace(life, owner=owner, lifecycle=accounting))
    assert_no_grant(require_paused_retention, current, tick=4, seconds=nextafter(5.0, 0.0))
    with pytest.raises(ValueError):
        require_paused_retention(current, tick=4, seconds=5.0)


def test_finite_original_seconds_can_still_overflow_the_deadline():
    metadata = literal(elapsed=True).records.metadata
    life = metadata.lifecycle
    ((key, _),) = life.owner.declaration_seconds
    anchor = float_info.max / 2
    owner = replace(life.owner, declaration_seconds=((key, anchor),))
    policy = replace(life.lifecycle.policy, max_retention_seconds=float_info.max)
    accounting = replace(life.lifecycle, policy=policy, last_seconds=anchor)
    current = replace(metadata, lifecycle=replace(life, owner=owner, lifecycle=accounting))
    with pytest.raises(ValueError):
        require_paused_retention(current, tick=4, seconds=anchor)


@pytest.mark.parametrize("tick", [True, -1, 2**63])
def test_external_tick_domain_is_checked_even_without_expiry_anchors(tick):
    metadata = literal().records.metadata
    life = metadata.lifecycle
    # Remove both incidental refusal paths: stale floor for True and expired
    # declarations for the first unrepresentable tick.
    owner = replace(life.owner, catalog=(), declaration_ticks=())
    current = replace(
        metadata,
        owner=replace(metadata.owner, inbox_last_tick=0),
        lifecycle=replace(life, owner=owner, lifecycle=replace(life.lifecycle, last_tick=0)),
    )
    with pytest.raises(ValueError):
        require_paused_retention(current, tick=tick, seconds=None)


@pytest.mark.parametrize("tick", [3, 4.0])
def test_invalid_or_regressing_tick_despite_current_elapsed(tick):
    metadata = literal(elapsed=True).records.metadata
    with pytest.raises(ValueError):
        require_paused_retention(metadata, tick=tick, seconds=4.0)


@pytest.mark.parametrize("seconds", [None, 4, nan, inf, 3.0])
def test_invalid_missing_or_regressing_elapsed_despite_current_tick(seconds):
    metadata = literal(elapsed=True).records.metadata
    with pytest.raises(ValueError):
        require_paused_retention(metadata, tick=4, seconds=seconds)
