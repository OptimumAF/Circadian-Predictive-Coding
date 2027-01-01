"""Direct status controls on invented records with time inside both retention limits."""

from dataclasses import replace

import pytest

from src.core.managed_lifecycle_state import RetentionDriverRecord
from src.core.paused_retention import require_paused_retention
from src.core.retention_driver import RetentionDriverLimits
from paused_retention_fixture import assert_no_grant, literal


@pytest.mark.parametrize("elapsed", [False, True])
def test_current_ready_candidate_passes_status_checks(elapsed):
    state = literal(elapsed=elapsed).records.metadata
    assert_no_grant(require_paused_retention, state, tick=4, seconds=4.0 if elapsed else None)


@pytest.mark.parametrize(
    ("stopped", "retired", "payload_ready", "inbox_stopped", "failed"),
    [
        pytest.param(True, False, True, False, False, id="stopped"),
        pytest.param(False, True, True, False, False, id="retired"),
        pytest.param(False, False, False, False, False, id="unready"),
        pytest.param(True, False, True, True, False, id="inbox-stopped"),
        pytest.param(True, False, True, False, True, id="failed-lifecycle"),
    ],
)
def test_refuse_unavailable_original(stopped, retired, payload_ready, inbox_stopped, failed):
    state = literal().records.metadata
    # Keep the cursor and candidate enrollment consistent with the observed runtime.
    # Both a failed lifecycle and a stopped inbox require a stopped cursor.
    flags = dict(stopped=stopped, retired=retired, payload_ready=payload_ready)
    life = state.lifecycle
    holder = replace(life.registry.holders[0], ready=payload_ready)
    changed = replace(
        state,
        owner=replace(state.owner, inbox_stopped=inbox_stopped, **flags),
        consolidation=replace(state.consolidation, **flags),
        lifecycle=replace(
            life,
            registry=replace(life.registry, holders=(holder,)),
            lifecycle=replace(life.lifecycle, failed=failed),
        ),
    )
    with pytest.raises(ValueError):
        require_paused_retention(changed, tick=4, seconds=None)


def test_refuse_retention_fault_even_when_runtime_ready():
    state = literal(elapsed=True).records.metadata
    life = state.lifecycle
    fault = replace(life, lifecycle=replace(life.lifecycle, retention_fault=True))
    with pytest.raises(ValueError):
        require_paused_retention(replace(state, lifecycle=fault), tick=4, seconds=4.0)


@pytest.mark.parametrize("withdrawal", ["opted_out", "revoked_keys"])
def test_refuse_either_independent_withdrawal(withdrawal):
    state = literal().records.metadata
    life = state.lifecycle
    declaration = life.owner.catalog[0]
    owner = (
        replace(life.owner, opted_out=(declaration.provenance.subject_id,))
        if withdrawal == "opted_out"
        else replace(life.owner, revoked_keys=(declaration.key,))
    )
    with pytest.raises(ValueError):
        require_paused_retention(
            replace(state, lifecycle=replace(life, owner=owner)), tick=4, seconds=None
        )


def test_refuse_even_idle_configured_driver():
    state = literal(elapsed=True).records.metadata
    driver = RetentionDriverRecord(
        limits=RetentionDriverLimits(1.0, 2, 5.0),
        state="ready",
        polls=0,
        purges=0,
        cleanup_attempts=0,
        created_at=2.0,
        held=False,
        pending=False,
        error_type=None,
        stop_set=False,
        wake_set=False,
        purged_set=False,
        thread_present=False,
        thread_alive=False,
    )
    with pytest.raises(ValueError):
        require_paused_retention(
            replace(state, lifecycle=replace(state.lifecycle, driver=driver)), tick=4, seconds=4.0
        )
