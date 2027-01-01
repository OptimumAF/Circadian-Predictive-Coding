"""Lose one reply after SQLite has already charged paused-gate preparation."""

from dataclasses import replace

import pytest
from paused_sqlite_fixture import graph_factory as graph_factory, installed_lane
from test_retained_paused_graph_integration import IDLE

from src.app.recovery_coordinator import RecoveryCoordinator
from src.core.recovery_authority import AuthorityChange
from src.core.recovery_observation import RecoveryHostObservation
from src.core.recovery_reporting import AuthorityReport, FailureWitness, TerminalReportingFailure
from src.infra.sqlite_recovery_journal import MAX_DB_BYTES, SqliteRecoveryJournal


def test_lost_paid_return_stops_from_witness_without_refunding_or_preparing(
    tmp_path, graph_factory, monkeypatch
):
    lane = installed_lane(tmp_path, graph_factory, monkeypatch, 3)
    last = replace(lane.handoff, metadata=replace(lane.handoff.metadata, sequence=3))
    observed = RecoveryHostObservation(
        lane.host.epoch, 600, 512, 640, lane.anchor.identity, lane.replacement.identity, False
    )
    exit_seen = replace(observed, previous_owner=lane.worker.identity, previous_owner_ended=True)
    handoff = AuthorityChange(lane.receipt, lane.handoff, exit_seen)
    debit = AuthorityChange(last, lane.paid, observed)

    committed: list[AuthorityChange] = []
    advance = lane.journal.advance
    lost = RuntimeError("lost preparation debit reply")

    def lose_second_reply(change):
        assert len(committed) < 2
        assert change == (handoff, debit)[len(committed)]
        accepted = advance(change)
        assert accepted is True
        committed.append(change)
        if len(committed) == 2:
            raise lost
        return accepted

    monkeypatch.setattr(lane.journal, "advance", lose_second_reply)
    with RecoveryCoordinator(
        lane.initial, lane.journal, lane.host, lane.anchor, lane.worker
    ) as coordinator:
        assert lane.journal.read() == lane.receipt
        lane.worker.ended = True
        with pytest.raises(RuntimeError) as failure:
            lane.bridge.prepare(
                coordinator,
                initial=lane.initial,
                acknowledged=lane.receipt,
                replacement=lane.replacement,
                owner_id=lane.handoff.metadata.owner_id,
            )
        assert failure.value is lost and committed == [handoff, debit]
        assert lane.worker.closed and not lane.anchor.closed and not lane.replacement.closed
        terminal = lost.__cause__
        assert isinstance(terminal, TerminalReportingFailure)
        assert isinstance(terminal.__cause__, ValueError)
        assert "terminal authority CAS stale" in str(terminal.__cause__)
        witness = coordinator.failure_witness
        assert witness is not None and witness is terminal.witness
        # The coordinator still knew sequence three. Its attempted stop would
        # reuse sequence four with the smaller, pre-reservation charge.
        stale = replace(last, metadata=replace(last.metadata, sequence=4, stopped=True))
        assert witness == FailureWitness(
            last, debit, AuthorityReport(last, stale, observed), observed
        )
        assert not coordinator.terminal_confirmed

    assert lane.anchor.closed and lane.worker.closed and lane.replacement.closed
    assert lane.host.samples == 4
    # Pin the actual paid fork independently before asking the survivor to stop it.
    assert SqliteRecoveryJournal(lane.path, lane.paid).read() == lane.paid
    stopped = replace(lane.paid, metadata=replace(lane.paid.metadata, sequence=5, stopped=True))
    reconciled = SqliteRecoveryJournal.reconcile_terminal(lane.path, witness)
    assert reconciled == stopped
    assert SqliteRecoveryJournal(lane.path, stopped).read() == stopped
    assert not coordinator.terminal_confirmed
    assert lane.source["shared"]._sharing is lane.gate and lane.gate._gate is lane.mutex
    assert lane.gate._resource is lane.probe and lane.gate.observe_paused() == IDLE
    assert lane.source["life"]._copy_budget._charged == lane.charged

    lock = lane.path.with_name(lane.path.name + ".writer.lock")
    assert set(tmp_path.iterdir()) == {lane.path, lock}
    size = lane.path.stat().st_size
    assert 0 < size <= MAX_DB_BYTES
    assert lock.stat().st_size == 1 and size + 1 <= 1024**2
