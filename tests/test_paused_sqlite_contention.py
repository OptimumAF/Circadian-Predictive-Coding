"""One real, empty SQLite writer reservation against an invented paused graph."""

from contextlib import closing
from dataclasses import replace
import sqlite3

from paused_sqlite_fixture import graph_factory as graph_factory, installed_lane
import pytest

from src.app.recovery_coordinator import RecoveryCoordinator
from src.core.recovery_admission import RecoveryUsage
from src.core.recovery_authority import AuthorityChange
from src.core.recovery_observation import RecoveryHostObservation
from src.core.recovery_reporting import AuthorityReport, FailureWitness, TerminalReportingFailure
from src.infra.sqlite_recovery_journal import MAX_DB_BYTES, SqliteRecoveryJournal


def test_contended_handoff_stops_only_the_witnessed_predecessor(
    tmp_path, graph_factory, monkeypatch
):
    lane = installed_lane(tmp_path, graph_factory, monkeypatch, 2)
    before = lane.receipt
    stopped = replace(before, metadata=replace(before.metadata, sequence=2, stopped=True))
    ended = RecoveryHostObservation(
        lane.host.epoch, 600, 512, 640, lane.anchor.identity, lane.worker.identity, True
    )
    expected = FailureWitness(
        before,
        AuthorityChange(before, lane.handoff, ended),
        AuthorityReport(before, stopped, ended),
        ended,
    )

    with RecoveryCoordinator(
        lane.initial, lane.journal, lane.host, lane.anchor, lane.worker
    ) as coordinator:
        assert lane.journal.read() == before
        lane.worker.ended = True
        # Only contend after sequence 1. A SQLite connection context by itself
        # would end the transaction but leave the database handle open.
        uri = lane.path.resolve().as_uri() + "?mode=rw"
        with closing(sqlite3.connect(uri, uri=True, isolation_level=None, timeout=0)) as blocker:
            blocker.execute("BEGIN IMMEDIATE").close()
            try:
                with pytest.raises(sqlite3.OperationalError) as caught:
                    lane.bridge.prepare(
                        coordinator,
                        initial=lane.initial,
                        acknowledged=before,
                        replacement=lane.replacement,
                        owner_id="next",
                    )
                assert caught.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
                assert blocker.in_transaction and blocker.total_changes == 0
            finally:
                blocker.execute("ROLLBACK").close()
            assert not blocker.in_transaction

        terminal = caught.value.__cause__
        assert isinstance(terminal, TerminalReportingFailure)
        assert isinstance(terminal.__cause__, ValueError)
        assert "previously failed" in str(terminal.__cause__)
        witness = coordinator.failure_witness
        assert witness is not None and witness == expected
        assert terminal.witness is witness
        assert not coordinator.terminal_confirmed
        assert not any(item.closed for item in (lane.anchor, lane.worker, lane.replacement))

    assert lane.anchor.closed and lane.worker.closed and lane.replacement.closed
    assert lane.host.samples == 2 and not coordinator.terminal_confirmed
    assert lane.source["shared"]._sharing is lane.gate
    assert lane.gate._gate is lane.mutex and lane.gate._resource is lane.probe
    assert lane.gate.snapshot().paused
    assert lane.source["life"]._copy_budget._charged == lane.charged

    # Sequence 2 could name either a handoff or a stop. Pin the complete record
    # independently before inspecting disk, including worker and original debit.
    assert SqliteRecoveryJournal(lane.path, before).read() == before
    assert SqliteRecoveryJournal.reconcile_terminal(lane.path, witness) == stopped
    final = SqliteRecoveryJournal(lane.path, stopped).read()
    assert final == stopped and final.worker == lane.worker.identity
    assert final.metadata.usage == RecoveryUsage(0, 0, 589_968, 0, 1, 640)

    lock = lane.path.with_name(lane.path.name + ".writer.lock")
    assert 0 < lane.path.stat().st_size <= MAX_DB_BYTES
    assert lock.stat().st_size == 1
    assert set(tmp_path.iterdir()) == {lane.path, lock}
    assert sum(path.stat().st_size for path in tmp_path.iterdir()) <= 1024**2
