"""One private metadata lane with synthetic registrations and an unpublished paused gate."""

from dataclasses import replace

from paused_sqlite_fixture import graph_factory as graph_factory, installed_lane
from test_retained_paused_graph_integration import IDLE

from src.app.recovery_coordinator import RecoveryCoordinator
from src.core.recovery_admission import RecoveryUsage
from src.core.recovery_authority import AuthorityRecord
from src.core.recovery_observation import RecoveryProcessIdentity
from src.infra.sqlite_recovery_journal import MAX_DB_BYTES, SqliteRecoveryJournal


def test_real_paid_handoff_leaves_a_stopped_record_and_two_isolated_pauses(
    tmp_path, graph_factory, monkeypatch
):
    lane = installed_lane(tmp_path, graph_factory, monkeypatch, 1)
    journal = lane.journal
    initial, receipt = lane.initial, lane.receipt
    anchor, worker, successor = lane.anchor, lane.worker, lane.replacement
    assert initial.anchor == RecoveryProcessIdentity(13, 103)
    assert initial.worker == RecoveryProcessIdentity(23, 203)
    assert successor.identity == RecoveryProcessIdentity(33, 303)
    assert initial.metadata.manifest.payload_sha256 == lane.digest
    assert initial.metadata.usage == RecoveryUsage(0, 0, 589_968, 0, 1, 512)

    # Fix every witness before touching the adapter. The disk supplies no identity.
    handoff, paid = lane.handoff, lane.paid
    assert handoff.anchor == paid.anchor == initial.anchor
    assert handoff.worker == paid.worker == successor.identity
    assert handoff.metadata.usage == RecoveryUsage(0, 0, 589_968, 0, 2, 640)
    assert paid.metadata.usage == RecoveryUsage(0, 0, 590_256, 0, 3, 640)
    reported = replace(handoff, metadata=replace(handoff.metadata, sequence=3))
    staged = replace(paid, metadata=replace(paid.metadata, sequence=6))
    stopped = replace(staged, metadata=replace(staged.metadata, sequence=7, stopped=True))

    def verify(floor: AuthorityRecord) -> None:
        record = SqliteRecoveryJournal(lane.path, floor).read()
        assert record == floor and record is not floor

    def forbidden(*args, **kwargs):
        raise AssertionError("paused handoff requested native completion or publication")

    # Inspect each debit through a new adapter after the real CAS releases its lock,
    # before the coordinator can move on to the next health report.
    advance = journal.advance
    debits: list[AuthorityRecord] = []

    def observe_change(change):
        assert len(debits) < 2
        before, after = ((receipt, handoff), (reported, paid))[len(debits)]
        assert (change.expected, change.proposed) == (before, after)
        assert worker.closed is bool(debits)
        committed = advance(change)
        assert committed is True
        verify(after)
        debits.append(after)
        return committed

    monkeypatch.setattr(journal, "advance", observe_change)
    for name in ("publication_lease", "publication_guard", "complete"):
        monkeypatch.setattr(journal, name, forbidden)

    verify(initial)
    with RecoveryCoordinator(initial, journal, lane.host, anchor, worker) as owner:
        verify(receipt)
        assert not anchor.closed and not worker.closed and not successor.closed
        worker.ended = True  # Scripted observation only.
        detached = lane.bridge.prepare(
            owner,
            initial=initial,
            acknowledged=receipt,
            replacement=successor,
            owner_id="next",
        )
        assert debits == [handoff, paid]
        verify(staged)
        assert worker.closed and not anchor.closed and not successor.closed
        assert not owner.terminal_confirmed and owner.failure_witness is None
        assert lane.source["shared"]._sharing is lane.gate and lane.gate._gate is lane.mutex
        assert detached is not lane.gate and detached._gate is not lane.mutex
        assert detached._deferrals is not lane.gate._deferrals
        assert detached._resource is lane.gate._resource is lane.probe
        assert detached.observe_paused() == lane.gate.observe_paused() == IDLE

    assert owner.terminal_confirmed and anchor.closed and worker.closed and successor.closed
    witness = owner.failure_witness
    assert witness is not None and witness.expected == staged and witness.attempted is None
    assert witness.terminal_attempt is not None and witness.terminal_attempt.proposed == stopped
    assert lane.host.samples == 6
    assert lane.source["life"]._copy_budget._charged == lane.charged
    assert lane.source["runtime"]._budget.updates_completed == 0
    verify(stopped)
    assert detached.observe_paused() == lane.gate.observe_paused() == IDLE
    lock = lane.path.with_name(lane.path.name + ".writer.lock")
    assert set(tmp_path.iterdir()) == {lane.path, lock}
    assert 0 < lane.path.stat().st_size <= MAX_DB_BYTES == 256 * 1024
    assert lock.stat().st_size == 1
    assert sum(path.stat().st_size for path in tmp_path.iterdir()) <= 1024 * 1024
