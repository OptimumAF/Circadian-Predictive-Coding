# Which charge survives a paused handoff?

The [retained gate](retained-paused-gate.md) lives in the surviving
supervisor. The [SQLite journal](../src/infra/sqlite_recovery_journal.py)
persists one authority record. If a call fails, the last acknowledged
sequence can lag the last committed charge.

## Trace a successful preparation

The [three controls](../tests/paused_sqlite_fixture.py) each use a fresh
private database and one invented owner graph. They use real SQLite
transactions with synthetic registrations, worker exit and host readings.
For each readback, give a fresh journal an independently expected record
as its [lower bound](recovery-authority-journal.md). Compare the entire
returned record with the expected state, including worker identity, owner
generation, manifest, limits, usage and stop flag. A floor by itself permits
later states.

| Event | Sequence | Checkpoint attempts | Logical copy bytes |
| --- | ---: | ---: | ---: |
| Initial record | 0 | 1 | 589,968 |
| Coordinator initialization | 1 | 1 | 589,968 |
| Replacement handoff | 2 | 2 | 589,968 |
| Handoff observation | 3 | 2 | 589,968 |
| Paid gate reservation | 4 | 3 | 590,256 |
| Paused gate staged | 6 | 3 | 590,256 |
| Normal coordinator close | 7 | 3 | 590,256 |

The initial charge covers 262,144 producer bytes, 65,536 source bytes
including the 24-byte capture, and 262,288 binding bytes. Handoff spends
one attempt. [Preparation](paused-gate-recovery.md) prepays two 144-byte
copies and the last attempt before touching the paused gate. The two
subsequent reports advance the sequence without another charge. These
counters measure logical work. SQLite storage, locks and live memory have
separate costs. The independent 144-byte manifest check adds test scratch
beyond the production codec calls.

## Distinguish three exits

- **Success.** At sequence 6 the original installation keeps its gate and
  mutex. The staged gate shares the resource callback but owns a separate
  mutex and deferral map. Keep both paused and isolated. The retired worker
  registration closes after handoff. The coordinator closes the replacement
  and anchor on exit. Reopen against the expected stopped record at 7.
- **Writer busy.** A second connection holds `BEGIN IMMEDIATE` after
  initialization. The handoff gets `SQLITE_BUSY`. The failed adapter refuses
  the terminal write. Roll back the empty blocking transaction and close
  its connection. All three registrations close on coordinator exit.
  Expect sequence 1 with the original worker, then a witnessed stop at
  **2** retaining one attempt and 589,968 bytes. Sequence 2 here records
  a stop under the original owner. A successful handoff at 2 would have
  changed both worker and owner generation.
- **Lost reply.** The second advance commits at 4 before the injected
  exception. The coordinator still knows sequence 3. Its proposed unpaid
  stop at 4 cannot replace the different paid record at 4. Expect a
  witnessed stop at **5** with the replacement, three attempts and all
  590,256 bytes. The old registration has already closed. The coordinator
  closes the other two on exit. Neither failure supplies a staged gate.

## Stop with a surviving witness

On either failure, keep the original error and chained terminal failure.
After closure, `terminal_confirmed` remains false. Use the independent
[failure witness](recovery-terminal-authority.md) for one explicit
`SqliteRecoveryJournal.reconcile_terminal(path, witness)`. Require an
exact witnessed state. Reject an unrelated record, even at the same sequence.
Reopen with the expected stopped floor and compare the full record again.
The later stop cannot turn a failed preparation into a successful one.

The supervisor must survive with trusted custody of the original receipts
and exclusive control of the graph. These checks simulate failures inside
one process. They establish no crash tolerance or real process identity.
The bridge stays spent. A stopped row grants no activation, process restart,
retry, native restore, consent renewal or publication.
