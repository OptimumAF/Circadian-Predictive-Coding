# Prepare a paused gate after a worker exits

Use [prepare_paused_gate](../src/app/paused_gate_recovery.py) only when the
coordinator, source gate and original resource probe survive the worker.
The helper stages a **fresh, unpublished, manually paused gate**. It returns
the gate to the trusted caller. The caller must keep both gates out of service.
A second consumer could spend the same remaining allowance twice.

## What the survivor must retain

Before the worker exits, a surviving supervisor with exclusive ownership can
[bind the original gate and mutex](retained-paused-gate.md) for one preparation
attempt.

Keep the following independently of the lost worker and any proposed bytes.

- The original [coordinator](recovery-coordinator.md) with its live anchor,
  original worker registration, trusted observer and high-water journal witness.
  Retain the exact acknowledged `AuthorityRecord` including the latest report.
  For example, initialization itself advances the sequence.
- The original manual pause and idle gate, the independent `SharingLimits`
  and the exact resource callback object supplied at installation. Retain the
  original callable even for a bound method. Keep the gate isolated throughout
  preparation. A pause still permits deferral accounting and serving.
- A trusted [sharing codec](../src/adapters/sharing_checkpoint_codec.py)
  configured with the original sharing limits. The acknowledged manifest must
  already bind the [paused gate record](durable-checkpoint-codecs.md#paused-sharing-observations)
  under its source and policy digests. The sharing digest covers all 144 bytes,
  including admitted attempts and every recorded deferral. The surviving owner
  supplies trusted installations, registrations and observations. A digest
  cannot authenticate a callback or attest process death.

If those bindings are unavailable, keep the replacement offline. The
[paired witness](managed-paused-checkpoint-codec.md) retains original references
and describes the interval. It cannot supply a lost resource port, renew consent
or recreate a coordinator. The native-only completion path still requires a
native-only payload.

For a mutex identity check, retain the original gate's `_gate` lock at trusted
installation and pass that exact object as `expected_mutex` to
`prepare_paused_gate`. Reading the field again during recovery cannot establish
continuity. Omission preserves the legacy call. The paid preparation rejects
explicit `None`, a different lock or a missing binding.

Before each of the two nonblocking leases, the gate checks the retained mutex
by identity and acquires only that lock. It checks again under the lock around
observation and final copying, then after release. The codec runs between
leases. Keep the source isolated through return, including codec and host
checks. Boundary checks cannot detect a substitution restored between reads
or prove that a particular capture used this gate and probe. The same charges
apply on refusal after reservation.

## Preparation and costs

1. The optional `expected` handoff argument checks the independent predecessor
   against the surviving coordinator inside its exclusive lane. The ordinary
   persisted comparison and observation of the original registered worker's
   exit still apply. A successful handoff spends one checkpoint attempt,
   advances the owner epoch once and checks the distinct live replacement.
2. The coordinator [reserves](recovery-authority-journal.md) one further attempt
   and 288 logical copy bytes before gate observation or codec work. This covers
   one encoded and one decoded 144-byte component. Python objects, locks, hashing
   scratch and journal/host overhead consume additional memory and elapsed time.
   Apply the original clock and RSS ceilings and any separate host limits.
   These 288 bytes describe charged component work only.
3. Inside the paid lane, require exactly that successor and the two reservations.
   The sequence advances four times up to preparation, once for each reservation
   and once for each following observation. An intervening operation fails this
   continuity check. The final host check after preparation adds one more report.
   The handoff and preparation are separate commits. A short second allowance
   leaves the handoff spent.
4. Match the original limits and probe identity, validate the encoded digest,
   decode under the same binding and compare the complete snapshot. The codec
   runs outside the sharing mutex. Under the original mutex recheck the explicit
   pause, idle probes, counter history and callback identity. The replacement
   gets its own mutex, limits and deferral map. It retains the exact probe
   without calling it. A failed or late check withholds the result. Committed
   charges survive even if no replacement is returned.

The gate counts admitted attempts. For example, two paid attempts under a
five-attempt gate leave at most three more, even if one fit failed. Journal
update admissions, completions and grants belong to separate ledgers. This
step spends zero grants and zero native updates. A later action must satisfy
every applicable original resource ceiling.

## Stop boundary

The [literal controls](../tests/test_paused_gate_recovery.py) use invented
registrations and an in-memory authority. They exercise the refusal and
accounting contract. The source stays paused and the helper supplies no
publication callback. A caller must discard the staged gate on any subsequent
drift. The broader handoff still needs independent permission, original
lineage and lifecycle checks, complete learner and inbox state, expiry
enforcement and one guarded publication. Supervisor loss, clock discontinuity,
ambiguous charges, stale receipts and uncertain work require refusal.
