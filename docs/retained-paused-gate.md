# Keep the original paused gate through one preparation attempt

[RetainedPausedGate](../src/adapters/retained_paused_gate.py) joins the
[paused composite manifest](paused-composite-manifest.md) and
[paid gate preparation](paused-gate-recovery.md) for a trusted supervisor that
survives its worker. Use this path only under exclusive supervisor ownership,
with the original owner graph and independently known registrations still
available. The sole output of preparation is an unpublished, manually paused
gate with its own mutex.

If the journal uses SQLite, [trace the durable charge](retained-paused-sqlite.md)
through a normal stop, writer contention or a lost acknowledgement.

While the original owner remains isolated, use the optional
[retention check](paused-retention-check.md) to reject metadata drift,
withdrawal or expiry. Preparation still requires independent authority.

## Before losing the worker

1. Keep the original anchor and worker registration objects, gate, original
   resource callback object and gate mutex independently at installation. Retain
   the declared sharing policy separately from the installed limits. Maintain
   external isolation through the entire operation. An idle pause still allows
   serving and records new deferrals.
2. Obtain one [same-lease observation](../src/app/managed_composite_capture.py)
   and keep that exact object as `original`. Supply it to the constructor with
   the existing binding inputs, including the independently known capture and
   authority digests, plus `anchor`, `worker` and `expected_mutex`. Why this:
   identical gate bytes and matching process numbers cannot identify a Python
   callback, mutex or registration. The captured mutex, original installation
   mutex and actual gate mutex must agree.
3. Retain the returned object in the supervisor. It stores the bound manifest,
   detached sharing and byte limits, gate, callback, mutex, original registrations
   and detached physical identities. Retain the original capture and other
   authority separately. Candidate bytes cannot recreate these inputs.
4. Use its `manifest` property for the independently prepaid sequence-zero
   record. Preserve the acknowledged initialization report separately while
   the original worker is live. Initialization advances to sequence one.
   Any later reservation or report supersedes that receipt.

## After the supervisor establishes loss

Call `prepare(coordinator, initial=..., acknowledged=..., replacement=..., owner_id=...)`
once with that exact survivor, its original receipts and the independently
registered replacement. Preparation first consumes this local capability. A
stale receipt, a changed retained registration or an equal-valued substitute
registration refuses before handoff. The coordinator still checks the journal,
host, prior worker exit and distinct live replacement under the original costs.

The adapter supplies the retained gate, probe and mutex, the independently
frozen policy and the standard sharing codec. The paid protocol checks the
original mutex during observation and final copying. Preserve both gates
offline and discard the new one on drift. There is no second attempt on
this object, even after a refusal before handoff.

## Admission and isolation

Before binding, reserve the original combined byte ceiling plus 144 logical
sharing bytes and one checkpoint attempt. Separately account for the source
copy, producer encoding, hashing and codec scratch, retained graph, registration
handles, memory and elapsed time as described in the manifest guide. Handoff
and preparation together spend two further checkpoint attempts and 288 logical
copy bytes under the existing ceilings. A refusal keeps every committed debit.
The gate and the journal retain their distinct work histories.

The caller must independently maintain the original clock, storage, observers,
precise process facts, prepayments, generation continuity, consent and retention.
A local one-shot latch cannot authenticate process death or account for another
owner creating a second binding. Keep both gates out of service. This path
grants no deployment, resume, process creation, durable restart, learner or inbox
installation, replay, consent renewal, retry or publication.
