# Serving predictions during delayed feedback

The [paired runner](../scripts/run_long_feedback.py) joins the
[writer](long-feedback-writer.md) to a [segmented reader](../src/app/segmented_serving.py).
The [short experiment](scheduled-feedback.md) had no positive service and
training intersections. This longer schedule asks whether serving still
meets deadlines during larger updates, and what happens to the original
task during repeated label corruption.

[Issue #912](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/912)
covers software preparation only. A separate prospective record must pin the
integrated code, host, interpreter, provider, command, limits, interpretation,
output paths and independent checks before any measurement.

## One comparison, two service windows

The clean arm goes first. The adverse arm starts from the same initial digest
after the first reader joins and the first runtime becomes unreachable.
A weak reference checks release after collection. Both arms share one wall
deadline and RSS sampler. Within each arm a single gate, actor, inbox, shadow
and budget span all eight segments. Segments bound temporary objects.
They never restart the schedule or replenish allowances.

- The [schedule](../scripts/long_feedback_schedule.py) admits 32,000
  four-row reads per arm. Read 0 is due at the origin. Deadlines run from
  **due time**, including queueing. Slots are 9.975 ms apart and responses
  over 40 ms count as misses.
- Each of 512 packets supplies 4,096 TRAIN rows by repeating the same four
  axes 1,024 times. A packet adds 98,304 logical bytes of float64
  features and targets. The 48 MiB per arm excludes extra copies,
  Python objects and telemetry. Repetition increases work without adding
  independent examples.
- The writer starts at +80 ms, with 25 ms ticks. Feedback arrives 2, 4 or 6
  ticks after observation. The adverse arm flips both new-task labels during
  four 32-packet bursts and one old-task label on each eleventh packet outside
  those bursts. That changes 262,144 and 34,816 repeated labels respectively.
  Record actual delays from phase timestamps.
- A busy serving gate permits one later poll four ticks after label arrival.
  This can spend up to 1,536 decisions for 512 returned updates. A second
  denial ends the comparison. Guard decisions occur every eighth update.
  Only a final pass can change the actor. A refusal keeps it unchanged.
- The final commit must finish by +311 s, with rollback at +314 s and a
  writer tail through +320 s. The reader stops by +324 s and must join
  before +326 s. The clock rechecks early wakes until the remaining
  wait expires or cancellation arrives.

## How to read the evidence

The packed service stream has one 18-byte little-endian record per attempted
slot, two unsigned 64-bit timestamps and two one-byte fields. Reconstruct
due times from the global slot number. Verify the encoded length, SHA-256,
version index and flags against the reader codec.
A complete arm occupies 576,000 raw bytes before base64. The interval from
start to return is service time. Start minus due is queue delay. End minus
due is response time. Keep all misses, tails and slot indices.

A prediction must exactly match the expected output for its observed
version. Check the original actor up to commit, the promoted actor between
completed commit and rollback start, then the original after rollback.
Intervals crossing a transition remain separately counted. A refusal
requires the original version throughout. Each published arm must have
stable reads in all three periods.

Count a service and training intersection only when their half-open
intervals share positive duration. Report distinct read and update indices,
pair count and total duration. An empty set leaves the overlapping tail
undefined. An admission denial records gate priority. Neither a denial
nor a clock intersection establishes parallel CPU execution.

Only after both joins and releases do four detached eight-row calls per arm
score initial, candidate, deployed and restored states on old and new axes.
Count guard, live, fingerprint and endpoint calls separately. The maximum
is 32,262 prediction calls per arm. A final refusal saves one fingerprint.
Report each contiguous run of guard refusals and its first later pass.
A missing pass remains unknown. A pass measures recovery on the fixed guard
examples. It does not imply recovery on the endpoint set.

## Failure and resource accounting

The proposed host limit is 700 s. A cooperative 680 s pair deadline leaves
startup and exit headroom. Require one math thread, a sampled child ceiling
of 256 MiB and an exclusive file on D:. RSS samples include checkpoints and
a nominal 5 ms sampling thread. The reported boundary includes a preview
encoding. A final sample and deadline check after final encoding can still
reject the run. They are outside the serialized success snapshot. Host
timing includes startup, final serialization, file writes and process exit.
A sample can miss a transient peak. Growth checkpoints and the post-release
sample cannot establish a steady state.

Reserve at most 22 MiB of evidence, comprising a 20 MiB primary JSON, a
1 MiB write-failure sidecar and 1 MiB of supervisor evidence. Require zero
exit, closed handles, no active children, no sidecar and independent
reconciliation before reading a comparison as valid. On unresolved joins
or failed costs, the [failure ledger](../scripts/long_feedback_ledger.py)
withholds scores and retains known charges separately from unknown work.
A partial write stays in place. A terminal host failure may leave only a
prefix or no child ledger at all. Preserve every outcome without a retry.

[Writer](../tests/test_long_feedback_writer.py),
[join](../tests/test_long_feedback_join.py),
[assembly](../tests/test_long_feedback_assembly.py) and
[serialization](../tests/test_long_feedback_ledger.py) controls use invented
inputs. They cannot establish actual latency, overlap, utility, long-term
retention or readiness for a real service.
