# Comparing a learned controller with a tuned periodic policy

The [controller-shift script](../scripts/run_controller_shift.py) prepares a
synthetic binary classification comparison. Preview its settings without
constructing a learner or any examples.

```shell
python -B -m scripts.run_controller_shift --describe
python -B -m pytest -p no:cacheprovider -q tests/test_controller_shift.py
```

The [scripted tests](../tests/test_controller_shift.py) substitute a counter
and literal examples for the study learner and data. They exercise the real
selection and FIFO code. They supply no evidence of a controller advantage.

Numerical execution needs a separate prospective protocol and allowance.
The mutually exclusive `--output PATH` option reserves a new file before
work begins. Keep that file even if it is empty or the command fails. A failed
invocation gives no permission to repeat the work. The script reads no saved
study, simulator, historical checkpoint or reserved evaluation room.

## What changes across streams

The [packet factory](../scripts/controller_shift_packets.py) assigns disjoint
row numbers to the two fit contexts, tuning streams and eight paired cells.
The sign on axis 0 determines the old task A and the sign on axis 1 determines
the new task B. The other axis is ±0.2. A fixed permutation assigns a signal
magnitude between 0.55 and 0.95 to each example. Every task contributes equal
positive and negative counts before corruption. Only TRAIN labels can flip.

The [learner](../scripts/controller_shift_window.py) starts from an explicit
2→4→1 NumPy backpropagation model with tanh pairs for ±x0 and ±x1. Seed 307
initializes the model before the script sets all weights. Initial output
weights are (0.5, −0.5, 0, 0) and biases are zero. Each window takes a fresh
fork of the same source. The script checks the rate 0.15 separately because
the model snapshot omits the adapter's learning rate.

1. The source predicts one clean A packet and one B packet with mistakes.
   Each context gets two disposable windows in order, wait then wake once.
   The [counterfactual controller](../src/app/counterfactual_controller.py)
   checks the source and delayed returns, then freezes one choice per context.
2. [Reference selection](reference-selection.md) runs periods 1 and 2 on
   TRAIN, then on validation. TRAIN uses four B rows in each eight-row
   packet. Validation repeats B counts 2, 4, 6, 4 and inverts one label every
   fourth packet. The flip index advances by three modulo eight on each
   corrupted packet. Maximum validation change is two B rows. Only validation
   utility selects the period, with period 1 winning an exact tie.
3. One call with the selected receipt opens the eight paired cells. Each
   crosses the three factors below. First arm alternates by parity of the
   three factor indices to balance order within each factor. The two arms
   have identical inputs and clean endpoints within a cell.

| Factor | First level | Second level |
| --- | --- | --- |
| Recurrence | 4 A, 8 B, 4 A packets | 2 A, 4 B, 4 A, 4 B, 2 A packets |
| Drift | Abrupt change of 8 B rows | Replace each adjacent 0→8 boundary by 2→6 and reverse symmetrically, maximum change 4 |
| Corruption | One rotating flip per packet | Same first flip plus another three positions later |

Each cell still presents 64 A and 64 B rows. Both policies see the oldest
ready TRAIN packet through the same [stream](../src/app/coupled_attribution.py).
A correct wait consumes a packet only after a fresh proof. An incorrect wait
leaves it pending. A decision at local tick 0 precedes any labels. The next
16 ticks each bring one label packet and allow at most one update. Each
one-packet fit window instead has two ticks. Replay consent is off. No drain,
publication or evaluation feedback follows. Completion of a window can leave
unapplied packets. The separate outer clock orders fit returns, selection,
freeze and final scoring.

## Reading the ledger

Only after all 16 held-out application windows finish does the script construct
their clean scoring examples. Detached source and terminal snapshots predict
16 A and 16 B labels per arm and cell. The learned policy and selected period
each have 128 examples per task across cells. Positive `learned_minus_reference`
favors the learned policy under the [declared utility](controller-outer-objective.md).
Compare the individual counts, pending work and cell differences alongside
the aggregate. This is one synthetic family with shared geometry. Timing alone
cannot establish a transferable advantage.

The aggregate pools task counts, sums active application and readout seconds,
takes the maximum sampled absolute process RSS and sums observed violations.
A contract breach aborts scoring. Application includes controller selection
at each tick, binding checks, acknowledgement proofs and receipt capture.
Fit and tuning costs stay in their own windows. The overall clock also covers
source construction, two initial context predictions and outer orchestration.
These are process-level measurements with shared allocation history. They do
not estimate isolated model memory, equal compute or amortized deployment cost.

Across the 24 windows there are 324 packet arrivals, 348 opportunities, at
most 322 wakes (2,576 rows), 324 ready predictions and up to 324 verification
predictions. Initial context reads cost 16 rows and outcome reads 1,536 rows.
The script checks a cooperative 120-second budget and a 256 MiB sampled RSS
ceiling. The JSON file limit is 2 MiB. A caught study error retains available
work under `status=incomplete` and omits paired scores. A process or output
failure can prevent a complete receipt. Check the exit status and preserve
all failures.
