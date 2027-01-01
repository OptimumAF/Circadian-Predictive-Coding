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

## One frozen comparison with eight shifts

The [prospective comparison](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/776#issuecomment-8276228576)
found a failure of the learned policy. In every cell it retained 16/16
correct on A and stayed at 8/16 on B. The validation-selected period 1
retained 16/16 on A and went from 8/16 to 16/16 on B. Both arms started
with the same counts. The learned policy made **zero updates**.

Each first held-out TRAIN packet contained one or two mistakes. The chooser waited,
so the oldest packet remained ineligible for a clean acknowledgement. All
128 label-bearing decisions across the eight windows still saw
`batch-0`. The stream kept arriving, but the controller never progressed
to the changed task. The retained score cannot demonstrate successful
adaptation to a return. The same queue rule allowed period 1 to process
all 128 packets. No arm had a drain or a second attempt.

### Selection and work

On each discarded one-packet trial, waiting scored slightly above waking.
For clean labels the two estimates were −0.075378 and −0.075487. For
mistakes they were −0.075507 and −0.075547. The fitted chooser therefore
waited in both contexts. Periods 1 and 2 scored 0.423798 and 0.423648 on
TRAIN and 0.423386 and 0.423264 on validation. The small margins include
host costs. A different host could change selection.

| Phase | Packets | Ticks | Updates | Verified waits | Pending | Active ms | Peak RSS in bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Discarded choices | 4 | 8 | 2 | 1 | 1 | 11.9325 | 40546304 |
| Period tuning | 64 | 68 | 48 | 0 | 16 | 113.9760 | 41078784 |
| Held-out periodic | 128 | 136 | 128 | 0 | 0 | 238.5408 | 42725376 |
| Held-out learned | 128 | 136 | 0 | 0 | 128 | 513.0753 | 42725376 |

All 24 windows completed. The 324 packets contained 2,592 TRAIN rows.
There were 348 decision opportunities, 178 updates on 1,424 rows, one
verified wait and 145 pending packets. Initial context predictions used
2 calls on 16 rows, ready reads 324 on 2,592, proof 1 on 8 and endpoint
scoring 48 on 1,536. All charged operations returned. No replay or
violations were recorded. The full study clock read 897.3405 ms and
the overall sampled peak was 42,729,472 bytes.

### Paired outcomes

Each pair lists learned first and periodic second. The difference uses
unrounded learned utility minus periodic utility. Each cell has the
same A and B counts given above.

| Returns | Drift | Flips | Active ms | Peak RSS in bytes | Utility | Difference |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | abrupt | 1 | 62.1832 / 30.5617 | 42717184 / 42725376 | -0.0800851 / 0.4201631 | -0.5002483 |
| 1 | abrupt | 2 | 63.6154 / 30.2629 | 42725376 / 42725376 | -0.0801123 / 0.4201656 | -0.5002779 |
| 1 | gradual | 1 | 65.0438 / 29.3968 | 42725376 / 42725376 | -0.0801242 / 0.4201728 | -0.5002971 |
| 1 | gradual | 2 | 64.0034 / 29.3730 | 42725376 / 42725376 | -0.0801156 / 0.4201730 | -0.5002886 |
| 2 | abrupt | 1 | 64.4823 / 30.0029 | 42725376 / 42725376 | -0.0801196 / 0.4201678 | -0.5002873 |
| 2 | abrupt | 2 | 61.6601 / 28.7752 | 42725376 / 42725376 | -0.0800960 / 0.4201780 | -0.5002740 |
| 2 | gradual | 1 | 62.9367 / 29.6072 | 42708992 / 42725376 | -0.0800762 / 0.4201711 | -0.5002472 |
| 2 | gradual | 2 | 69.1504 / 30.5611 | 42725376 / 42725376 | -0.0801585 / 0.4201631 | -0.5003216 |

Pooled across cells, A stayed at 128/128 for both. B stayed at 64/128
for learned and rose from 64/128 to 128/128 for periodic. Each paid
0.0795822 for peak memory. Time penalties were 0.0042756 and 0.0019878.
Pooled utilities were −0.0838578 and 0.4184299, a **−0.5022878**
difference. The task outcome alone accounts for −0.5. The pooled formula
sums active seconds, so averaging the cell differences would be incorrect.

[Source at execution](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/514da56a/scripts/run_controller_shift.py)
ran once on Windows with Python 3.11.0, NumPy 2.4.6 and one math thread.
The wrapper returned zero. The retained 340,839-byte receipt has SHA-256
`c9db5b765a3c83dc02d9af6113f4d541e3fa4daec13ca9551867405d486ad7f8`.
Readback reconciled schedules, paired packet and endpoint identities,
policy choices, clocks, charges and the objective. It did not regenerate
predictions. These eight schedules share a single synthetic geometry and
source. They provide no independent seed replication or deployment result.
