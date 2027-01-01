# Historical Circadian policy trials: accuracy and speed

Four saved criteria point to four different trials. Trial **5** led test
accuracy, **3** led the balanced score, **16** led training throughput and
**15** led inference throughput. Compare trials 5 and 16 to see training
time and test accuracy side by side. The report declares hard difficulty,
2,500 training samples, 700 test samples and CUDA.

## How to read the table

The 18 rows follow the original trial order. Both **place** columns give
one-based positions in the corresponding saved top-ten list. `outside ten`
means the list omitted the trial. The table leaves its exact place unassigned.
Trials 6 and 10 have identical test accuracy. Distinct list positions can
coexist with a tie. The original tie rule remains unknown.

Test accuracy is a fraction. The table preserves the reported balanced
score. Its original calculation remains unverified. **Train (s)** is recorded
training time. **Train/s** and **Infer/s** are samples per second. The
winner tags copy the four saved selections. A dash means no winner tag.
The 20 list entries and four winner records repeat existing trials.

Trial 1's `{}` means the saved overrides were empty. Its effective defaults
remain unknown. The [original b18 guide](legacy-policy-sweep-figures.md)
lists every saved override and report field, including lower scores,
latency and trial 3's contraction from 384 to 376 hidden units.

## What remains unknown

The historical protocol used test labels for stopping, sleep rollback checks
and selection. Treat these comparisons as exploratory. The
[provenance review](historical-benchmark-provenance.md) records 14 declared
epochs versus 20 in the associated script. The current script writes a
separate validation-ranked report. The historical file omits seed IDs
and counts. One report per configuration leaves independent repeats and
per-seed uncertainty unknown.

The exact build, GPU model, peak memory, energy units and complete failure
history remain unknown. All saved rollback counters read zero. Failed or
unreported attempts could still be missing. This file has no matched
backpropagation or ordinary predictive coding control. Comparisons with
other benchmark families cannot establish a baseline advantage here.

## Reproduce the Markdown

From the checkout root with the exact retained file in place, run

```powershell
python -I -B scripts/policy_trial_table.py
```

On success the command prints only the table to standard output and leaves
the checkout untouched. Before parsing, it checks the original 53,335 bytes
of `benchmark_circadian_policy_sweep_results.json` against the SHA-256
published in the b18 guide. The 51,985-byte Git blob fails that check. On
refusal the command exits with a nonzero status. Preserve the diagnostic
and the exact file bytes, including line endings.

## Saved trials in original order

