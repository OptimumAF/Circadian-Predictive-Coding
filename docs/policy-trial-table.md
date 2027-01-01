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

| Trial | Accuracy place | Balanced place | Test accuracy | Balanced score | Train (s) | Train/s | Infer/s | Winner |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 `{}` | 3 | outside ten | 0.9257142857142857 | 0.672552895682281 | 14.187422999999999 | 2466.9737414610113 | 4700.463986383332 | - |
| 2 | 4 | 6 | 0.9242857142857143 | 0.7990721597670916 | 12.8411927 | 2725.6035181218017 | 4665.091413826128 | - |
| 3 | 2 | 1 | 0.9285714285714286 | 0.8571817530350816 | 12.73554 | 2748.2148381615543 | 4653.523766098669 | balanced |
| 4 | 9 | outside ten | 0.9214285714285714 | 0.6604825543124745 | 12.793956799999997 | 2735.6665765824696 | 4102.790541503814 | - |
| 5 | 1 | 2 | 0.93 | 0.8479944302951853 | 12.841629100000006 | 2725.5108933180436 | 4594.409448414438 | accuracy |
| 6 | 8 | 5 | 0.9228571428571428 | 0.808669938923929 | 12.644095500000006 | 2768.0904498071836 | 4669.294104283795 | - |
| 7 | outside ten | outside ten | 0.8828571428571429 | 0.391730773523999 | 12.464085400000002 | 2808.0680512667213 | 4679.6192091021785 | - |
| 8 | outside ten | outside ten | 0.8971428571428571 | 0.5413280928205907 | 12.512849799999998 | 2797.124600664511 | 4669.773217594994 | - |
| 9 | 10 | 8 | 0.9185714285714286 | 0.7879888019621064 | 12.47657740000001 | 2805.2565120944123 | 4695.295335128544 | - |
| 10 | 5 | 3 | 0.9228571428571428 | 0.8204176586959586 | 12.534704200000007 | 2792.247781962017 | 4658.291837803813 | - |
| 11 | outside ten | outside ten | 0.8842857142857142 | 0.4029522435927521 | 12.499911199999985 | 2800.0198913413114 | 4680.024323532911 | - |
| 12 | outside ten | outside ten | 0.8985714285714286 | 0.5345218909250448 | 12.614413500000012 | 2774.6038291831774 | 4621.998745012595 | - |
| 13 | outside ten | outside ten | 0.8757142857142857 | 0.2880448602111425 | 12.63044050000002 | 2771.0830829692713 | 4662.808871881596 | - |
| 14 | 6 | 10 | 0.9228571428571428 | 0.773734354185277 | 12.554005199999978 | 2787.9548751501284 | 4437.987581594987 | - |
| 15 | outside ten | 9 | 0.9128571428571428 | 0.7748243358380938 | 12.33291220000001 | 2837.9347418041275 | 4850.372532536333 | inference |
| 16 | outside ten | 7 | 0.9171428571428571 | 0.7956615123008814 | 12.070061299999992 | 2899.73672296097 | 4540.2096131303215 | training |
| 17 | 7 | 4 | 0.9228571428571428 | 0.820059726445397 | 12.641111899999999 | 2768.7437843185303 | 4724.178419296039 | - |
| 18 | outside ten | outside ten | 0.89 | 0.49546563272237587 | 12.45785699999999 | 2809.471966165612 | 4799.1150690062495 | - |
