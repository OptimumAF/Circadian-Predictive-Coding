# Which historical CIFAR-100 inputs are missing?

Two [inventory gaps](presentation-evidence-routes.md) concern three distinct
publications. The repository records when a claim appeared. An example
command alone cannot identify the code, data, seeds or environment of a
run. The [historical benchmark guide](historical-benchmark-provenance.md)
describes the use of test labels in model decisions and unmatched baselines.

| Publication | What the repository establishes | What remains missing |
| --- | --- | --- |
| [Multi-seed subset](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/7289dbb83ec13e3caacdfe3f2cbb36172887e498/README.md#L68-L74) | The February 27 table names a summary CSV. It reports lower mean accuracy for Circadian than for both baselines. | Original summary and paired observations, actual seeds, environment and execution identity. The means cannot supply paired uncertainty. |
| [Full data, 48 epochs](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/7289dbb83ec13e3caacdfe3f2cbb36172887e498/README.md#L76-L82) | The same revision added a separate single-seed table with inference samples per second. The [earlier command](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/6ecfcffba19dbf3129f675cbfe41571cc7360f89/README.md#L93-L99) set both subset sizes to zero. | No original result path, environment or execution record connects that command to the table. |
| [Master subset, 12 epochs](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/77c0d07c08d4fe88b801d6340f6211c0ce3b52d8/README.md#L99-L113) | The February 28 entry links its own record with 20,000 training rows, 5,000 test rows and inference p95 latency. | This record cannot establish either earlier run. Latency and throughput are different measurements. |

## Recovering the multi-seed inputs

The [example prefix](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/6ecfcffba19dbf3129f675cbfe41571cc7360f89/README.md#L87-L90)
and [original writer](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/6ecfcffba19dbf3129f675cbfe41571cc7360f89/scripts/run_multiseed_resnet_benchmark.py#L311-L351)
give three names to look for in the original working directory.

- `benchmark_multiseed_cifar100.json`
- `benchmark_multiseed_cifar100_per_seed.csv`
- `benchmark_multiseed_cifar100_summary.csv`

The [ignore rules](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/6ecfcffba19dbf3129f675cbfe41571cc7360f89/.gitignore#L8-L11)
covered all three names from the first commit. The chart generator allowed a
[different input](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/7289dbb83ec13e3caacdfe3f2cbb36172887e498/scripts/generate_readme_figures.py#L44-L53)
while printing a [fixed source label](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/7289dbb83ec13e3caacdfe3f2cbb36172887e498/scripts/generate_readme_figures.py#L155).
The label cannot authenticate the file. The dashboard repeats the same evidence.

## Search limits

The [January 1 investigation](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/1091)
covered paths in a non-shallow local repository with 903 refs and 1,236
reachable commits. Case-insensitive history searches for names containing
`cifar`, `multiseed`, `benchmark` or `48*epoch` found no matching original
under those three names. Exact-name metadata checks at the primary root,
the project output root and its `artifacts` and `artifacts/runs` directories
also found none. Other working directories, private archives, other clones
and unreachable objects remain outside this check.

Keep both gaps open. If originals surface, preserve their identities and
establish the publication link before reading results. Compare the recorded
configuration, per-seed rows and summary together. For the full-data table,
require the matching run record and environment separately. A new run cannot
recover the historical provenance.
