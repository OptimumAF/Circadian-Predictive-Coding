# Read inference work in validation sweeps

Each stored forward timing belongs to a single validation run. In the
circadian policy sweep, read `trials[i].report`. In the Pareto tuning file,
read `<family>.trials[i].seed_reports[j]` in the order of `dataset.seeds`.
Keep the trial parameters and split hashes attached to each observation.
Both writers use only validation for inference scoring and selection.
Final-test confirmation stays pending.

| Field | Meaning |
| --- | --- |
| `inference_cached_batches` | Batches loaded once for reuse |
| `inference_warmup_batches` | Forward calls completed before measurement |
| `inference_measured_batches` | Timed forward calls that completed |
| `inference_batch_sizes` | Image count of every timed call in order |
| `inference_measured_samples` | Sum of those sizes, including repeated visits |
| `inference_seconds` | Sum of the timed forward intervals |
| `inference_latency_mean_ms`, `inference_latency_p50_ms`, `inference_latency_p95_ms` | Mean, median and 95th percentile over batch forwards, in milliseconds |
| `inference_samples_per_second` | Measured visits divided by timed seconds when positive |
| `inference_scope` | Boundaries used for each timed forward |

The loader cycles after it reaches the last cached batch. Warmups advance its
cursor. For example, one warmup over cached batches of eight and three images
leaves the smaller batch first. Four measured calls visit `[3, 8, 3, 8]`.
A scripted total of 0.020 seconds gives 22 / 0.020 = 1,100 samples per second.
Use the recorded visits for this calculation. Multiplying four by the configured
batch size would count ten extra visits.

Timed ResNet forwards require a CPU or CUDA device. `auto` selects CUDA when
available and CPU otherwise. Explicit indices such as `cuda:1` select the
device to synchronize. Unsupported backends such as MPS and XPU raise a
`ValueError` before timing. An asynchronous forward would otherwise risk
reporting only the time to submit work.

Image transfer finishes before the forward clock starts. CPU operations run
synchronously and CUDA uses an explicit device barrier at both boundaries.
Loading, transfer, warmup and scoring lie outside the measured forward interval.
These batch times describe model inference. For end-to-end request accounting,
see [serving a loaded CPU checkpoint](checkpoint-files.md#target-free-prediction-from-an-adapted-checkpoint).

The Pareto trial summary preserves its existing across-seed means and standard
deviations. Its mean samples per second averages individual seed rates. A
combined rate would instead divide total visits by total measured seconds.
Read medians and ordered sizes in each seed row. A mean of medians would lose
the distribution of individual batch times.

Old files can omit these fields. Reports lacking a measurement serialize it as
JSON `null`. A recorded zero is distinct from a missing value. The same
projection feeds the [multi-seed JSON and CSV rows](configured-resnet-multiseed.md#measured-work-per-seed).
The new fields do not participate in validation rankings.

To check the writers with scripted reports, run
`python -m pytest -q tests/test_phase6_sweep_output_smoke.py tests/test_tuning_selection.py`.
