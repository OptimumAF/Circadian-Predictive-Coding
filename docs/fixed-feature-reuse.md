# Fixed-view feature reuse on CPU

Use this fixture to check the work saved by sharing a frozen image projection
across three consumers. Each consumer reads train, guard and validation in that
order. The first arm calls the matched-head materializer every time. The second
builds one in-memory bank per role on the first pass, then serves all three
passes from verified copies. Both arms consume identical ordered features and
labels or stop on the first disagreement.

The fixture has one process, one PyTorch CPU math thread, zero loader workers
and no external inputs. Seed 745 initializes a frozen, evaluation-mode flatten
and linear projection from 192 to four values. For role index `i` starting at
zero, one batch of eight RGB images uses `(arange(1536) + 37*i) % 256` reshaped
to 8 × 3 × 8 × 8 and divided by 255 in float32. Labels use
`(arange(8) + i) % 4`. The loader seeds are 101, 102 and 103. A CPU RNG scope
restores the caller's state, including on failure.

## Run from a checkout

Use the optional native PyTorch dependency. Before measuring, record the revision,
output path, time and storage limits, invocation count and failure policy. This
example expects a fresh file in a writable output directory. On Avery's Windows
host, invoke the Python process under the shared DevGuard admission command with
temporary files on D: and the declared timeout.

```powershell
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
python -B -m scripts.profile_fixed_feature_reuse --stages --output D:/Dev/_Temp/fixed-view.json
```

The CLI creates its receipt exclusively and limits JSON to 64 KiB. Check exit
code zero and `status` equal to `complete`. A caught failure returns exit code
one and records the bounded reason, completed work and available partial stages.
An abrupt process exit may leave an empty file. Retain the original attempt.

## Read the receipt

- `identities` bind the versioned fixture, role, preprocessing, augmentation
  policy, seed, registered parameters and buffers, and ordered image and label
  content. Each materialization checks its input identity before and after
  extraction. A changed view stops the procedure. Only fixed tuples of detached,
  finite CPU tensors with augmentation disabled are eligible. The caller owns
  the architecture and preprocessing contract. This key only applies inside
  this process with this fixed model.
- `outputs` hold the first ordered feature and label digest per role. Every
  consumption verifies that digest and original label order. Each cache read
  clones tensors and checks the copy against the digest recorded at insertion.
  Three roles with three consumers give nine successful reads per arm and
  nine versus three materializations. Each forward returns eight rows of four
  float32 features and eight int64 labels. The reuse bank retains 576 bytes of
  tensor payload, excluding temporary copies, metadata and allocator overhead.
- Arm `elapsed_ns` includes checks and bookkeeping. `identity_ns` covers view
  checks, `materialize_ns` covers the seeded extraction call, `read_ns` covers
  consumer copies where applicable and output validation and hashing, and
  `verify_ns` covers cache insertion and reference comparison. Fixture setup,
  initial identities, process startup and JSON output are outside both arms.
  `--stages` adds [nested per-role observations](matched-feature-timing.md)
  within each materialization. Adding nested totals to the outer times would
  count the same work twice.

The fixed order includes first-call effects in recomputation and instrumentation
costs in both arms. Report the observed costs even if reuse takes longer. This
tiny projection cannot predict a speedup for ResNet, online augmentation or
other hardware. The [saved V-JEPA 2 check](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/544)
measured a separate persistent report reader with pinned clips and encoder
provenance. This fixture exercises only same-process reuse of fixed views.

## Observed costs for three fixed views

The single [CPU observation](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/745#issuecomment-8276803180)
returned identical ordered features and labels for all nine reads in each arm.
Reuse cut the number of forward passes from nine to three and retained **576
bytes** of tensors. That is three sets of 128 feature bytes and 64 label bytes.

| Cost in milliseconds | Recompute | Reuse |
| --- | ---: | ---: |
| Whole arm | 9.2921 | 2.3718 |
| Check input and model identity | 2.2914 | 1.2344 |
| Materialize features | 5.8870 | 0.1558 |
| Read and check outputs | 0.8606 | 0.6499 |
| Insert and compare | 0.0058 | 0.2379 |

The whole arm includes loop and observation overhead. The following intervals
are nested inside materialization. The role interval includes the stages below
it. Adding them to the first table would double-count work.

| Inclusive milliseconds summed across calls | Recompute | Reuse |
| --- | ---: | ---: |
| Role | 5.7123 | 0.1113 |
| Create iterator | 0.0063 | 0.0014 |
| Load and detect exhaustion | 0.0084 | 0.0023 |
| Transfer | 0.0152 | 0.0045 |
| Forward | 5.5194 | 0.0638 |
| Return to CPU | 0.0356 | 0.0083 |

**The first forward took 5.3349 ms.** Recompute always ran first without
warmup. That call alone accounts for most of the elapsed difference. Reuse
spent more time checking identities than extracting features. The work counts
and retained bytes are the useful comparison here. A speed estimate would
need repeated, order-balanced measurements on the intended workload.

The run used Windows, Python 3.14 and Torch 2.14.0+cpu with one reported
thread at [the frozen revision](https://github.com/OptimumAF/Circadian-Predictive-Coding/tree/f616961edc71bc4e05b329a1e4ddd80c4d46fb82).
The 18,750-byte JSON has SHA-256
`8fe34725fea1c2dae63ef93c788746a95a75c7163a7873b65193f53e5f4172da`.
All twelve extractions used one eight-row batch, a single forward and one
end-of-iterator observation. The stage records have zero timing errors.
This observation leaves online augmentation and benchmark defaults unchanged.

## Check the protocol

```powershell
python -m pytest -q tests/test_fixed_feature_identity.py tests/test_profile_fixed_feature_reuse.py
```

The protocol tests script the materializer and clocks. They exercise the order,
cost accounting, refusal paths, RNG restoration and receipt handling without
consuming a measurement.
