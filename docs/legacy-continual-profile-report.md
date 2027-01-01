# Historical continual shift under two training conditions

Both summaries from 2026-02-28 describe training on a base distribution in phase A
and a shifted distribution in phase B. Read each column as a separate tuned
profile. The [corrected repeats](p62-corrected-profile-results.md) used a
different evaluation protocol. The earlier animation used a different setup.

## Outcomes by method

In the strength case, the Circadian model scored higher than Backprop on
the balanced measure but lower on B post. In the hardest case, it had
a higher B post score and lower retention than predictive coding.

A pre and A post describe the base task before and after phase B. B post
refers to the shifted task after phase B. The summaries leave the meaning
of `+/-` and the retention and balanced formulas unspecified. These rounded
values cannot establish statistical significance or a general ranking.

| Measure | Method | Strength case | Hardest case |
| --- | --- | ---: | ---: |
| A pre | Backprop | 0.975+/-0.012 | 0.973+/-0.007 |
| A pre | Predictive coding | 0.970+/-0.016 | 0.975+/-0.009 |
| A pre | Circadian predictive coding | 0.975+/-0.015 | 0.975+/-0.008 |
| A post | Backprop | 0.960+/-0.022 | 0.699+/-0.156 |
| A post | Predictive coding | 0.967+/-0.016 | 0.793+/-0.162 |
| A post | Circadian predictive coding | 0.968+/-0.009 | 0.784+/-0.164 |
| B post | Backprop | 0.933+/-0.026 | 0.808+/-0.035 |
| B post | Predictive coding | 0.927+/-0.024 | 0.823+/-0.046 |
| B post | Circadian predictive coding | 0.930+/-0.023 | 0.841+/-0.026 |
| retention | Backprop | 0.985+/-0.026 | 0.718+/-0.158 |
| retention | Predictive coding | 0.997+/-0.020 | 0.815+/-0.170 |
| retention | Circadian predictive coding | 0.993+/-0.008 | 0.804+/-0.167 |
| balanced | Backprop | 0.946+/-0.016 | 0.753+/-0.089 |
| balanced | Predictive coding | 0.947+/-0.008 | 0.808+/-0.063 |
| balanced | Circadian predictive coding | 0.949+/-0.010 | 0.812+/-0.073 |

## Recorded setup

| Field | Strength case | Hardest case |
| --- | --- | --- |
| Declared seeds | [3, 7, 11, 19, 23, 31, 37] | [3, 7, 11, 19, 23, 31, 37] |
| Phase B rotation | 40.0 deg | 68.0 deg |
| Phase B translation | (0.90, -0.70) | (1.60, -1.30) |
| Phase B training fraction | 0.14 | 0.05 |
| `hidden_dim` | Unrecorded | 24 |
| `hidden_dims` | Unrecorded | [24, 24, 24] |
| `phaseA_epochs` | Unrecorded | 120 |
| `phaseB_epochs` | Unrecorded | 180 |
| `phaseA_noise` | Unrecorded | 0.80 |
| `phaseB_noise` | Unrecorded | 1.45 |

The reports omit translation units and the precise setup per method. Declared
seeds do not establish independence or confirm that every attempt ran.

## Circadian sleep and capacity

Only the Circadian reports include these fields. Backprop and predictive
coding leave them unrecorded. Fractional entries retain their saved precision.
The summaries give no aggregation rule for them.

| Field | Strength case | Hardest case |
| --- | ---: | ---: |
| `sleep_events` | 5.00 | 24.43 |
| `splits` | 5.00 | 48.57 |
| `prunes` | 0.00 | 0.00 |
| `hidden_end` | 17.00 | 72.57 |

Neither summary reports elapsed time, computation, peak memory, the full
environment or an attempt and failure history. The recorded sleep and
capacity values alone cannot establish the cost of training or serving.
Per-seed outcomes, comparable baseline capacities and isolation of test
labels during tuning remain unverified.

## Rebuild the report

This report copies saved measurements without rerunning training.
The [strength guide](legacy-continual-strength-figures.md) and
[hardest guide](legacy-continual-hardest-figures.md) document the saved
values and earlier figure checks. Each source below uses its original CRLF
byte count and SHA-256. The offline renderer verifies both files before
parsing them. From the repository root, choose an unused output path.

```powershell
python -B tools/render_legacy_continual_profiles.py --output D:\Dev\_Temp\shift-profiles.md
```

- [benchmark_continual_shift_strength_case_2026-02-28.txt](benchmarks/benchmark_continual_shift_strength_case_2026-02-28.txt) (735 bytes) `d2411f42266801d22f87ef4442b064c4f0f814460bd98c28091640acd886cdd4`
- [benchmark_continual_shift_hardest_case_2026-02-28.txt](benchmarks/benchmark_continual_shift_hardest_case_2026-02-28.txt) (861 bytes) `6f167aedc3ebbb3762612a127a8ec0341a715c37fbce2a2602fd8f02cda29f1a`
