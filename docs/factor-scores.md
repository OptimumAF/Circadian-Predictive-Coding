# Trace a published P6.3 difference to its work

Each row pairs three development seeds. Repeats reproduced the same bytes.
Count outcomes once and charge both workers. Each pilot checked its training
facts and checkpoints before outer selection. Confirmation and final roles
stayed sealed.

## Export the saved tables

For an authorized export, point `$runs` at the parent of these folders and
their `-repeat` siblings. Each holds a request, result and audit. Use a fresh
`$new` under an existing parent. Use absolute local physical paths (D: on
Windows) on disjoint stable trees without links, junctions or `..`.

- `p63-schedule-factor-development`
- `p63-combined-factor-development`
- `p63-parent-factor-development`

From the checkout root use

```powershell
python -B -m scripts.export_factor_scores --runs-dir "$runs" --output-dir "$new"
```

Both passes check 18 files (5 MiB each, 18 MiB total per pass), before
parsing and at completion. Nine preflight identities come from the register
alone. Each linked result guide must match its pinned text within 128 KiB
with uniform LF or CRLF endings.

After success, verify `manifest.json` (16 KiB maximum, written last). Match
schema `p63-factor-scores-v1`, Python version, all 27 input identities and
three LF guide identities. Check output byte counts and SHA-256 digests for
`scores.json` (2 MiB maximum) and `spreads.md` (64 KiB maximum).
Ordinary refusals exit 2. Preserve partial files. Use fresh destinations.

## Follow one row

1. Under `families` in `scores.json`, pick `schedule`, `combined` or `parent`.
   Use **Row** as a zero-based index into that family's `spreads`. Guide
   line numbers start at one. Parent prints the primary and accuracy
   summaries on separate lines.
2. Follow `pair_indices` into that family's `pairs`. Read each as left minus
   right for one seed. Find both arms in `cells` and the corresponding
   `work` by seed and arm. Compare the 108 cells and 153 pairs with the
   [development ledger](development-ledger-view.md). The 51 published means
   and sample standard deviations preserve the guides' six decimal places.
   These supply no confidence intervals or independent confirmation.
3. Final mean gives A and B equal weight after B. Signed forgetting subtracts
   A after B from A after A. A lower value can reflect weaker initial A.
   Compare both A endpoints before drawing a retention conclusion.

## Where the comparison breaks down

- [Schedule](p63-schedule-factor-development-results.md) adaptive sleep never
  triggered. Adaptive tied no sleep and trailed periodic on final mean for
  PC and neutral on every seed. Backprop tied across schedules.
- [Combined](p63-combined-factor-development-results.md) full lost to backprop
  and wider PC on every seed. On 263 it retained more A than matched replay
  PC but lost enough B to finish lower.
- [Parent](p63-parent-factor-development-results.md) usage tied random on
  final mean throughout. All three growth methods trailed fixed-eight PC on
  353 despite extra width and guard work.

## Check what each comparison cost

The [preflight guide](factor-work-evidence.md) explains why equal wake
counts hide unequal work. Count rejected replay updates in the combined
family even after rollback. A shared decision can supply several arms.
The parent arms paid guard costs without replay. Read elapsed time and
sampled peak RSS under `original` and `repeat` separately. Sampling can miss
peaks. Per-arm time, peak memory and FLOPs remain unknown.

The [development log](development-log.md) retains the c6 import and fixture
failures and the contrast preview's encoding failure. The c8 adapter needed
a newline fix before launch. The earlier parent preview mismatch and failed
hash fixture belong to c9b. Both scored attempts per family finished.
The fixed cells leave earlier failed campaigns and release gates intact.

## Verified export

On January 1, 2027, the export at `7cf14f34` verified all 18 development
files twice (17,503,012 bytes per pass). The nine preflight references
came from the register. No preflight files were opened.

An independent readback matched 108 scored cells and 153 paired differences
to the development ledger. All 108 work records matched the earlier
training view. The six worker records matched the reported costs.
Each of the 51 rows below preserves the five published means and sample
standard deviations, including signs and six decimal places. The parent
rows join two separate tables. No statistics were recomputed.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `manifest.json` | 5,486 | `b72101fa5102d1a5089195079e8ad1f482725414886150b5205051dd2a0f8145` |
| `scores.json` | 138,792 | `9bf9bfd70e02797cc48877a7029b6d3d57006bd8f1569870581ea9a481911a6f` |
| `spreads.md` | 11,248 | `afccce66e996bad222edb893fcefad8ac9305507c2ea558d44c34231ae06ea79` |

## Published means and sample deviations

Each entry gives the published mean ± sample SD of left minus right,
paired within each of three development seeds. A after A records the
starting point for forgetting. Check both A scores before interpreting
a lower forgetting value as better retention.

In `scores.json`, open `families` and the lowercase section name.
Use Row in `spreads` and the three Pairs positions in `pairs`.
Both start at zero. Each pair subtracts the right arm from the left.
For each pair, match its seed and arm names to `cells` and `work`.
Read `original` and `repeat` for whole-worker costs. The repeats reuse
the same seeds. Different update counts and capacities affect cost.
Per-arm elapsed time and memory remain unknown.

Guide line counts from one in the named report. Parent lists primary
then accuracy lines. The tables preserve ties, losses and signed zeros.
The outer-selection results describe these pilots only. Confirmation
and final-test roles stayed sealed. Earlier failures remain separate.

### Schedule

Adaptive sleep never triggered. PC and neutral both scored lower on
final mean than their periodic controls, which paid for replay.

Source: `docs/p63-schedule-factor-development-results.md`

| Row | Guide line | Pairs | Left | Right | A after A | A after B | B after B | Final mean | Forgetting |
| ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 105 | 0, 9, 18 | `backprop_periodic` | `backprop_no_sleep` | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| 1 | 106 | 1, 10, 19 | `backprop_adaptive` | `backprop_no_sleep` | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| 2 | 107 | 2, 11, 20 | `backprop_adaptive` | `backprop_periodic` | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| 3 | 108 | 3, 12, 21 | `pc_periodic` | `pc_no_sleep` | 0.027778 ± 0.024056 | 0.069444 ± 0.120281 | 0.194444 ± 0.192450 | 0.131944 ± 0.156366 | -0.041667 ± 0.144338 |
| 4 | 109 | 4, 13, 22 | `pc_adaptive` | `pc_no_sleep` | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| 5 | 110 | 5, 14, 23 | `pc_adaptive` | `pc_periodic` | -0.027778 ± 0.024056 | -0.069444 ± 0.120281 | -0.194444 ± 0.192450 | -0.131944 ± 0.156366 | 0.041667 ± 0.144338 |
| 6 | 111 | 6, 15, 24 | `neutral_periodic` | `neutral_no_sleep` | 0.027778 ± 0.024056 | 0.069444 ± 0.120281 | 0.194444 ± 0.192450 | 0.131944 ± 0.156366 | -0.041667 ± 0.144338 |
| 7 | 112 | 7, 16, 25 | `neutral_adaptive` | `neutral_no_sleep` | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| 8 | 113 | 8, 17, 26 | `neutral_adaptive` | `neutral_periodic` | -0.027778 ± 0.024056 | -0.069444 ± 0.120281 | -0.194444 ± 0.192450 | -0.131944 ± 0.156366 | 0.041667 ± 0.144338 |

### Combined

The full model trailed replay-matched PC on average final accuracy.
Each worker paid for 26 rejected replay updates despite rollback.

Source: `docs/p63-combined-factor-development-results.md`

| Row | Guide line | Pairs | Left | Right | A after A | A after B | B after B | Final mean | Forgetting |
| ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 226 | 0, 22, 44 | `full` | `minus_replay` | +0.027778 ± 0.024056 | -0.055556 ± 0.096225 | -0.027778 ± 0.127294 | -0.041667 ± 0.110240 | +0.083333 ± 0.110240 |
| 1 | 227 | 1, 23, 45 | `full` | `minus_gating` | -0.013889 ± 0.024056 | +0.013889 ± 0.024056 | -0.027778 ± 0.048113 | -0.006944 ± 0.031823 | -0.027778 ± 0.024056 |
| 2 | 228 | 2, 24, 46 | `full` | `minus_structure` | +0.013889 ± 0.024056 | +0.013889 ± 0.024056 | -0.027778 ± 0.048113 | -0.006944 ± 0.031823 | +0.000000 ± 0.041667 |
| 3 | 229 | 3, 25, 47 | `full` | `minus_schedule` | +0.041667 ± 0.041667 | +0.083333 ± 0.072169 | +0.138889 ± 0.240563 | +0.111111 ± 0.141810 | -0.041667 ± 0.041667 |
| 4 | 230 | 4, 26, 48 | `full` | `minus_difficulty` | -0.013889 ± 0.024056 | +0.000000 ± 0.000000 | -0.055556 ± 0.048113 | -0.027778 ± 0.024056 | -0.013889 ± 0.024056 |
| 5 | 231 | 5, 27, 49 | `full` | `minus_homeostasis` | +0.000000 ± 0.000000 | +0.013889 ± 0.024056 | +0.000000 ± 0.000000 | +0.006944 ± 0.012028 | -0.013889 ± 0.024056 |
| 6 | 232 | 6, 28, 50 | `full` | `minus_reset` | +0.013889 ± 0.024056 | +0.013889 ± 0.024056 | +0.027778 ± 0.048113 | +0.020833 ± 0.020833 | -0.000000 ± 0.041667 |
| 7 | 233 | 7, 29, 51 | `full` | `backprop_off` | -0.361111 ± 0.251155 | -0.069444 ± 0.146329 | -0.111111 ± 0.096225 | -0.090278 ± 0.084197 | -0.291667 ± 0.363242 |
| 8 | 234 | 8, 30, 52 | `full` | `pc_off` | -0.013889 ± 0.024056 | +0.013889 ± 0.024056 | +0.000000 ± 0.000000 | +0.006944 ± 0.012028 | -0.027778 ± 0.024056 |
| 9 | 235 | 9, 31, 53 | `full` | `neutral_off` | -0.013889 ± 0.024056 | +0.013889 ± 0.024056 | +0.000000 ± 0.000000 | +0.006944 ± 0.012028 | -0.027778 ± 0.024056 |
| 10 | 236 | 10, 32, 54 | `full` | `backprop_full_replay` | -0.361111 ± 0.251155 | -0.069444 ± 0.146329 | -0.111111 ± 0.096225 | -0.090278 ± 0.084197 | -0.291667 ± 0.363242 |
| 11 | 237 | 11, 33, 55 | `full` | `pc_full_replay` | -0.013889 ± 0.024056 | +0.027778 ± 0.024056 | -0.055556 ± 0.096225 | -0.013889 ± 0.043368 | -0.041667 ± 0.000000 |
| 12 | 238 | 12, 34, 56 | `full` | `neutral_full_replay` | -0.013889 ± 0.024056 | +0.027778 ± 0.024056 | -0.055556 ± 0.096225 | -0.013889 ± 0.043368 | -0.041667 ± 0.000000 |
| 13 | 239 | 13, 35, 57 | `full` | `periodic_structure_only` | -0.041667 ± 0.000000 | +0.000000 ± 0.041667 | -0.083333 ± 0.083333 | -0.041667 ± 0.020833 | -0.041667 ± 0.041667 |
| 14 | 240 | 14, 36, 58 | `full` | `backprop_14_off` | -0.319444 ± 0.267879 | -0.041667 ± 0.110240 | -0.138889 ± 0.127294 | -0.090278 ± 0.084197 | -0.277778 ± 0.373454 |
| 15 | 241 | 15, 37, 59 | `full` | `pc_14_off` | -0.236111 ± 0.267879 | +0.027778 ± 0.096225 | -0.111111 ± 0.096225 | -0.041667 ± 0.000000 | -0.263889 ± 0.315495 |
| 16 | 242 | 16, 38, 60 | `backprop_full_replay` | `backprop_off` | +0.000000 ± 0.000000 | +0.000000 ± 0.000000 | +0.000000 ± 0.000000 | +0.000000 ± 0.000000 | +0.000000 ± 0.000000 |
| 17 | 243 | 17, 39, 61 | `pc_full_replay` | `pc_off` | +0.000000 ± 0.000000 | -0.013889 ± 0.024056 | +0.055556 ± 0.096225 | +0.020833 ± 0.036084 | +0.013889 ± 0.024056 |
| 18 | 244 | 18, 40, 62 | `neutral_full_replay` | `neutral_off` | +0.000000 ± 0.000000 | -0.013889 ± 0.024056 | +0.055556 ± 0.096225 | +0.020833 ± 0.036084 | +0.013889 ± 0.024056 |
| 19 | 245 | 19, 41, 63 | `backprop_14_off` | `backprop_off` | -0.041667 ± 0.072169 | -0.027778 ± 0.048113 | +0.027778 ± 0.048113 | +0.000000 ± 0.000000 | -0.013889 ± 0.024056 |
| 20 | 246 | 20, 42, 64 | `pc_14_off` | `pc_off` | +0.222222 ± 0.277430 | -0.013889 ± 0.086736 | +0.111111 ± 0.096225 | +0.048611 ± 0.012028 | +0.236111 ± 0.339355 |
| 21 | 247 | 21, 43, 65 | `periodic_structure_only` | `neutral_off` | +0.027778 ± 0.024056 | +0.013889 ± 0.048113 | +0.083333 ± 0.083333 | +0.048611 ± 0.024056 | +0.013889 ± 0.063647 |

### Parent

Usage and random growth tied on final mean on each seed. Counting
wake updates alone misses the extra guard work and changing widths.

Source: `docs/p63-parent-factor-development-results.md`

| Row | Guide line | Pairs | Left | Right | A after A | A after B | B after B | Final mean | Forgetting |
| ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 149, 172 | 0, 20, 40 | `usage_growth` | `scheduled_growth` | 0.027778 ± 0.048113 | -0.013889 ± 0.024056 | 0.000000 ± 0.000000 | -0.006944 ± 0.012028 | 0.041667 ± 0.072169 |
| 1 | 150, 173 | 1, 21, 41 | `usage_growth` | `random_growth` | 0.027778 ± 0.048113 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.027778 ± 0.048113 |
| 2 | 151, 174 | 2, 22, 42 | `scheduled_growth` | `random_growth` | 0.000000 ± 0.000000 | 0.013889 ± 0.024056 | 0.000000 ± 0.000000 | 0.006944 ± 0.012028 | -0.013889 ± 0.024056 |
| 3 | 152, 175 | 3, 23, 43 | `usage_growth` | `backprop_off` | 0.000000 ± 0.000000 | -0.013889 ± 0.024056 | -0.027778 ± 0.048113 | -0.020833 ± 0.036084 | 0.013889 ± 0.024056 |
| 4 | 153, 176 | 4, 24, 44 | `usage_growth` | `pc_off` | 0.027778 ± 0.048113 | -0.013889 ± 0.024056 | -0.027778 ± 0.048113 | -0.020833 ± 0.036084 | 0.041667 ± 0.072169 |
| 5 | 154, 177 | 5, 25, 45 | `usage_growth` | `neutral_off` | 0.027778 ± 0.048113 | -0.013889 ± 0.024056 | -0.027778 ± 0.048113 | -0.020833 ± 0.036084 | 0.041667 ± 0.072169 |
| 6 | 155, 178 | 6, 26, 46 | `usage_growth` | `backprop_13_off` | 0.000000 ± 0.000000 | -0.027778 ± 0.048113 | 0.000000 ± 0.166667 | -0.013889 ± 0.104859 | 0.027778 ± 0.048113 |
| 7 | 156, 179 | 7, 27, 47 | `usage_growth` | `pc_13_off` | 0.041667 ± 0.072169 | -0.027778 ± 0.048113 | 0.055556 ± 0.173472 | 0.013889 ± 0.104859 | 0.069444 ± 0.063647 |
| 8 | 157, 180 | 8, 28, 48 | `scheduled_growth` | `backprop_off` | -0.027778 ± 0.048113 | 0.000000 ± 0.000000 | -0.027778 ± 0.048113 | -0.013889 ± 0.024056 | -0.027778 ± 0.048113 |
| 9 | 158, 181 | 9, 29, 49 | `scheduled_growth` | `pc_off` | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | -0.027778 ± 0.048113 | -0.013889 ± 0.024056 | 0.000000 ± 0.000000 |
| 10 | 159, 182 | 10, 30, 50 | `scheduled_growth` | `neutral_off` | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | -0.027778 ± 0.048113 | -0.013889 ± 0.024056 | 0.000000 ± 0.000000 |
| 11 | 160, 183 | 11, 31, 51 | `scheduled_growth` | `backprop_13_off` | -0.027778 ± 0.048113 | -0.013889 ± 0.024056 | 0.000000 ± 0.166667 | -0.006944 ± 0.093943 | -0.013889 ± 0.024056 |
| 12 | 161, 184 | 12, 32, 52 | `scheduled_growth` | `pc_13_off` | 0.013889 ± 0.104859 | -0.013889 ± 0.024056 | 0.055556 ± 0.173472 | 0.020833 ± 0.095470 | 0.027778 ± 0.086736 |
| 13 | 162, 185 | 13, 33, 53 | `random_growth` | `backprop_off` | -0.027778 ± 0.048113 | -0.013889 ± 0.024056 | -0.027778 ± 0.048113 | -0.020833 ± 0.036084 | -0.013889 ± 0.024056 |
| 14 | 163, 186 | 14, 34, 54 | `random_growth` | `pc_off` | 0.000000 ± 0.000000 | -0.013889 ± 0.024056 | -0.027778 ± 0.048113 | -0.020833 ± 0.036084 | 0.013889 ± 0.024056 |
| 15 | 164, 187 | 15, 35, 55 | `random_growth` | `neutral_off` | 0.000000 ± 0.000000 | -0.013889 ± 0.024056 | -0.027778 ± 0.048113 | -0.020833 ± 0.036084 | 0.013889 ± 0.024056 |
| 16 | 165, 188 | 16, 36, 56 | `random_growth` | `backprop_13_off` | -0.027778 ± 0.048113 | -0.027778 ± 0.048113 | 0.000000 ± 0.166667 | -0.013889 ± 0.104859 | 0.000000 ± 0.000000 |
| 17 | 166, 189 | 17, 37, 57 | `random_growth` | `pc_13_off` | 0.013889 ± 0.104859 | -0.027778 ± 0.048113 | 0.055556 ± 0.173472 | 0.013889 ± 0.104859 | 0.041667 ± 0.072169 |
| 18 | 167, 190 | 18, 38, 58 | `backprop_13_off` | `backprop_off` | 0.000000 ± 0.000000 | 0.013889 ± 0.024056 | -0.027778 ± 0.127294 | -0.006944 ± 0.073164 | -0.013889 ± 0.024056 |
| 19 | 168, 191 | 19, 39, 59 | `pc_13_off` | `pc_off` | -0.013889 ± 0.104859 | 0.013889 ± 0.024056 | -0.083333 ± 0.144338 | -0.034722 ± 0.078874 | -0.027778 ± 0.086736 |
