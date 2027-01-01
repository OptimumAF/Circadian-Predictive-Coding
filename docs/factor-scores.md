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

## Published means and sample deviations
