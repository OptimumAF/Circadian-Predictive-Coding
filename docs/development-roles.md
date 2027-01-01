# Trace a development arm to its saved setting and role declarations

Find a **family and seed** in the index below. Both ends of **Cells** count.
In `roles.csv` choose the arm in that range and verify all three labels.
The 168 addresses cover the six fixed pilots in their original order.
Keep family and seed together. The index has 18 groups but just 15 distinct
source seeds. Gating and replay share seeds 41, 43 and 59. Repeating the
saved computation adds no independent observation.
Use the [ledger view](development-ledger-view.md) for the measurements.
The public lookup carries addresses without score values, settings, role
digests, participant identifiers or private paths.

## Follow one address

Cell numbers and all array positions start at zero. Add two to `cell_index`
for the original CSV line, allowing for the header. After sorting use the
saved index. Cell 0 belongs to gating seed 41. Replay also uses seed 41
but starts at cell 9. Cell 33 starts sleep. Each address needs a root.

1. **Ledger.** Match `/cells/0` by family, seed, arm and `result_pointer`.
   Use `setting_pointer` directly from the full findings root. For cell 0
   it ends in `/families/0/development_manifest_json`. The target is JSON
   stored as a string. The decoded settings must match the manifest in
   both saved requests for that family. Each bundle's file declarations must
   agree with the corresponding family and attempt in `original_scope`.
2. **Attempt.** Start at `/original_inputs/development_bundles`. Pick
   `original_bundle` and `repeat_bundle` separately. For gating these are
   positions 0 and 1, for replay 2 and 3 and for sleep 4 and 5. Each bundle
   has its own `parts/request` and `parts/result`. Exclude the separate
   preflight list from the numbering.
3. **Result.** Resolve `result_pointer`, `role_counts_pointer` and
   `role_hashes_pointer` relative to **each** selected result. For cell 0
   the score address is `/seed_results/0/methods/0/development`. Its sibling
   `method` identifies the arm. The two role addresses point into that
   same seed row. Cell 33 instead points at `/scored_seeds/0/arms/0`, where
   `name` identifies the arm. Its role declarations sit under
   `/train_facts/seed_results/0`.

Array positions select rows. Seed numbers label those rows. The first seed
in a family has position zero even when its numeric label is 41 or 67.
The [stored projection](../src/app/continual_findings_development.py) uses
the first result layout for gating and replay and the second for sleep,
schedule, combined and parent. Each arm must match the family order and
its saved score fields on both attempts. An address for the correct seed
alone cannot establish the arm.

## Interpret a match

The six declarations cover **training, inner guard and outer selection**
for tasks A and B. Each seed declares 72, 24 and 24 rows for A and 36, 12
and 12 for B in that order. Sibling arms share a seed's role declarations.
The lookup checks the stored counts and identities on both attempts. It stops
at those declarations. It opens no source rows or reserved roles.
Use the complete retained inspections as the pointer roots. The smaller
`ledger.json` leaves out the original bundle bodies.

For example, the [gating pilot](p63-gating-pilot-results.md) reports the
same final mean for neutral and gated arms on seed 41. Their starting A
scores differed. Keep both rows. Gating omits the retention ratio in nine
cells. Sleep seed 67's `pc_12` has an explicit null because its initial A
accuracy was zero. Missing and undefined values are separate cases.
The [reading guide](development-ledger-reading.md) traces all 174 paired
differences. Twelve projected gating and replay contrasts use both source
arms. When a pair pointer is null, trace its left and right cells separately.

These pilots used outer selection. `final_mean_task_accuracy` averages the
two tasks after B. The six fixed pilots retained all arms. The
[replay preview](p63-replay-factor-pilot-results.md) preceded source and
adapter pinning. The later runs kept the original numeric defaults. Keep
earlier unsuccessful campaigns in scope when describing search history.
These addresses confer no new training, scoring, confirmation or release
authority.

## Preserve the historical attempts

The [development derivation](p612-development-findings.md) first failed
a fixture that assumed permanent pins for new presentation sources before
the snapshot existed. Its correction checked drift after capture. Type
checks also found seven fixture errors corrected with annotations. Nine
initial snapshots and both failure receipts remain. The original criteria,
runtime and inputs stayed fixed.

The [later synthesis](p612-complete-findings.md) separately failed after
17.221 seconds. A fixture expected `elapsed_seconds` where the partial
timeout audit recorded `derivative_validation_elapsed_seconds`. Keep the
failed directory, earlier timeout record and unknown terminal counters
separate from the accepted ledger. Matching addresses cannot recover
missing resource observations or resolve the original hypotheses.

## Export a local copy

For authorized use set `$runs` to the physical directory containing
the two inputs below. Each must match **43,831,409 bytes** and
SHA-256 `1e58fc0d835af4b01558524eb6fcdf6c713a5ed830fbbcedef3bda8937172f87`.

- `p612-development-findings.result.json`
- `p612-development-findings-repeat.result.json`

Choose a fresh `$new` under an existing parent outside the runs tree.
Use absolute disjoint physical paths, on D: on Windows. Keep both trees
stable. Avoid `..`, links and junctions. From the physical checkout root
under the project resource procedure, the entry point is

```powershell
python -B -m scripts.export_development_roles --runs-dir "$runs" --output-dir "$new"
```

The exporter checks both complete files before decoding one ledger and
again after writing the two UTF-8 LF tables. It follows no external files
named in the ledger. The original validators and data readers stay idle.
Require exit zero and the final `manifest.json`.
Check schema `p612-development-roles-v1`, the Python version, both `inputs`
and both `outputs` by filename, `bytes` and `sha256`. Verify all 168 rows
and the 18 closed ranges in order before publication.

| File | Maximum size | Check |
| --- | ---: | --- |
| `roles.csv` | 128 KiB | Ten columns and one line per arm within each family and seed |
| `index.md` | 16 KiB | Six families with three seed ranges each |
| `manifest.json` | 16 KiB | Completion record written last |

An ordinary refusal exits 2. Preserve the error and any partial files.
Leave an occupied destination intact. Each attempt needs a fresh directory.

## Verified export

At `d5aecbcc` both full ledgers matched their pins before projection and
again before completion. The January 1, 2027 readback resolved all 168 cells
in each of the two saved attempts, including the role counts, role hashes
and exact settings. The table below covers all 18 groups. Only addresses
and group labels are public here. Each repeat checks the same source.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `roles.csv` | 36,234 | `784f4e6db15c5cbb9ffb1d3e2854ee5c621aaf437c69e6bb480cd7244ad84214` |
| `index.md` | 1,704 | `eb4e6039d9231223c231de55908369434bb15dc6c0acec984b50d50e025f20f4` |
| `manifest.json` | 564 | `3c6debd66d2861a07e58ae1afa50c9188b8185c53b8d66ad822e3d245d8d56ba` |

## Verified development role index

### Development role addresses

Choose a family and seed, then find the arm in `roles.csv`. Cell and
bundle positions start at zero. Each cell range includes both ends.
Bundle positions refer to `/original_inputs/development_bundles` in the
ledger. Follow `setting_pointer` from the ledger root to the stored
manifest string. Read the other pointers relative to `parts.result`
inside each bundle. For both tasks the six declarations cover
training, the inner guard and outer selection.

The fixed pilots used 15 source seeds across 18 family and seed
combinations. Gating and replay share three seeds. A repeat checks
agreement on the same inputs and adds no independent observations.

The scores describe outer selection. Confirmation and final-test roles
stay separate. Preserve ties and losses. Gating's retention ratio is
absent. Sleep seed 67 has a `null` ratio for `pc_12` because its first
A score was zero. These pointers expose no examples or role identifiers.

| Family | Seed | Cells | Original bundle | Repeat bundle |
| --- | ---: | ---: | ---: | ---: |
| gating | 41 | 0–2 | 0 | 1 |
| gating | 43 | 3–5 | 0 | 1 |
| gating | 59 | 6–8 | 0 | 1 |
| replay | 41 | 9–16 | 2 | 3 |
| replay | 43 | 17–24 | 2 | 3 |
| replay | 59 | 25–32 | 2 | 3 |
| sleep | 67 | 33–41 | 4 | 5 |
| sleep | 71 | 42–50 | 4 | 5 |
| sleep | 73 | 51–59 | 4 | 5 |
| schedule | 79 | 60–70 | 6 | 7 |
| schedule | 83 | 71–81 | 6 | 7 |
| schedule | 89 | 82–92 | 6 | 7 |
| combined | 263 | 93–109 | 8 | 9 |
| combined | 269 | 110–126 | 8 | 9 |
| combined | 271 | 127–143 | 8 | 9 |
| parent | 347 | 144–151 | 10 | 11 |
| parent | 349 | 152–159 | 10 | 11 |
| parent | 353 | 160–167 | 10 | 11 |
