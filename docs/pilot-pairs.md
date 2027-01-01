# Compare the two early P6.3 pilots

Read one seed at a time. The nine gating rows and 24 replay rows cover the
same three development seeds, 41, 43 and 59. Selection used 24 outer rows
for A and 12 for B. A replay feasibility call exposed scores before the
source and adapter hashes were fixed. The two published replay attempts used
the frozen configuration. Confirmation seeds and final roles stayed sealed.

## Export both pairs

For an authorized export, set `$runs` to the absolute physical parent of
`p63-gating-pilot`, `p63-replay-factor-pilot` and their two `-repeat` siblings.
Each has its own request, result and audit. Use a fresh destination `$new`
under an existing parent. Keep the two local trees disjoint and stable.
Use physical D: paths on Windows. Avoid links, junctions, hard-linked files
and `..` components. From the checkout root use

```powershell
python -B -m scripts.export_pilot_pairs --runs-dir "$runs" --output-dir "$new"
```

The exporter checks the [registered identities](p63-saved-identities.md)
of all twelve files before decoding and again before completion, up to
128 KiB per file and 256 KiB per pass. It checks each [audit link](p63-audit-links.md)
and requires matching result bytes within each family. Repeats check
reproducibility and add no independent seeds. Ordinary refusals exit 2.
Preserve any partial files and use a different destination next time.

After a successful exit, check `manifest.json` (written last, at most 8 KiB).
Verify schema `p63-pilot-pairs-v1`, Python version and every `inputs` and
`outputs` entry by byte count and SHA-256. Both `pilots.json` and `pilots.md`
use UTF-8 with LF endings and each fits within 128 KiB.

In `pilots.json`, check `schema_id` against `p63-pilot-pairs-v1` and compare
`pins` with the manifest inputs. Read `families` →
`gating` or `replay` → `rows`. Each family has one score table and two worker
records, `original` and `repeat`. Keep the original exposure limits in `scope`.
The requests preserve partial software declarations. The complete historical
environment remains unknown.

## Compare like rows

Match `seed` and `method` across the outcome, work and capacity tables.
Read A after A first. Final mean weights A after B and B after B equally.
Forgetting is A after A minus A after B. Replay retention divides A after B
by A after A. The tables display the saved fractions. The earlier companion
tables round them.

- [Gating](p63-gating-pilot-companion.md) reduced the initial A score on
  every seed. All three methods tied on both endpoints after B. More
  negative forgetting here reflects a weaker start. Ordinary PC has no
  recorded plasticity minimum. Read `unknown` separately from neutral's one.
- [Replay](p63-replay-pilot-companion.md) raised the final mean for PC and
  its matched neutral control on 41 and 43. Both tied their off arms on 59.
  Backprop tied twice and lost on 59. Compare on and off at width eight.
  The wider controls used 49 parameters versus 33 and changed compute.

Each arm paid for 24 wake updates and 1,296 row presentations. Replay added
12 single-row updates per enabled arm. At epochs 4, 8 and 12 of each task,
each enabled arm used the same two newest retained rows.
The two neutral replay arms each attempted six sleep events, even with
replay off.
Worker plans cover an entire attempt. Gating counts wake updates and replay
counts optimizer updates. Elapsed time includes audit work. Peak RSS,
per-arm timing and event durations remain unknown.

In the [six-pilot ledger](development-ledger-view.md), match the same cells
before reading the twelve projected differences. The pilot scores establish
no mechanism-specific advantage or confirmatory ranking.

## Verified export

On January 1, 2027 the export at `d9ee4426` checked all twelve originals
and repeats (190,946 bytes per pass). A separate comparison found all
33 score rows, four worker records and twelve file identities matched
the checked development ledger. The three tables per pilot reproduce
99 rows of outcomes, work and capacity from the public JSON. Each gated
minimum also matched the original display at six decimal places.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `pilots.json` | 19,412 | `fe2eba3266d6a8fab541d16b376e5997c128aacbb3fcc1cb131bf831a82748ad` |
| `pilots.md` | 9,112 | `1b8db185b135ef6d695911ec164cb6d07e1b134fe981fe06db55faab7ebfff52` |
| `manifest.json` | 2,209 | `ce5cef164249679795582fa6edd2671bf8e4da408d0318894a56dcb32dc49d2c` |

The [original route inventory](presentation-evidence-routes.md) and two
transcriptions predate this direct comparison. The replay preview and
missing measurements still limit interpretation.

## Gating and replay by seed and arm

Historical development scores use outer selection. Final roles stayed sealed.
A feasibility check exposed replay scores before source and adapter hashes
were frozen. Repeats checked agreement on the same seeds.

### Gating outcomes

| Seed | Method | A after A | A after B | B after B | Final mean | Forgetting | Minimum plasticity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 41 | `ordinary_pc` | 0.8333333333333334 | 0.9166666666666666 | 0.8333333333333334 | 0.875 | -0.08333333333333326 | unknown |
| 41 | `neutral_circadian` | 0.8333333333333334 | 0.9166666666666666 | 0.8333333333333334 | 0.875 | -0.08333333333333326 | 1.0 |
| 41 | `chemical_gating` | 0.75 | 0.9166666666666666 | 0.8333333333333334 | 0.875 | -0.16666666666666663 | 0.7677571613655031 |
| 43 | `ordinary_pc` | 0.75 | 0.7916666666666666 | 1.0 | 0.8958333333333333 | -0.04166666666666663 | unknown |
| 43 | `neutral_circadian` | 0.75 | 0.7916666666666666 | 1.0 | 0.8958333333333333 | -0.04166666666666663 | 1.0 |
| 43 | `chemical_gating` | 0.7083333333333334 | 0.7916666666666666 | 1.0 | 0.8958333333333333 | -0.08333333333333326 | 0.8093480106611802 |
| 59 | `ordinary_pc` | 0.9166666666666666 | 0.9166666666666666 | 0.8333333333333334 | 0.875 | 0.0 | unknown |
| 59 | `neutral_circadian` | 0.9166666666666666 | 0.9166666666666666 | 0.8333333333333334 | 0.875 | 0.0 | 1.0 |
| 59 | `chemical_gating` | 0.875 | 0.9166666666666666 | 0.8333333333333334 | 0.875 | -0.04166666666666663 | 0.7429546757474885 |

### Gating work

| Seed | Method | Wake updates | Wake rows | Latent iterations | Example iterations | Sleep attempts | Replay updates |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 41 | `ordinary_pc` | 24 | 1296 | 48 | 2592 | 0 | 0 |
| 41 | `neutral_circadian` | 24 | 1296 | 48 | 2592 | 0 | 0 |
| 41 | `chemical_gating` | 24 | 1296 | 48 | 2592 | 0 | 0 |
| 43 | `ordinary_pc` | 24 | 1296 | 48 | 2592 | 0 | 0 |
| 43 | `neutral_circadian` | 24 | 1296 | 48 | 2592 | 0 | 0 |
| 43 | `chemical_gating` | 24 | 1296 | 48 | 2592 | 0 | 0 |
| 59 | `ordinary_pc` | 24 | 1296 | 48 | 2592 | 0 | 0 |
| 59 | `neutral_circadian` | 24 | 1296 | 48 | 2592 | 0 | 0 |
| 59 | `chemical_gating` | 24 | 1296 | 48 | 2592 | 0 | 0 |

### Gating capacity

| Seed | Method | Width at start | Width at end | Parameters at start | Parameters at end |
| --- | --- | ---: | ---: | ---: | ---: |
| 41 | `ordinary_pc` | 8 | 8 | 33 | 33 |
| 41 | `neutral_circadian` | 8 | 8 | 33 | 33 |
| 41 | `chemical_gating` | 8 | 8 | 33 | 33 |
| 43 | `ordinary_pc` | 8 | 8 | 33 | 33 |
| 43 | `neutral_circadian` | 8 | 8 | 33 | 33 |
| 43 | `chemical_gating` | 8 | 8 | 33 | 33 |
| 59 | `ordinary_pc` | 8 | 8 | 33 | 33 |
| 59 | `neutral_circadian` | 8 | 8 | 33 | 33 |
| 59 | `chemical_gating` | 8 | 8 | 33 | 33 |

### Replay outcomes

| Seed | Method | A after A | A after B | B after B | Final mean | Forgetting | Retention |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 41 | `backprop_off` | 0.9583333333333334 | 0.9583333333333334 | 0.8333333333333334 | 0.8958333333333334 | 0.0 | 1.0 |
| 41 | `backprop_on` | 0.9583333333333334 | 0.9583333333333334 | 0.8333333333333334 | 0.8958333333333334 | 0.0 | 1.0 |
| 41 | `pc_off` | 0.8333333333333334 | 0.9166666666666666 | 0.8333333333333334 | 0.875 | -0.08333333333333326 | 1.0999999999999999 |
| 41 | `pc_on` | 0.9583333333333334 | 0.9583333333333334 | 0.8333333333333334 | 0.8958333333333334 | 0.0 | 1.0 |
| 41 | `circadian_off` | 0.8333333333333334 | 0.9166666666666666 | 0.8333333333333334 | 0.875 | -0.08333333333333326 | 1.0999999999999999 |
| 41 | `circadian_on` | 0.9583333333333334 | 0.9583333333333334 | 0.8333333333333334 | 0.8958333333333334 | 0.0 | 1.0 |
| 41 | `backprop_width12_off` | 0.9583333333333334 | 0.9583333333333334 | 0.8333333333333334 | 0.8958333333333334 | 0.0 | 1.0 |
| 41 | `pc_width12_off` | 0.9583333333333334 | 0.9583333333333334 | 0.6666666666666666 | 0.8125 | 0.0 | 1.0 |
| 43 | `backprop_off` | 1.0 | 0.9583333333333334 | 1.0 | 0.9791666666666667 | 0.04166666666666663 | 0.9583333333333334 |
| 43 | `backprop_on` | 1.0 | 0.9583333333333334 | 1.0 | 0.9791666666666667 | 0.04166666666666663 | 0.9583333333333334 |
| 43 | `pc_off` | 0.75 | 0.7916666666666666 | 1.0 | 0.8958333333333333 | -0.04166666666666663 | 1.0555555555555556 |
| 43 | `pc_on` | 0.75 | 0.8333333333333334 | 1.0 | 0.9166666666666667 | -0.08333333333333337 | 1.1111111111111112 |
| 43 | `circadian_off` | 0.75 | 0.7916666666666666 | 1.0 | 0.8958333333333333 | -0.04166666666666663 | 1.0555555555555556 |
| 43 | `circadian_on` | 0.75 | 0.8333333333333334 | 1.0 | 0.9166666666666667 | -0.08333333333333337 | 1.1111111111111112 |
| 43 | `backprop_width12_off` | 1.0 | 1.0 | 0.9166666666666666 | 0.9583333333333333 | 0.0 | 1.0 |
| 43 | `pc_width12_off` | 0.9583333333333334 | 0.9583333333333334 | 1.0 | 0.9791666666666667 | 0.0 | 1.0 |
| 59 | `backprop_off` | 0.9583333333333334 | 0.9583333333333334 | 0.8333333333333334 | 0.8958333333333334 | 0.0 | 1.0 |
| 59 | `backprop_on` | 0.9583333333333334 | 0.9583333333333334 | 0.75 | 0.8541666666666667 | 0.0 | 1.0 |
| 59 | `pc_off` | 0.9166666666666666 | 0.9166666666666666 | 0.8333333333333334 | 0.875 | 0.0 | 1.0 |
| 59 | `pc_on` | 0.9166666666666666 | 0.9166666666666666 | 0.8333333333333334 | 0.875 | 0.0 | 1.0 |
| 59 | `circadian_off` | 0.9166666666666666 | 0.9166666666666666 | 0.8333333333333334 | 0.875 | 0.0 | 1.0 |
| 59 | `circadian_on` | 0.9166666666666666 | 0.9166666666666666 | 0.8333333333333334 | 0.875 | 0.0 | 1.0 |
| 59 | `backprop_width12_off` | 1.0 | 1.0 | 0.6666666666666666 | 0.8333333333333333 | 0.0 | 1.0 |
| 59 | `pc_width12_off` | 1.0 | 1.0 | 0.6666666666666666 | 0.8333333333333333 | 0.0 | 1.0 |

### Replay work

| Seed | Method | Wake updates | Wake rows | Wake loops | Wake example iterations | Replay updates | Replay rows | Replay loops | Sleep attempts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 41 | `backprop_off` | 24 | 1296 | 0 | 0 | 0 | 0 | 0 | 0 |
| 41 | `backprop_on` | 24 | 1296 | 0 | 0 | 12 | 12 | 0 | 0 |
| 41 | `pc_off` | 24 | 1296 | 48 | 2592 | 0 | 0 | 0 | 0 |
| 41 | `pc_on` | 24 | 1296 | 48 | 2592 | 12 | 12 | 24 | 0 |
| 41 | `circadian_off` | 24 | 1296 | 48 | 2592 | 0 | 0 | 0 | 6 |
| 41 | `circadian_on` | 24 | 1296 | 48 | 2592 | 12 | 12 | 24 | 6 |
| 41 | `backprop_width12_off` | 24 | 1296 | 0 | 0 | 0 | 0 | 0 | 0 |
| 41 | `pc_width12_off` | 24 | 1296 | 48 | 2592 | 0 | 0 | 0 | 0 |
| 43 | `backprop_off` | 24 | 1296 | 0 | 0 | 0 | 0 | 0 | 0 |
| 43 | `backprop_on` | 24 | 1296 | 0 | 0 | 12 | 12 | 0 | 0 |
| 43 | `pc_off` | 24 | 1296 | 48 | 2592 | 0 | 0 | 0 | 0 |
| 43 | `pc_on` | 24 | 1296 | 48 | 2592 | 12 | 12 | 24 | 0 |
| 43 | `circadian_off` | 24 | 1296 | 48 | 2592 | 0 | 0 | 0 | 6 |
| 43 | `circadian_on` | 24 | 1296 | 48 | 2592 | 12 | 12 | 24 | 6 |
| 43 | `backprop_width12_off` | 24 | 1296 | 0 | 0 | 0 | 0 | 0 | 0 |
| 43 | `pc_width12_off` | 24 | 1296 | 48 | 2592 | 0 | 0 | 0 | 0 |
| 59 | `backprop_off` | 24 | 1296 | 0 | 0 | 0 | 0 | 0 | 0 |
| 59 | `backprop_on` | 24 | 1296 | 0 | 0 | 12 | 12 | 0 | 0 |
| 59 | `pc_off` | 24 | 1296 | 48 | 2592 | 0 | 0 | 0 | 0 |
| 59 | `pc_on` | 24 | 1296 | 48 | 2592 | 12 | 12 | 24 | 0 |
| 59 | `circadian_off` | 24 | 1296 | 48 | 2592 | 0 | 0 | 0 | 6 |
| 59 | `circadian_on` | 24 | 1296 | 48 | 2592 | 12 | 12 | 24 | 6 |
| 59 | `backprop_width12_off` | 24 | 1296 | 0 | 0 | 0 | 0 | 0 | 0 |
| 59 | `pc_width12_off` | 24 | 1296 | 48 | 2592 | 0 | 0 | 0 | 0 |

### Replay capacity

| Seed | Method | Width at start | Width at end | Parameters at start | Parameters at end |
| --- | --- | ---: | ---: | ---: | ---: |
| 41 | `backprop_off` | 8 | 8 | 33 | 33 |
| 41 | `backprop_on` | 8 | 8 | 33 | 33 |
| 41 | `pc_off` | 8 | 8 | 33 | 33 |
| 41 | `pc_on` | 8 | 8 | 33 | 33 |
| 41 | `circadian_off` | 8 | 8 | 33 | 33 |
| 41 | `circadian_on` | 8 | 8 | 33 | 33 |
| 41 | `backprop_width12_off` | 12 | 12 | 49 | 49 |
| 41 | `pc_width12_off` | 12 | 12 | 49 | 49 |
| 43 | `backprop_off` | 8 | 8 | 33 | 33 |
| 43 | `backprop_on` | 8 | 8 | 33 | 33 |
| 43 | `pc_off` | 8 | 8 | 33 | 33 |
| 43 | `pc_on` | 8 | 8 | 33 | 33 |
| 43 | `circadian_off` | 8 | 8 | 33 | 33 |
| 43 | `circadian_on` | 8 | 8 | 33 | 33 |
| 43 | `backprop_width12_off` | 12 | 12 | 49 | 49 |
| 43 | `pc_width12_off` | 12 | 12 | 49 | 49 |
| 59 | `backprop_off` | 8 | 8 | 33 | 33 |
| 59 | `backprop_on` | 8 | 8 | 33 | 33 |
| 59 | `pc_off` | 8 | 8 | 33 | 33 |
| 59 | `pc_on` | 8 | 8 | 33 | 33 |
| 59 | `circadian_off` | 8 | 8 | 33 | 33 |
| 59 | `circadian_on` | 8 | 8 | 33 | 33 |
| 59 | `backprop_width12_off` | 12 | 12 | 49 | 49 |
| 59 | `pc_width12_off` | 12 | 12 | 49 | 49 |

### Worker observations

| Family | Run | Seeds | Cells | Planned work | Elapsed (s) | Limit (s) | RSS (bytes) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gating | original | 3 | 9 | 216 wake updates | 0.3552953000180423 | 120 | unknown |
| Gating | repeat | 3 | 9 | 216 wake updates | 0.3485167999751866 | 120 | unknown |
| Replay | original | 3 | 24 | 684 optimizer updates | 0.5067582000046968 | 120 | unknown |
| Replay | repeat | 3 | 24 | 684 optimizer updates | 0.5030214000726119 | 120 | unknown |
