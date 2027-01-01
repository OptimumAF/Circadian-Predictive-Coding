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

## Gating and replay by seed and arm
