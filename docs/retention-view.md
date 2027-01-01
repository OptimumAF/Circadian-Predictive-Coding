# Inspect the historical P6.10b1 retention ledger

Find a family and seed in `retention.pdf`, then follow the printed range
into `retention.json` to see each arm. Compare snapshots separately. The
[reading guide](retention-reading.md) explains ownership, the four storage
states and the limits of these observations.

## Locate both accepted copies

For an authorized export, use the checkout root and an existing Python
environment with ReportLab. Set `$runs` to the physical directory containing
the two relative paths in the [accepted ledger](p610-retention-costs.md).

```text
p610-retention-costs/retention-costs.result.json
p610-retention-costs-repeat/retention-costs.result.json
```

Each file must be **17,804,510 bytes** with SHA-256
`3338c308a36425a82716e831bd276c46f6d2a2936d27afaec4930c239d04b970`.
Keep both original bundles private. A clean checkout lacks these files.

Set `$new` to an unused leaf under an existing parent outside the runs tree.
On Windows, use absolute paths on physical drive D. Keep the two trees
disjoint and stable. Avoid `..`, junctions, symbolic links and hard-linked
inputs. Keep the full manifest path within 4,096 characters.

```powershell
python -m scripts.export_retention --runs-dir "$runs" --output-dir "$new"
```

The exporter checks both complete files before decoding the common result.
After writing six derivatives, it checks both inputs again. Each pass covers
**35,609,020 bytes**. It writes `manifest.json` last. Require a successful
exit before using the files. Preserve errors and partial files on refusal.
Each export requires a fresh destination.

## Check all seven derivatives

The 32 MiB combined limit includes the manifest. In `manifest.json`, check
`schema` against `p610-retention-export-v1`, `page_count` against 4 and the
recorded Python and ReportLab versions against the rendering environment.
Match `inputs` and the `pins` in `retention.json` to the two paths and identities
above. Compare each entry in `outputs` to the byte count and SHA-256 of its file.

Check every page of `retention.pdf` against its SVG and the numerical JSON.
Read all integers exactly and check for clipped labels. Context and arm
indices start at zero. Include both ends of each range.

| PDF page | SVG | Records |
| --- | --- | --- |
| 1 | `01.svg` | `coverage`, four storage states and `stage_totals` |
| 2 | `02.svg` | `contexts` 0–19, gating and replay |
| 3 | `03.svg` | `contexts` 20–39, sleep and schedule |
| 4 | `04.svg` | `contexts` 40–59, combined and parent |

## Follow one printed row

For context index `i`, read `contexts[i]`. Use its **First** and **Last**
columns to locate the inclusive block in `rows`. Verify the family and seed
throughout that range. Each arm retains its name in `arm` and points back
with `context_index=i`. A seed alone can match more than one family.

Choose the same stage in the context's `stages` and the arm's `checkpoints`.
For example, page 2 starts with `contexts[0]`. Its **After A** group comes
from `contexts[0].stages.after_a`. Read `rows[0].checkpoints.after_a` for the
first arm. Match `initial`, `after_a` and `after_b` to the three column groups.

| Column | Stage field | Unit |
| --- | --- | --- |
| Owned | `owned_array_bytes` | Bytes owned by all arms in this context |
| FIFO | `shared_fifo_array_bytes` | Bytes in one shared queue |
| Total | `owned_plus_shared_array_bytes_before_copies` | Array bytes before copies |
| Rows | `shared_fifo_example_count` | Examples in the shared queue |

Read the arm's `owned_array_bytes` with `retention_status` and
`retention_view_null`. Preserve the distinction between `not_applicable`,
`disabled`, `configured_empty` and `retained`. The first three can show zero
owned bytes. Count the shared queue once per context at each stage.

## Reconcile coverage and source identities

In `coverage`, verify 560 arm cells, 1,680 checkpoints, 60 contexts and 180
context-stage records. Check `owned_array_pairs` for the published count of
3,200 input and target pairs. Match `retention_status_counts` to page 1. Read
`stage_totals` separately. After A and after B each record 38,400 owned bytes,
7,680 shared bytes and 46,080 bytes before copies. The initial shared zero
comes from the protocol's empty starting queue.

Match `scope.original_resource_inventory_identity` to the
[accepted P6.10a file identity](p610-resource-inventory.md). Keep
`scope.original_training_result_identity` separate. Both preserve `byte_count`
and `sha256`. In an existing public P6.10a view from #1040, both inventory
`pins` must match the inventory identity. File pins use `bytes` for size.
`scope.source_map_sha256` identifies the original source map. Only the two
ledger files above supply the export.

Check `original_inventory_field.status`, `original_inventory_field.value`
and `original_inventory_gap` on each arm. Compare earlier known values only
to `checkpoints.after_b.owned_array_bytes`. If the accepted P6.10a public
view is already available, join on family, seed and arm. Match the old status
and value to `fields.owned_replay_array_bytes` in that view.
Match the 300 true gap flags to `coverage.projection_gaps_resolved`. Keep the
original nulls alongside the later byte counts.
The [later audit](p610-original-acceptance-audit.md) records subsequent
acceptance separately from the preserved historical flags.

Check the six root keys in `retention.json`. Expect `pins`, `scope`,
`coverage`, `stage_totals`, `rows` and `contexts`. Inspect nested keys for
disclosure. Keep sample IDs, fingerprints, role and training metadata,
original paths, examples and raw checkpoints private. Process RSS, per-arm
timings and copy costs remain unknown in this view.

## Verified export

The January 1, 2027 export at `ece64744` checked all 1,680 checkpoints
against their saved statuses. The independent readback matched 560 arms
to the [earlier inventory](resources-view.md), including its 300 missing
ownership fields. All 180 group snapshots and displayed table entries
agreed in the PDF and SVGs. The seven files total 564,374 bytes.

- `retention.pdf` SHA-256 `b34f6a6bbaf3b8096e350fdd8fd5276c9d3cb174568aea884fa8464b4a41137e`
- `manifest.json` SHA-256 `0511fec411f26522bc6e509fe975c65865c0e37e5e4dcfac2abe32d6e76477d0`

The rasterizer warned about Symbol and ArialUnicode display fonts.
All four previews retained the expected figures and labels.
