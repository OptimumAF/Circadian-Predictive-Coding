# Verify the historical P6.10a resource inventory

Use page 1 to check the four process observations. On pages 2–4 a single
context covers every arm in one family on one seed. Follow the printed row
ranges into `resources.json` for all 560 arms. The
[reading guide](resources-reading.md) explains costs, omissions and scope.

## Locate both accepted copies

For an authorized export, use the checkout root and a Python environment
with ReportLab. Set `$runs` to the physical directory containing these two
relative paths from the [published inventory](p610-resource-inventory.md).

```text
p610-resource-inventory/resource-inventory.result.json
p610-resource-inventory-repeat/resource-inventory.result.json
```

Each file must be **15,490,091 bytes** with SHA-256
`46b923ad046a2c980f60a6d2d6fc16f9415c7cfe1787893c2078c2263091821f`.
Keep both original bundles private. Use the seven exported files for public
readback.

Set `$new` to a fresh path under an existing parent outside the runs tree.
On Windows, use absolute paths on physical drive D. Keep the trees separate
and stable throughout.
Avoid `..`, junctions, symbolic links and hard-linked inputs. Keep the
full manifest path within 4,096 characters.

```powershell
python -m scripts.export_resources --runs-dir "$runs" --output-dir "$new"
```

The exporter checks both whole files before decoding and again after writing
six derivatives. Each pass covers **30,980,182 bytes**. It writes
`manifest.json` last. Require a successful exit before readback. On refusal
preserve errors and partial files. Each export needs a fresh directory.

## Check all seven files

The 32 MiB total limit includes the manifest. Check `manifest.json` for
schema `p610-resources-export-v1`, `page_count` of 4 and the actual Python and
ReportLab versions. Match `inputs` and the `pins` in `resources.json` to both
paths and identities above. Verify each entry in `outputs` against its
file's byte count and SHA-256.

Check every page of `resources.pdf` and its SVG against `resources.json`.
Verify label visibility and each printed value. Array indices start at zero.
Both ends of each range are inclusive.

| PDF page | SVG | Numerical records |
| --- | --- | --- |
| 1 | `01.svg` | `run_resources` 0–3, coverage and totals |
| 2 | `02.svg` | `contexts` and `work.by_seed` 0–19 |
| 3 | `03.svg` | `contexts` and `work.by_seed` 20–39 |
| 4 | `04.svg` | `contexts` and `work.by_seed` 40–59 |

### Trace a process row

Match `kind` and `repeat` in order. Train original and repeat precede scored
original and repeat. Read elapsed seconds from `wall_time.value` and
`worker_time.value`.
In `sampled_RSS.value`, verify `start_bytes`, `peak_bytes`, `sample_count` and
`interval_seconds`. Under `observed_optimizer_updates` check `attempted_updates`,
`executed_updates` and the three `by_model_kind` counters. Keep `audit_identity`
with its segment. These clocks cover the historical processes. The later
inventory publication and graphics export have separate costs.

Inspect just the public fields under `run_resources`. Each row retains
`kind`, `repeat`, `audit_identity`, `scope`, `wall_time`, `worker_time`,
`sampled_RSS` and `observed_optimizer_updates`. Check that process IDs,
audit paths, commands and host metadata are absent.

### Trace an arm through its context

1. For index `i`, match `contexts[i]` to `work.by_seed[i]` by family and seed.
   Match the printed **First** and **Last** indices to the block in `rows`.
   Check its arm count against `cells` and each arm's `context_index` against
   `i`. Preserve the order within that family.
2. Compare **Wake**, **Applied**, **Rejected** and **Executed** to the context's
   `work.by_seed` counters. Trace each arm's contribution through
   `fields.executed_optimizer_updates.value`. The 15,210 recorded updates in
   `work.totals` include 13,440 wake, 1,724 applied replay and 46 rejected
   replay executions. Check 770 guarded attempts, 1,540 prediction calls and
   28,320 examples separately.
3. Check **Readings**, **Selected** and **Unique** against supply observations,
   selected presentations and distinct examples. Count each context once.
   Check the 7,680 shared FIFO and 38,400 owned array bytes before copies.
   Keep `complete_context_identity` and `json_pointer` with the context.
   These links refer to the upstream cost inspection. The exporter reads
   the pointers as text.
4. Follow `fields.parameter_history.value` through each recorded stage.
   Check the stage, width, parameter count, status, reason and source pointer
   even at a temporary peak before rollback. Keep each field's unit, scope
   and `source_pointers` beside its value. Compare every context's peak with
   `maximum_transient_width`, including proposed growth.

## Check numerical completeness

Match `coverage.status_counts` to **12,880 fields** across 560 arms. The
publication lists 1,940 measured, 8,960 derived and 1,980 unmeasured fields.
Check the 1,680 checkpoint capacities and 25,400 named history points. Use
`measurement_gaps` for missing observations. Per-arm timing and RSS remain
null even when whole-process observations exist.

Check `scope.source_branch_sha256` for `rows`, `contexts`, `coverage`, `work`,
`measurement_gaps` and `field_contract`. Hash each branch value alone. Sort
object keys, preserve array order and use finite numbers and ASCII escapes.
Encode the JSON with `,` and `:` separators, no spaces around them and no
trailing newline. Exclude the outer key. Match the checksums for all six
branches and verify `scope.input_identities` separately from the two file
pins. The inventory preserves the original P6.10b pending labels. The
[later acceptance audit](p610-original-acceptance-audit.md) records the
subsequent outcome and cost work.

## Verified export

The January 1, 2027 readback at `239fe29d` matched the six projected
branches, all 60 family and seed contexts, the four process records and
1,200 table entries in each format. The seven files total 11,090,751 bytes.
The reader checked all four PDF pages against their SVG and JSON data.

- `resources.pdf` SHA-256 `4fa7185c0f0cc0fd77fc85940e8eff3134304112c04fa6b8313264d561aa6f40`
- `manifest.json` SHA-256 `dc2edc7b246ff1937fb5fc080f0c3a91757e08bb12feae84ba9bc74edd962853`

The rasterizer reported missing Symbol and ArialUnicode display fonts.
All four previews showed the expected labels and figures. Use the original
PDF or SVG at higher zoom to read individual values.
