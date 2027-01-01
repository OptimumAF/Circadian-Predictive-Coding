# Read the P6.3 training work report

Use `work.pdf` to locate a method and `work.json` to trace what it actually
did. The **108 cells** each represent one method on one development seed.
Count each family's grid once. The repeat checks for identical
result bytes on the same seeds. See the [evidence guide](factor-work-evidence.md)
for the original reports, inactive controls, rejections and earlier failures.

| PDF page | SVG | Key under `families` | Cells | Decisions |
| ---: | --- | --- | ---: | ---: |
| 1 | `01.svg` | `schedule` | 33 | 216 policy decisions |
| 2 | `02.svg` | `combined` | 51 | 648 arm decisions |
| 3 | `03.svg` | `parent` | 24 | 216 arm decisions |

## Locate the inputs

For an authorized local export, use the repository root and an existing
Python environment with ReportLab. Point `$runs` at the physical directory
holding the following folders and their `-repeat` siblings. In each folder,
append `.request.json`, `.result.json` and `.audit.json` to the listed stem.
Only the directory name takes the repeat suffix.

| Directory | File stem |
| --- | --- |
| `p63-schedule-factor-preflight` | `schedule-factor-preflight` |
| `p63-combined-factor-preflight` | `combined-factor-preflight` |
| `p63-parent-factor-preflight` | `parent-factor-preflight` |

Use stable, absolute physical D: paths. Choose an absent `$new` under an
existing parent outside the runs tree. Keep full paths within 4,096
characters. Avoid `..`, aliases, junctions and links. Every input must be a
regular file with one hard link. Give the writer exclusive use of the new
directory and prevent concurrent changes to the sources.

```powershell
python -m scripts.export_factor_work --runs-dir "$runs" --output-dir "$new"
```

The exporter uses only these 18 files from the
[publication register](published-experiment-register.md). It checks them
by byte count and SHA-256 before decoding any of them and again after writing
the five derivatives. Each pass covers 16,444,347 bytes. The largest file
is 4,635,365 bytes. The exporter verifies each request, manifest, audit
and result together and writes `manifest.json` only after the second pass.

## Verify the six exported files

Preserve any failure message and partial output. Require a successful exit
before readback. The six files together must fit within 32 MiB.

1. Check `manifest.json` for schema `p63-factor-work-export-v1`, three pages
   and the Python and ReportLab versions used for rendering. Match `inputs`
   to the 18 registered identities. Check `outputs` against the byte counts
   and SHA-256 digests of the five files on disk.
2. In `work.json`, compare `pins` with the same input identities. For each
   family, match `original` and `repeat` to their own request and audit hashes.
   Each `result_sha256` must match its own result pin. The original and repeat
   results must be byte-identical.
   These hashes refer to whole source files. Reserializing the nested
   `result` can change the bytes.
3. Compare each PDF page with its SVG and the corresponding `rows`, using
   the seed and arm keys. Trace decisions, rejected work and model facts
   to the complete `result`. Read `scope` for the limits.
   The worker summaries omit launch commands and process IDs.

## Read the columns at the right scope

- **Wake**, **Applied** and **Rejected** count optimizer updates. Include rejected
  replay when reconciling executed work. A rollback restores model state.
- **Attempts**, **Accepted** and **Rollbacks** describe the arm's own sleep.
  **Commits** can refer to a shared controller. On page 1 one schedule can
  feed three methods. On page 2 `neutral_full_replay` follows the full model's
  commits. Count a shared decision once and check each consumer's replay.
- **Guard calls** gives the inner check count. **Guard rows** gives the examples
  evaluated on pages 2 and 3. Page 1 reports checks alone. Idle
  opportunities involved no attempt.
- **Width** and **Parameters** show final then peak capacity. Read the small
  marker on its fixed 0–60 parameter scale. A rejected proposal can raise
  the peak. Page 3 separates guarded attempts with zero additions from
  proposed and applied splits.
- Labeled-array bytes cover retained rows. Parameters, metadata and temporary
  copies fall outside that count.

Check each worker's `work` against its executed counts. Plans and ceilings
are separate. **Elapsed** covers the audited launch and result handling.
For resident memory, `process_rss` gives `start_bytes`, `peak_bytes`,
`sample_count` and `interval_seconds`. The 5 ms sampling can miss brief peaks.
The 120 s and 256 MiB limits applied to each historical worker. Per-arm time
and memory remain unknown.

These historical checks cover training decisions and work only. Workers
left outer-selection, independent confirmation and final roles sealed. The
export supplies no task scores, uncertainty estimates, efficiency ranking or
release approval.

## Verified local export

The [bounded preflight export](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/1030#issuecomment-8280388818)
at `489e25cd` produced six files totaling 4,421,140 bytes in
`artifacts/output/pdf/p63-factor-work-1030/` with Python 3.12.16 and
ReportLab 4.4.10. The manifest SHA-256 is
`3cb1dab6c9c839c333ef21faf846f5e148b232c53766bcf51898c32c477769f0`.

A separate readback recovered each original result digest by serializing
its full nested object as sorted, two-space indented ASCII-escaped JSON
with one final LF. It matched all 18 identities and six worker summaries
to the [audit receipt](p63-audit-links.md), counted 1,080 decisions and
checked all 108 rows in both vector formats. All three pages were visually
inspected. Combined workers each executed 1,530 updates, including 26
rejected replay updates. Parent workers each paid for nine guarded events
that requested no growth.
