# Look up confirmation work by arm and seed

Use the table below to find any of the 560 historical confirmation cells.
Pick a **family and arm** together. Find the seed label in that row's
**Seeds in order** list. Its position starts at zero, so the first seed
uses **First cell** and the next adds one **Stride**. Each stride takes
you to the same arm in the next seed group.

```text
cell_index = first cell + seed position × stride
CSV line = cell_index + 2
```

Line 1 of `costs.csv` holds the header. Check the family, seed and arm on
the selected line. After sorting, search by `cell_index` directly. The
zero-based `context_index` identifies one of 60 family/seed groups shared
by sibling arms. Ten seed positions per arm preserve within-arm variation.
A repeated publication adds no independent seed.

## Why a rollback still costs work

Read the four update columns together. Each row counts wake updates plus
applied replay updates plus replay updates executed before rejection.
Their sum is `executed_optimizer_updates`. **Rejected replay seeds** lists
each seed with positive `rejected_executed_replay_updates` once. Look up
the row for the exact number. `none` indicates zero rejected updates across
the ten positions. A rejected transaction can span several updates.

Compare `width_initial`, `width_after_a` and `width_after_b` with the
corresponding `parameters_*` columns. These are actual checkpoint sizes.
The parameter columns count trainable scalars. Keep the three snapshots
separate when comparing arms.
A temporary split followed by pruning or restoration can fall between
checkpoints. See the [resource inventory](resources-reading.md) for recorded
peaks, shared storage, guards and whole-process observations. In
[`resources.json`](resources-view.md), match the same family, seed and arm
in `rows`. Check rejected executions in `fields.rejected_replay_updates.value`
and the three checkpoint sizes at positions 0–2 in
`fields.parameter_history.value`. Equal update counts can conceal different widths and
inference work. Per-arm duration, peak RSS and FLOPs remain unknown.

## Export the index

From the checkout, point `$runs` at the directory directly containing
`p611-confirmation-report-cost-input.json`, the compact unscored input
from the [P6.11 report](p611-confirmation-report.md). Use a fresh output
path `$new` under an existing parent. Both paths must be absolute, local
and physical (D: on Windows). Keep the trees disjoint and stable. Avoid
`..`, links, junctions and hard-linked inputs.

```powershell
python -B -m scripts.confirmation_cost_index --runs-dir "$runs" --output-dir "$new"
```

The exporter checks all **1,608,771 bytes** against SHA-256
`865112555b1323aeb873521053e51cc163b142ca82a6aa4a4d72aa08b01a3383`
before parsing and again before completion. It checks the declared training,
source and projection identities and the ordered pointers into both
[P6.11b1 publications](p611-confirmation-cost-join.md). Those links describe
historical provenance. The exporter reads only the compact input.
Original publication audits and earlier failures retain their own scope.
The index gives no new scores, rankings or authority to train or evaluate.

Use a successful exit with a complete `manifest.json` written last.
Check schema `p611-cost-index-export-v1`, the Python version, and the byte
counts and SHA-256 digests under `inputs` and `outputs`. Both `costs.csv`
(at most 128 KiB) and `index.md` (at most 32 KiB) use UTF-8 with LF line
endings. Ordinary refusals exit 2. Preserve partial files and use a new
destination for any separately authorized attempt.

## Confirmation arms by first appearance
