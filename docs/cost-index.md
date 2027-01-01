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

The January 1, 2027 export at `e43c843e` matched the independently checked
P6.10 resource export across all 560 ordered rows, 60 contexts and 1,680
checkpoint sizes. Each of the 56 index entries below also matched the
recorded seed order, positions and seeds with rejected replay.
The comparison used the three recorded checkpoints in each history.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `costs.csv` | 32,922 | `24a491209a16c122b87cc545911f38421890d8e11c9180ba7650af60e40c0c31` |
| `index.md` | 5,792 | `85b9b7fbc0b50a429e864a8db8e9ed03240f215c0810e0d1bf77c3ee06bc5f02` |
| `manifest.json` | 424 | `730fe89f36a645a4d7dfc68a6847e0d093762cbeefa0634b3bd27d483c502e0e` |

## Confirmation arms by first appearance

| Family | Arm | First cell | Stride | Seeds in order | Rejected replay seeds |
| --- | --- | ---: | ---: | --- | --- |
| `gating` | `ordinary_pc` | 0 | 3 | 101, 103, 107, 109, 113, 127, 131, 137, 139, 149 | none |
| `gating` | `neutral_circadian` | 1 | 3 | 101, 103, 107, 109, 113, 127, 131, 137, 139, 149 | none |
| `gating` | `chemical_gating` | 2 | 3 | 101, 103, 107, 109, 113, 127, 131, 137, 139, 149 | none |
| `replay` | `backprop_off` | 30 | 8 | 101, 103, 107, 109, 113, 127, 131, 137, 139, 149 | none |
| `replay` | `backprop_on` | 31 | 8 | 101, 103, 107, 109, 113, 127, 131, 137, 139, 149 | none |
| `replay` | `pc_off` | 32 | 8 | 101, 103, 107, 109, 113, 127, 131, 137, 139, 149 | none |
| `replay` | `pc_on` | 33 | 8 | 101, 103, 107, 109, 113, 127, 131, 137, 139, 149 | none |
| `replay` | `circadian_off` | 34 | 8 | 101, 103, 107, 109, 113, 127, 131, 137, 139, 149 | none |
| `replay` | `circadian_on` | 35 | 8 | 101, 103, 107, 109, 113, 127, 131, 137, 139, 149 | none |
| `replay` | `backprop_width12_off` | 36 | 8 | 101, 103, 107, 109, 113, 127, 131, 137, 139, 149 | none |
| `replay` | `pc_width12_off` | 37 | 8 | 101, 103, 107, 109, 113, 127, 131, 137, 139, 149 | none |
| `sleep` | `backprop_8` | 110 | 9 | 151, 157, 163, 167, 173, 179, 181, 191, 193, 197 | none |
| `sleep` | `pc_8` | 111 | 9 | 151, 157, 163, 167, 173, 179, 181, 191, 193, 197 | none |
| `sleep` | `neutral_sham` | 112 | 9 | 151, 157, 163, 167, 173, 179, 181, 191, 193, 197 | none |
| `sleep` | `structure_only` | 113 | 9 | 151, 157, 163, 167, 173, 179, 181, 191, 193, 197 | none |
| `sleep` | `homeostasis_only` | 114 | 9 | 151, 157, 163, 167, 173, 179, 181, 191, 193, 197 | none |
| `sleep` | `gating_sham` | 115 | 9 | 151, 157, 163, 167, 173, 179, 181, 191, 193, 197 | none |
| `sleep` | `gating_reset` | 116 | 9 | 151, 157, 163, 167, 173, 179, 181, 191, 193, 197 | none |
| `sleep` | `backprop_12` | 117 | 9 | 151, 157, 163, 167, 173, 179, 181, 191, 193, 197 | none |
| `sleep` | `pc_12` | 118 | 9 | 151, 157, 163, 167, 173, 179, 181, 191, 193, 197 | none |
| `schedule` | `backprop_periodic` | 200 | 11 | 199, 211, 223, 227, 229, 233, 239, 241, 251, 257 | none |
| `schedule` | `pc_periodic` | 201 | 11 | 199, 211, 223, 227, 229, 233, 239, 241, 251, 257 | none |
| `schedule` | `neutral_periodic` | 202 | 11 | 199, 211, 223, 227, 229, 233, 239, 241, 251, 257 | 199, 233, 241 |
| `schedule` | `backprop_adaptive` | 203 | 11 | 199, 211, 223, 227, 229, 233, 239, 241, 251, 257 | none |
| `schedule` | `pc_adaptive` | 204 | 11 | 199, 211, 223, 227, 229, 233, 239, 241, 251, 257 | none |
| `schedule` | `neutral_adaptive` | 205 | 11 | 199, 211, 223, 227, 229, 233, 239, 241, 251, 257 | none |
| `schedule` | `backprop_no_sleep` | 206 | 11 | 199, 211, 223, 227, 229, 233, 239, 241, 251, 257 | none |
| `schedule` | `pc_no_sleep` | 207 | 11 | 199, 211, 223, 227, 229, 233, 239, 241, 251, 257 | none |
| `schedule` | `neutral_no_sleep` | 208 | 11 | 199, 211, 223, 227, 229, 233, 239, 241, 251, 257 | none |
| `schedule` | `backprop_12_no_sleep` | 209 | 11 | 199, 211, 223, 227, 229, 233, 239, 241, 251, 257 | none |
| `schedule` | `pc_12_no_sleep` | 210 | 11 | 199, 211, 223, 227, 229, 233, 239, 241, 251, 257 | none |
| `combined` | `backprop_off` | 310 | 17 | 277, 281, 283, 293, 307, 311, 313, 317, 331, 337 | none |
| `combined` | `pc_off` | 311 | 17 | 277, 281, 283, 293, 307, 311, 313, 317, 331, 337 | none |
| `combined` | `neutral_off` | 312 | 17 | 277, 281, 283, 293, 307, 311, 313, 317, 331, 337 | none |
| `combined` | `backprop_full_replay` | 313 | 17 | 277, 281, 283, 293, 307, 311, 313, 317, 331, 337 | none |
| `combined` | `pc_full_replay` | 314 | 17 | 277, 281, 283, 293, 307, 311, 313, 317, 331, 337 | none |
| `combined` | `neutral_full_replay` | 315 | 17 | 277, 281, 283, 293, 307, 311, 313, 317, 331, 337 | none |
| `combined` | `full` | 316 | 17 | 277, 281, 283, 293, 307, 311, 313, 317, 331, 337 | 277, 311 |
| `combined` | `minus_replay` | 317 | 17 | 277, 281, 283, 293, 307, 311, 313, 317, 331, 337 | none |
| `combined` | `minus_gating` | 318 | 17 | 277, 281, 283, 293, 307, 311, 313, 317, 331, 337 | 277, 281, 293, 311 |
| `combined` | `minus_structure` | 319 | 17 | 277, 281, 283, 293, 307, 311, 313, 317, 331, 337 | none |
| `combined` | `minus_schedule` | 320 | 17 | 277, 281, 283, 293, 307, 311, 313, 317, 331, 337 | none |
| `combined` | `minus_difficulty` | 321 | 17 | 277, 281, 283, 293, 307, 311, 313, 317, 331, 337 | 277, 281, 293, 311, 337 |
| `combined` | `minus_homeostasis` | 322 | 17 | 277, 281, 283, 293, 307, 311, 313, 317, 331, 337 | 277, 293, 307, 311, 317 |
| `combined` | `minus_reset` | 323 | 17 | 277, 281, 283, 293, 307, 311, 313, 317, 331, 337 | 307, 311, 317 |
| `combined` | `periodic_structure_only` | 324 | 17 | 277, 281, 283, 293, 307, 311, 313, 317, 331, 337 | none |
| `combined` | `backprop_14_off` | 325 | 17 | 277, 281, 283, 293, 307, 311, 313, 317, 331, 337 | none |
| `combined` | `pc_14_off` | 326 | 17 | 277, 281, 283, 293, 307, 311, 313, 317, 331, 337 | none |
| `parent` | `backprop_off` | 480 | 8 | 359, 367, 373, 379, 383, 389, 397, 401, 409, 419 | none |
| `parent` | `pc_off` | 481 | 8 | 359, 367, 373, 379, 383, 389, 397, 401, 409, 419 | none |
| `parent` | `neutral_off` | 482 | 8 | 359, 367, 373, 379, 383, 389, 397, 401, 409, 419 | none |
| `parent` | `usage_growth` | 483 | 8 | 359, 367, 373, 379, 383, 389, 397, 401, 409, 419 | none |
| `parent` | `scheduled_growth` | 484 | 8 | 359, 367, 373, 379, 383, 389, 397, 401, 409, 419 | none |
| `parent` | `random_growth` | 485 | 8 | 359, 367, 373, 379, 383, 389, 397, 401, 409, 419 | none |
| `parent` | `backprop_13_off` | 486 | 8 | 359, 367, 373, 379, 383, 389, 397, 401, 409, 419 | none |
| `parent` | `pc_13_off` | 487 | 8 | 359, 367, 373, 379, 383, 389, 397, 401, 409, 419 | none |
