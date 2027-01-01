# Trace a cost cell to its shared evidence

Use the [arm and seed index](cost-index.md) to find a row of `costs.csv`.
Match its **context_index, family and seed** to one row of the index below.
The same three keys identify the record in `contexts.csv`. This connects
**560 arm cells to 60 shared contexts** without publishing proof contents.

For example, replay seed 101 uses context 10. Cells 30–37 cover its eight
arms, including `backprop_off` and `backprop_on`. Gating seed 101 uses context
0 and cells 0–2. Joining by seed alone would mix two distinct groups. For
a paired comparison, resolve each arm through its own cell index first.
Keep the stored order even if you sort the display.

## Read the byte ranges

Each `json_pointer` has the form
`/cost_references/projection/seed_contexts/i`. The last component is the
zero-based context index. The pointer identifies the same value in both
complete files. Byte offsets start at zero in either complete file. The
compact input supplies the links. Its bytes have a different layout.

For each prefix in this field key, `contexts.csv` gives `_offset`, `_length`
and `_sha256`. The index shows **first through last, inclusive**.
In a half-open byte view the stop position is one past the last byte.

```text
first = offset
last = offset + length - 1
CSV line in original order = context_index + 2
```

| CSV prefix | Value addressed inside the inspection |
| --- | --- |
| `context` | Whole seed object, including family, seed and all three fields below |
| `legacy_train_context` | Original group training facts after separating the arm records |
| `supplemental_guards` | Supplementary guard records, including preserved proof states where recorded |
| `training_roles` | Stored references to the original training roles |

The hash covers exactly the indicated bytes, including interior indentation
and line breaks. Exclude the leading field label, trailing comma and following
LF. The three child values sit inside their parent. Adding all four lengths
would count the children twice. Even an empty collection occupies bytes.
Only the CSV carries slice hashes. Both tables omit proof contents and role
identifiers. Keep the inspections private. Leave role references unresolved.

## Why the identities differ

The [original join](p611-confirmation-cost-join.md) preserved large guard
states and opportunity histories. The early size estimate missed these
shared proofs. The [confirmation report](p611-confirmation-report.md) copied
arm costs and referenced each group by pointer. The [compact reader](../src/app/historical_cost_input.py)
checks those declarations, checkpoint sizes and recorded work. This index
also checks the original bytes behind the links.

The enclosing projection contains cells, work and interpretation as well
as the contexts. Its independent identity uses sorted, two-space ASCII JSON.
Remove four columns of enclosing indentation from continuation lines of
the projection value and append one LF. The result must match **103,705,403
bytes**, SHA-256 `42bbe9049ddd863cf8daa7cca0dc4d62bd26ba9f1be5f7ae05be300107e27868`.
This normalization applies only to that whole projection. Keep original
indentation for every table address and digest. Reformatting the source,
changing line endings or substituting character offsets breaks the lookup.

## Keep the units separate

The [resource accounting](resources-reading.md) counts shared supply once
per family and seed. Historical retained array storage before copies totals
46,080 bytes, including 7,680 shared bytes and 38,400 model-owned bytes.
Serialized proof length measures file space. It cannot measure model
capacity, worker RSS or guard effort. Keep rejected replay executions in
the recorded optimizer work. Whole-process timing and peak samples give
no per-arm breakdown. The repeat publication adds no independent seed.

The [original publication and readback](p611-confirmation-cost-join.md)
checked the upstream bundles, sources and audit. This address check uses
three saved files. It leaves prior failures, study budgets, original
score access restrictions and all scientific decisions in place.

## Check a local export

For an authorized export use physical absolute paths on D: on Windows.
Set `$runs` to the directory directly containing these three private files.
Both inspections must match each other byte for byte.

| Name under the runs directory | Bytes | SHA-256 |
| --- | ---: | --- |
| `p611-confirmation-costs.json` | 112,635,395 | `214ce7ad00f61ca1aac8f85ad1381f50e9fc4235baeec59d7daf6043cc7d81dd` |
| `p611-confirmation-costs-repeat.json` | 112,635,395 | `214ce7ad00f61ca1aac8f85ad1381f50e9fc4235baeec59d7daf6043cc7d81dd` |
| `p611-confirmation-report-cost-input.json` | 1,608,771 | `865112555b1323aeb873521053e51cc163b142ca82a6aa4a4d72aa08b01a3383` |

Choose a new leaf `$new` under an existing parent outside the runs tree.
Keep both trees disjoint and stable. Avoid `..`, links and junctions.
Use the physical checkout root and the project’s resource admission procedure.

```powershell
python -B -m scripts.export_context_addresses --runs-dir "$runs" --output-dir "$new"
```

Each of two passes checks 226,879,561 input bytes in blocks up to 64 KiB.
The first retains one full inspection plus the compact input. The second
checks all three identities again after the two UTF-8 LF tables close.
Require exit zero and a final `manifest.json` with schema
`p611-context-addresses-v1`. Check `python` for the interpreter version.
Match all three `inputs` and both `outputs` by filename, `bytes` and `sha256`.
Before sharing a table, check all 60 entries and 240 spans against the two
pinned identities through the approved independent review. Keep source values
and private paths out of the published records.

Allow at most 64 KiB for `contexts.csv`, 32 KiB for `index.md` and 16 KiB for
the manifest. Ordinary refusals exit 2. Preserve partial files and errors.
Treat an incomplete set as unpublished. Each attempt needs a fresh leaf.

## Verified context index
