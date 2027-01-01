# Read the historical P6.7 source pins

Use Python 3.11 or newer and Git in a trusted, idle source checkout. Run this
from the repository root to see which source files differ from the declared
confirmation versions.

```powershell
python -I -B scripts/inspect_confirmation_source_pins.py
```

For a concise view in PowerShell, assign the JSON to a variable.

```powershell
$receipt = python -I -B scripts/inspect_confirmation_source_pins.py | ConvertFrom-Json
$receipt.groups
$receipt.checkout_differences
$receipt.sources | Where-Object { $_.archive } | Select-Object path, archive
```

Exit 0 means the inventory was produced, including any differences. Exit 2
means the inventory could not be read reliably. Every report sets
`execution_authorized` to false. A clean comparison cannot approve a run,
version, scientific claim or historical readback.

## What the script checks

The script parses the training adapter and scoring bindings as Python syntax.
It extracts one literal dictionary for training and two for scoring. It never
imports either module. Duplicate keys, unsupported expressions, repeated
declarations, malformed SHA-256 values and noncanonical paths are rejected.
This covers the declarations as written. It cannot evaluate programmatic
changes to a dictionary at runtime.

The fixed Git index query identifies regular tracked paths. The script
compares raw **working tree** bytes, including line endings and local edits.
It refuses links and junctions. It reads only the named Python sources, the
[driver checksum manifest](../tools/pytest_recorded_drivers/SHA256SUMS) and
the corresponding indexed historical source copies. It uses no source history,
model, dataset, request, result bundle or study command.

For each unique path, compare `checkout_sha256` with each value in
`expected_sha256`. A null checkout hash means the candidate was missing
or unavailable as a tracked regular file. The groups count each declaration.
A file can belong to both adapters. `conflicting_pins` preserves disagreement
between groups. `checkout_differences` lists paths that fail at least one
direct comparison, in path order.

An `archive` object describes historical bytes separately. A listed file
can be missing, the manifest entry can be absent, or the archived bytes can
agree with the old pin and differ from the manifest. Check both
`matches_manifest` and the per-group `matches_pins` values. Null means
no corresponding indexed copy or manifest entry was declared. The caller's
checkout hash always comes from its own path.

## Scoped readback at f0dad741

| Static declaration | Declared | Same | Changed | Missing |
| --- | ---: | ---: | ---: | ---: |
| [Training extra](../scripts/run_p67_confirmation_training.py) | 39 | 36 | 3 | 0 |
| [Scoring prior](../src/infra/continual_confirmation_scoring_bindings.py) | 92 | 85 | 7 | 0 |
| Scoring additional | 3 | 3 | 0 | 0 |

The 134 declarations covered 95 distinct paths. The following seven differed
from their scoring pins. Each archived source copy matched its historical
checksum and every applicable explicit pin. All overlapping declarations
agreed.

| Changed source | Also in training extra |
| --- | --- |
| `src/app/continual_matched_replay_schedule.py` | Yes |
| `src/core/circadian_predictive_coding.py` | No |
| `src/core/replay_retention.py` | No |
| `src/core/resnet50_variants.py` | Yes |
| `src/core/shared_replay_schedule.py` | No |
| `src/shared/process_memory.py` | No |
| `src/shared/torch_runtime.py` | Yes |

## Limits and original gates

Training also binds the saved scope and family maps. Scoring binds two
additional files to the actual request. These dynamic identities,
historical records, environment and transitive runtime membership lie
outside this inventory. Raw file equality alone cannot prove compatibility.

The [source copies](../tools/pytest_recorded_drivers/README.md) serve bounded
provenance fixtures. The [original reader](../src/infra/continual_confirmation_io.py)
still requires every declared file in the actual supplied source root. It can
stop on the first differing byte identity. The inventory lists all direct
discrepancies without supplying replacement files. Retain the
[original training limits](p67-confirmation-execution.md),
[scoring evidence](p67-confirmation-scored-results.md) and
[prospective prerequisites](p67-prospective-confirmation-contract.md).
There is no new attempt or expansion of the scientific budget.
