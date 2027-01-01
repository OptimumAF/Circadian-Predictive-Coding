# Check the saved P6.3 files

Use the [publication inventory](research-publication-inventory.md) to look up
expected paths without opening study files. To check a local copy against the
[frozen register](published-experiment-register.md), compare the byte count
and SHA-256 at each registered path.

## Scope and use

The check covers the gating and replay pilots and the preflight and development
reports for sleep, schedule, combined and parent factors. Each family has an
original and a repeat, each with a request, result and audit. This makes
**60 registered files across ten families**. The separate nine-file
`p63-parent-acceptance` implementation check is outside this set.

This command needs separate permission to read all 60 files. From the checkout
root, pass the absolute path to the folder containing the ten family directories
and their `-repeat` siblings. If the first folder is
`D:/Dev/studies/runs/p63-gating-pilot`, pass its parent:

```powershell
python -I -B scripts/check_p63_saved_identities.py --runs-dir D:/Dev/studies/runs
```

Use regular files with one hard link each. The path must contain no `..`,
symbolic links or reparse points. The checker verifies the register against
Git blob `5e60a55791f8ad21e1687b1468428e2687cb29c2` and checks the exact
family membership before opening the named files. Only the register permits
uniform checkout CRLF conversion. The saved files must match even in line endings.

## Read the receipt

The checker hashes the saved bytes without parsing study JSON. It reads at
most 4,922,095 bytes per file and 34,378,143 bytes total, in chunks up to
64 KiB. Keep the files unchanged. Metadata checks around each read cannot
guarantee a single atomic snapshot across concurrent writes.

On success, stdout contains one JSON object with `register_blob`, `file_count`,
`byte_count` and `families`. For example, look up
`families["p63-sleep-factor-preflight"]["original"]["result"]` for that file's
`byte_count` and `sha256`. The `repeat` entry has its own request and audit.
Equal result bytes add no independent seeds. The first mismatch stops the
check with exit code 1 and a diagnostic on stderr. Keep the failure record.
There is no partial success receipt or search for a substitute.

## What still needs review

The ten [presentation entries](presentation-evidence-routes.md) stay in
**Review**. Even a full match leaves each audit's internal links to its own
request and result unchecked. Before regenerating a table, verify the protocol,
source versions, seeds, controls, failures, paid work, memory scope and recorded
uncertainty. Mark missing versions and unmeasured costs as unknown.

Content review and rendering each require separate approval. Keep reserved
roles sealed. The receipt cannot authorize scientific use, a new experiment
or release.
