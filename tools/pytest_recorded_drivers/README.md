# Historical drivers used by pytest

Pytest adds this directory to its import path so the existing synthetic
continuous-control tests can import their original study drivers in a clean
checkout. The files preserve their original module names and source bytes.
The SHA-256 manifest identifies each copy so it can be checked against the
locally retained driver source.

The copies contain Python source and five bounded MiniGrid protocol previews.
The original run directories retain the results, checkpoints, and data. Pytest supplies synthetic
receipts and temporary output paths. Existing study execution limits still
apply to the drivers' standalone commands.

The `frozen-confirmation-sources` directory retains older Git blobs whose exact
hashes are required by the original confirmation report and scoring manifests.
Provenance tests stage those bytes in a temporary source root. The production
readers continue to validate the caller's actual source root against the original
manifest.
