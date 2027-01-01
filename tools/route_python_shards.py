"""Leave two reviewed, prospective-only modules out of ordinary per-file pytest runs."""

from hashlib import sha256
from pathlib import Path
import sys

# Pins cover the whole file because imports, aliases and dynamic collection can add tests too.
# Review any change for ordinary cases before refreshing a pin or removing its exception.
PROSPECTIVE_ONLY = {
    b"tests/test_reward_graph_cuts.py": "79e7f15938204074ecdb42ebdc41e7651d798a5eefca8f8dee7697b521c10291",
    b"tests/test_truncated_reward_momentum.py": "b0dcee514f9edf478fb9e12153291628bac93b20e7241789058be3558bc677a1",
}


def route_files(inventory: bytes) -> bytes:
    """Keep the sorted NUL-delimited slots so the other files stay on their original shards."""
    if not inventory.endswith(b"\0"):
        raise ValueError("missing final NUL in test inventory")
    files = inventory[:-1].split(b"\0")
    if b"" in files or len(set(files)) != len(files):
        raise ValueError("empty or duplicate test path")
    missing = PROSPECTIVE_ONLY.keys() - set(files)
    if missing:
        raise ValueError(f"missing prospective-only files: {sorted(missing)}")

    for index, path in enumerate(files):
        if path in PROSPECTIVE_ONLY:
            source = Path(path.decode("ascii")).read_bytes().replace(b"\r\n", b"\n")
            if sha256(source).hexdigest() != PROSPECTIVE_ONLY[path]:
                raise ValueError(f"review ordinary test eligibility before deferring {path!r}")
            files[index] = b""
    return b"\0".join(files) + b"\0"


if __name__ == "__main__":
    try:
        sys.stdout.buffer.write(route_files(sys.stdin.buffer.read()))
    except (OSError, ValueError) as error:
        raise SystemExit(f"Python shard routing failed: {error}") from error
