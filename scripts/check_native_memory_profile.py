"""Compare a supplied JSON inventory with the observed CPU memory demo.

Each row contains a distribution name, version and installation root. The
reserved 'python' row identifies the interpreter. No SDK or site discovery.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

# The two factories enforce the SDK versions. The other versions describe
# the successful overlay, not the full dependency graph or a minimum version.
OBSERVED = {
    "python": "3.12.3",
    "numpy": "1.26.4",
    "scipy": "1.15.3",
    "opencv-python": "4.11.0.86",
    "contourpy": "1.3.3",
    "mani-skill": "3.0.1",
    "sapien": "3.0.3",
    "gymnasium": "1.2.3",
    "torch": "2.14.0+cpu",
}


MAX_INVENTORY_BYTES = 64 * 1024


def compare_profile(rows: object) -> list[str]:
    """Keep every reported provider, including ones hidden by .pth ordering."""
    if not isinstance(rows, list):
        raise ValueError("expected a JSON array of [name, version, origin] rows")
    providers: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for number, row in enumerate(rows, 1):
        if (
            not isinstance(row, list)
            or len(row) != 3
            or not all(
                isinstance(item, str) and item.strip() and item.isprintable() for item in row
            )
        ):
            raise ValueError(f"row {number} needs a nonempty name, version and origin")
        name, version, origin = row
        # Normalize distribution punctuation, never versions or origin labels.
        key = re.sub(r"[-_.]+", "-", name.strip()).lower()
        if key in OBSERVED:
            providers[key].append((version, origin))

    differences = []
    for name, expected in OBSERVED.items():
        actual = providers[name]
        if not actual:
            differences.append(f"{name}: missing from inventory (expected {expected})")
        elif len(actual) > 1:
            found = ", ".join(f"{version} at {root}" for version, root in sorted(actual))
            differences.append(f"{name}: multiple entries (expected {expected}): {found}")
        elif actual[0][0] != expected:
            version, root = actual[0]
            differences.append(f"{name}: expected {expected}, found {version} at {root}")
    return differences


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path, help="local JSON metadata snapshot")
    args = parser.parse_args(argv)
    try:
        with args.inventory.open("rb") as stream:
            raw = stream.read(MAX_INVENTORY_BYTES + 1)
        if len(raw) > MAX_INVENTORY_BYTES:
            raise ValueError("inventory exceeds 64 KiB")
        differences = compare_profile(json.loads(raw.decode("utf-8")))
    except (OSError, ValueError, RecursionError) as error:
        parser.error(str(error))

    for difference in differences:
        print(difference)
    if differences:
        return 1
    print("Observed CPU memory versions match. Native compatibility remains unverified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
