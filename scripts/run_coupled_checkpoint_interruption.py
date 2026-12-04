"""Demonstrate supervised checkpoint-writer interruption with a live parent actor."""

import argparse
import json
import os
from pathlib import Path

from src.adapters.coupled_checkpoint_interruption import (
    describe_example,
    describe_target_free_recovery,
    run_example,
    run_target_free_recovery,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--describe", action="store_true", help="Preview without IO/models/processes"
    )
    parser.add_argument("--directory", type=Path, help="New dedicated example directory")
    parser.add_argument(
        "--target-free", action="store_true", help="verify both publication boundaries"
    )
    args = parser.parse_args()
    if not args.describe and args.directory is None:
        parser.error("--directory is required unless --describe is selected")
    if args.target_free:
        report = (
            describe_target_free_recovery()
            if args.describe
            else run_target_free_recovery(args.directory)
        )
    else:
        report = describe_example() if args.describe else run_example(args.directory)
    encoded = json.dumps(report, allow_nan=False, sort_keys=True, indent=2)
    if len((encoded + "\n").replace("\n", os.linesep).encode("utf-8")) > 2 * 1024**2:
        raise RuntimeError("checkpoint interruption report exceeds2MiB")
    print(encoded)
    return 1 if report.get("status") == "incomplete" else 0


if __name__ == "__main__":
    raise SystemExit(main())
