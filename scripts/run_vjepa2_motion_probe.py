"""Compare frozen V-JEPA 2 and RGB centroid features on fixed motion clips."""

import argparse
import json
from pathlib import Path

from src.adapters.vjepa2_motion_probe import describe, run_motion_probe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true", help="show roles and matched controls")
    parser.add_argument("--model-dir", type=Path, help="verified local V-JEPA 2 checkpoint files")
    parser.add_argument("--output", type=Path, help="new result path")
    args = parser.parse_args(argv)
    if args.describe:
        if args.model_dir is not None or args.output is not None:
            parser.error("--describe takes no file inputs")
        print(json.dumps(describe(), indent=2, allow_nan=False))
        return 0
    if args.model_dir is None or args.output is None:
        parser.error("provide both --model-dir and --output")
    try:
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            report = run_motion_probe(args.model_dir)
            json.dump(report, output, allow_nan=False, indent=2)
            output.write("\n")
    except OSError as error:
        parser.error(str(error))
    print(json.dumps(dict(status=report["status"], output=str(args.output))))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
