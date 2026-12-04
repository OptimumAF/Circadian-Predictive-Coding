"""Measure frozen visual-latent forecasts on fixed LineNavigation transitions."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from src.adapters.vjepa2_line_dynamics import describe, run_line_dynamics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--describe", action="store_true", help="print the fixed transition protocol"
    )
    parser.add_argument("--model-dir", type=Path, help="verified local V-JEPA 2 checkpoint files")
    parser.add_argument("--output", type=Path, help="new result path")
    parser.add_argument(
        "--cached-train", action="store_true", help="compare state-dependent residuals"
    )
    parser.add_argument("--train-cache", type=Path, help="original visual dynamics report")
    parser.add_argument("--train-cache-sha256", help="independently expected TRAIN report digest")
    args = parser.parse_args(argv)
    if args.describe:
        if any(
            value is not None
            for value in (args.model_dir, args.output, args.train_cache, args.train_cache_sha256)
        ):
            parser.error("--describe takes no file inputs")
        print(
            json.dumps(
                describe(cached_train=args.cached_train), default=asdict, indent=2, allow_nan=False
            )
        )
        return 0
    if args.model_dir is None or args.output is None:
        parser.error("provide both --model-dir and --output")
    pair = (args.train_cache, args.train_cache_sha256)
    if args.cached_train and any(item is None for item in pair):
        parser.error("--cached-train requires --train-cache and --train-cache-sha256")
    if not args.cached_train and any(item is not None for item in pair):
        parser.error("TRAIN cache inputs require --cached-train")
    cache = (args.train_cache, args.train_cache_sha256) if args.cached_train else None
    try:
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            report = run_line_dynamics(args.model_dir, train_cache=cache)
            json.dump(report, output, default=asdict, allow_nan=False, indent=2)
            output.write("\n")
    except OSError as error:
        parser.error(str(error))
    print(json.dumps(dict(status=report["status"], output=str(args.output))))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
