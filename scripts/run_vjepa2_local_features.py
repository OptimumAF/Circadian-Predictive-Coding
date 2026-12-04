"""Extract frozen local video features from the pinned V-JEPA 2 checkpoint."""

import argparse
import json
from pathlib import Path
from typing import Any


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true", help="show pinned feature settings")
    parser.add_argument(
        "--model-dir", type=Path, help="directory with exactly the three pinned files"
    )
    parser.add_argument("--clip", type=Path, action="append", help="ordered RGB uint8 .npy clip")
    parser.add_argument("--output", type=Path, help="new JSON output path")
    args = parser.parse_args(argv)
    if args.describe:
        if args.model_dir is not None or args.clip is not None or args.output is not None:
            parser.error("--describe takes no file inputs")
        from src.adapters.vjepa2_local_features import describe_vjepa2

        print(json.dumps(describe_vjepa2(), indent=2, allow_nan=False))
        return 0
    if args.model_dir is None or args.output is None or not args.clip or len(args.clip) > 4:
        parser.error("provide --model-dir, one to four --clip paths, and --output")
    from src.adapters.vjepa2_local_features import FrozenVjepa2, read_clip

    try:
        clips = [read_clip(path) for path in args.clip]
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            results: list[dict] = []
            report: dict[str, Any] = dict(
                status="incomplete", reason=None, load=None, features=results
            )
            try:
                encoder = FrozenVjepa2.load(args.model_dir)
                report["load"] = dict(
                    asset_verification_ns=encoder.asset_verification_ns,
                    model_load_ns=encoder.model_load_ns,
                )
                for clip in clips:
                    results.append(encoder.encode(clip))
                report["status"] = "complete"
            except (OSError, RuntimeError, ValueError) as error:
                report["reason"] = f"{type(error).__name__}: {error}"
            json.dump(report, output, allow_nan=False, indent=2)
            output.write("\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(dict(status=report["status"], output=str(args.output))))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
