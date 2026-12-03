"""Extract frozen local video features from the pinned V-JEPA 2 checkpoint."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns
from typing import Any


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true", help="show pinned feature settings")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--model-dir", type=Path, help="directory with exactly the three pinned files"
    )
    mode.add_argument("--saved-report", type=Path, help="complete frozen encoder output to replay")
    parser.add_argument("--saved-report-sha256", help="independently recorded saved report digest")
    parser.add_argument("--clip", type=Path, action="append", help="ordered RGB uint8 .npy clip")
    parser.add_argument("--output", type=Path, help="new JSON output path")
    args = parser.parse_args(argv)
    if args.describe:
        if any(
            value is not None
            for value in (
                args.model_dir,
                args.saved_report,
                args.saved_report_sha256,
                args.clip,
                args.output,
            )
        ):
            parser.error("--describe takes no file inputs")
        from src.adapters.vjepa2_local_features import describe_vjepa2

        print(json.dumps(describe_vjepa2(), indent=2, allow_nan=False))
        return 0
    if (args.saved_report is None) != (args.saved_report_sha256 is None):
        parser.error("--saved-report and --saved-report-sha256 must be supplied together")
    if (
        (args.model_dir is None and args.saved_report is None)
        or args.output is None
        or not args.clip
        or len(args.clip) > 4
    ):
        parser.error("provide a model or saved report, one to four --clip paths, and --output")
    from src.adapters.vjepa2_local_features import FrozenVjepa2, read_clip

    try:
        clips = [read_clip(path) for path in args.clip]
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            results: list[dict] = []
            report: dict[str, Any] = dict(
                status="incomplete", reason=None, load=None, features=results
            )
            try:
                if args.saved_report is None:
                    encoder = FrozenVjepa2.load(args.model_dir)
                    report["load"] = dict(
                        asset_verification_ns=encoder.asset_verification_ns,
                        model_load_ns=encoder.model_load_ns,
                    )
                    for clip in clips:
                        results.append(encoder.encode(clip))
                else:
                    from src.adapters.vjepa2_feature_replay import replay_frozen_features

                    started = perf_counter_ns()
                    reuse = dict(
                        report_sha256=args.saved_report_sha256, native_loads=0, native_forwards=0
                    )
                    report["cached_read"] = reuse
                    try:
                        results.extend(
                            replay_frozen_features(
                                args.saved_report,
                                expected_sha256=args.saved_report_sha256,
                                clips=clips,
                            )
                        )
                    finally:
                        reuse.update(elapsed_ns=perf_counter_ns() - started, returned=len(results))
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
