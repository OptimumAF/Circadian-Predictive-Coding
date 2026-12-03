"""Describe or execute the fixed LineNavigation dynamics comparison."""

import argparse
from functools import partial
import json
from pathlib import Path

from src.adapters.line_dynamics_demo import describe, run_demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    selected = parser.add_mutually_exclusive_group(required=True)
    selected.add_argument("--describe", action="store_true", help="print the fixed protocol")
    selected.add_argument("--output", type=Path, help="write one new comparison report")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--hidden-actuator", action="store_true", help="compare native adaptation without a cue"
    )
    modes.add_argument(
        "--routed-actuator",
        action="store_true",
        help="retain actuator models behind arrived routing",
    )
    modes.add_argument("--closed-loop", action="store_true", help="run short model-guided control")
    modes.add_argument(
        "--actuator-replay", action="store_true", help="compare recurring actuator updates"
    )
    modes.add_argument(
        "--actuator-cpc", action="store_true", help="compare matched continuous wake gates"
    )
    args = parser.parse_args(argv)
    describe_case = lambda: describe(closed_loop=args.closed_loop)
    run_case = lambda: run_demo(closed_loop=args.closed_loop)
    if args.hidden_actuator:
        from src.adapters import line_hidden_actuator

        describe_case = line_hidden_actuator.describe
        run_case = line_hidden_actuator.run_demo
    if args.routed_actuator:
        from src.adapters import line_routed_actuator

        describe_case = line_routed_actuator.describe
        run_case = line_routed_actuator.run_demo
    if args.actuator_replay or args.actuator_cpc:
        from src.adapters import line_actuator_adaptation

        describe_case = partial(line_actuator_adaptation.describe, native=args.actuator_cpc)
        run_case = partial(line_actuator_adaptation.run_demo, native=args.actuator_cpc)
    if args.describe:
        print(json.dumps(describe_case(), indent=2, allow_nan=False))
        return 0
    try:
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            report = run_case()
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")
    except OSError as error:
        parser.error(str(error))
    print(json.dumps(dict(status=report["status"], output=str(args.output))))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
