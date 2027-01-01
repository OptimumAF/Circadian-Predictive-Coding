"""Estimate logical sparse recurrence payloads in bytes without building a graph.

See docs/sparse-recurrence-resources.md for the recurrence and recovery contract.
All counts are projections. This command performs integer arithmetic only.
"""

import argparse
import json


def estimate(
    units: int,
    fan_in: int,
    *,
    history: int = 0,
    remote_edges: int = 0,
    eligibility: bool = False,
) -> dict[str, int | bool]:
    """Price one graph with uniform fan-in, allowing at most one self-link per unit."""
    if type(units) is not int or not 1 <= units <= 2**63:
        raise ValueError("units must be positive and allow signed int64 unit IDs")
    if type(fan_in) is not int or not 0 <= fan_in <= units:
        raise ValueError("fan_in must be an integer from zero to the number of units")
    if type(history) is not int or history < 0:
        raise ValueError("history must be a nonnegative integer tick count")
    if type(eligibility) is not bool:
        raise ValueError("eligibility must be a boolean")

    edges = units * fan_in
    # A self-link always stays with its unit, even when every unit has a separate owner.
    if type(remote_edges) is not int or not 0 <= remote_edges <= min(edges, units * (units - 1)):
        raise ValueError("remote_edges must be an integer count of possible non-self edges")

    state = 8 * units
    weights = 8 * edges
    indexes = 16 * edges
    graph = weights + indexes
    drives = 8 * state
    traces = weights if eligibility else 0
    history_bytes = history * state
    # At a step boundary the next state and the edge products can be reconstructed.
    checkpoint = graph + drives + state + traces + 8
    return dict(
        units=units,
        fan_in=fan_in,
        edges=edges,
        history=history,
        remote_edges=remote_edges,
        eligibility=eligibility,
        packed_pair_fits_int64=units**2 - 1 <= 2**63 - 1,
        weight_bytes=weights,
        index_bytes=indexes,
        graph_bytes=graph,
        dense_matrix_bytes=8 * units**2,
        state_bytes=state,
        drives_bytes=drives,
        products_bytes=weights,
        history_bytes=history_bytes,
        eligibility_bytes=traces,
        working_bytes=graph + 2 * state + drives + weights + history_bytes + traces,
        remote_bytes_per_tick=8 * remote_edges,
        checkpoint_bytes=checkpoint,
        rotating_checkpoint_bytes=2 * checkpoint,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units", type=int, required=True, help="number of abstract states")
    parser.add_argument("--fan-in", type=int, required=True, help="distinct sources per state")
    parser.add_argument("--history", type=int, default=0, help="diagnostic state snapshots kept")
    parser.add_argument(
        "--remote-edges", type=int, default=0, help="directed edges crossing owners"
    )
    parser.add_argument(
        "--eligibility", action="store_true", help="reserve one float64 trace per edge"
    )
    try:
        report = estimate(**vars(parser.parse_args(argv)))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
