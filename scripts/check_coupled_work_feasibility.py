"""Audit fixed-step dense training MACs with integer arithmetic only (#800).

One row use is one occurrence in a completed update, regardless of batch size.
The audit reads #685's schedule and work formulas without constructing a learner,
generating any inputs, or reading study results.
"""

from dataclasses import asdict, dataclass
from itertools import pairwise
import json
from math import gcd

from scripts import run_coupled_dense_work as pilot


@dataclass(frozen=True)
class DenseWork:
    """Per-row MACs and the smallest positive row counts giving equal dense work."""

    bp_per_row: int
    coupled_per_row: int

    @property
    def minimum_rows(self) -> tuple[int, int]:
        """Return (BP, coupled) after reducing the inverse cost ratio."""
        divisor = gcd(self.bp_per_row, self.coupled_per_row)
        return self.coupled_per_row // divisor, self.bp_per_row // divisor


def fixed_work(topology: tuple[int, ...], inference_steps: int) -> DenseWork:
    """Count successful updates of the fixed dense binary kernels, without early stopping."""
    if (
        type(topology) is not tuple
        or len(topology) < 3
        or any(type(width) is not int or width <= 0 for width in topology)
        or topology[-1] != 1
    ):
        raise ValueError("expected positive input, hidden widths and one binary output")
    if type(inference_steps) is not int or not 1 <= inference_steps <= 10000:
        raise ValueError("inference_steps must be a native integer in 1..10000")

    products = [left * right for left, right in pairwise(topology)]
    # Prediction and weight gradients use all edges. Propagation stops at the
    # first hidden layer. Each method evaluates the candidate before committing.
    evaluation = 2 * sum(products) + sum(products[1:])
    latent_init = sum(products[:-1])
    return DenseWork(2 * evaluation, latent_init + (inference_steps + 2) * evaluation)


def check_phase() -> dict[str, object]:
    """Reconcile each scheduled arm with the existing phase ledger at its own exposure."""
    topology = (2, *pilot.HIDDEN, 1)
    costs = fixed_work(topology, pilot.INFERENCE)
    phase_rows = {}
    for arm in pilot.ARMS:
        updates = sum(pilot.schedule(arm))
        rows = pilot.BATCH * updates
        per_row = costs.bp_per_row if arm in ("bp", "bp_work") else costs.coupled_per_row
        ledger = pilot.work(arm, updates)
        if rows <= 0 or ledger["rows"] != rows or ledger["dense_macs"] != rows * per_row:
            raise ValueError(f"dense work or row exposure disagrees for {arm}")
        phase_rows[arm] = rows
    bp_rows, coupled_rows = costs.minimum_rows
    common_rows = phase_rows["pc"]
    if any(phase_rows[arm] != common_rows for arm in ("bp", "neutral_cpc", "gated_cpc")):
        raise ValueError("phase schedule fails the declared exposure control")
    if phase_rows["bp_work"] * coupled_rows != common_rows * bp_rows:
        raise ValueError("phase schedule fails the declared dense work control")
    gap = costs.coupled_per_row - costs.bp_per_row
    return dict(
        topology=topology,
        inference_steps=pilot.INFERENCE,
        dense_macs_per_row=asdict(costs),
        minimum_equal_work_rows={"bp": bp_rows, "coupled": coupled_rows},
        phase_rows=phase_rows,
        extra_dense_macs_at_equal_exposure=common_rows * gap,
    )


if __name__ == "__main__":
    print(json.dumps(check_phase(), indent=2))
