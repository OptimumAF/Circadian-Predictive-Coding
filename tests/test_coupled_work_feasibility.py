"""Arithmetic-only checks. These never invoke the pilot or a model update."""

from math import gcd

import pytest

from scripts import check_coupled_work_feasibility as audit


def test_fixed_phase_separates_equal_exposure_from_equal_work():
    result = audit.check_phase()
    assert result["topology"] == (2, 12, 8, 1)
    assert result["inference_steps"] == 4
    assert result["dense_macs_per_row"] == {"bp_per_row": 720, "coupled_per_row": 2280}
    assert result["minimum_equal_work_rows"] == {"bp": 19, "coupled": 6}
    assert result["phase_rows"] == dict(bp=48, bp_work=152, pc=48, neutral_cpc=48, gated_cpc=48)
    assert result["extra_dense_macs_at_equal_exposure"] == 74880
    assert 720 * 152 == 2280 * 48 == 109440


@pytest.mark.parametrize(
    ("topology", "steps", "bp", "coupled"),
    [
        ((2, 3, 1), 1, 42, 69),
        ((3, 2, 3, 4, 1), 2, 156, 336),
        ((1, 1, 1), 10000, 10, 50011),
    ],
)
def test_small_shapes_match_the_independent_counts(topology, steps, bp, coupled):
    costs = audit.fixed_work(topology, steps)
    assert (costs.bp_per_row, costs.coupled_per_row) == (bp, coupled)
    bp_rows, coupled_rows = costs.minimum_rows
    assert bp_rows > coupled_rows > 0
    assert gcd(bp_rows, coupled_rows) == 1
    assert bp_rows * bp == coupled_rows * coupled
    for rows in (1, 8, 48, 152):
        assert rows * bp < rows * coupled


def test_large_symbolic_widths_keep_exact_counts_without_allocating_tensors():
    width = 2**54 + 1
    costs = audit.fixed_work((width, 1, 1), 1)
    # Only the scalar output contributes a backward product into a hidden state.
    assert costs.bp_per_row == 4 * width + 6
    assert costs.coupled_per_row == 7 * width + 9


@pytest.mark.parametrize(
    "topology",
    [(), (2, 1), (2, 3, 2), (2, 0, 1), (-1, 2, 1), (2, True, 1), (2, 1.5, 1)],
)
def test_invalid_topology_is_refused(topology):
    with pytest.raises(ValueError, match="binary output"):
        audit.fixed_work(topology, 1)


@pytest.mark.parametrize("steps", [True, 0, -1, 1.5, 10001])
def test_only_positive_fixed_kernel_step_counts_are_admitted(steps):
    with pytest.raises(ValueError, match="inference_steps"):
        audit.fixed_work((2, 3, 1), steps)


@pytest.mark.parametrize("arm", audit.pilot.ARMS)
@pytest.mark.parametrize("field", ["rows", "dense_macs"])
def test_each_arm_refuses_ledger_drift(arm, field, monkeypatch):
    original = audit.pilot.work

    def drift(method, updates):
        ledger = original(method, updates)
        if method == arm:
            ledger[field] += 1
        return ledger

    monkeypatch.setattr(audit.pilot, "work", drift)
    with pytest.raises(ValueError, match=arm):
        audit.check_phase()


def test_zero_exposure_is_never_admitted_as_a_match(monkeypatch):
    monkeypatch.setattr(audit.pilot, "BATCH", 0)
    with pytest.raises(ValueError, match="row exposure"):
        audit.check_phase()


@pytest.mark.parametrize("arm", audit.pilot.ARMS)
def test_a_self_consistent_ledger_cannot_hide_changed_phase_exposure(arm, monkeypatch):
    original = audit.pilot.schedule

    def extra_step(method):
        schedule = original(method)
        if method == arm:
            return (*schedule[:-1], schedule[-1] + 1)
        return schedule

    monkeypatch.setattr(audit.pilot, "schedule", extra_step)
    with pytest.raises(ValueError, match="phase schedule"):
        audit.check_phase()
