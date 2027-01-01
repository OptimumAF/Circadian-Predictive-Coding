"""Single-allowance #904 metadata controls outside ordinary discovery.

Only literal ledgers, exceptions and JSON bytes. No process sampling, guard
callbacks, wiring, circuits, observations, teachers, simulation, fitting or CLI.
"""

import json

import pytest

from scripts import run_line_circuit_ablation as h8


def test_first_reader_failure_survives_a_second_fault_and_every_later_admission() -> None:
    fault = h8._RssFault()
    fault.require_healthy()
    fault.remember(OSError("lost reading"))
    with pytest.raises(RuntimeError, match="OSError: lost reading"):
        fault.require_healthy()
    fault.remember(ValueError("shutdown"))
    with pytest.raises(RuntimeError, match="OSError: lost reading"):
        fault.require_healthy()


def test_unadmitted_request_and_failed_attempt_keep_different_charges() -> None:
    report = h8._new_report({})
    wiring = h8._request_build(report, "shared_wiring")
    assert report["phase"] == "construct:shared_wiring"
    assert wiring == {"component": "shared_wiring", "attempted": False, "returned": False}
    # Literal dispositions only. No factory, port, guard or wiring calls.
    wiring.update(attempted=True, returned=True)
    failed = h8._request_build(report, "source")
    failed["attempted"] = True
    assert report["phase"] == "construct:source"
    assert failed["returned"] is False
    with pytest.raises(ValueError, match="outstanding"):
        h8._request_build(report, "destination")
    assert report["construction"][-1] == {
        "component": "destination",
        "attempted": False,
        "returned": False,
    }


def test_literal_inventory_requires_declared_order_and_all_returns() -> None:
    names = (
        "shared_wiring",
        "source",
        "destination",
        "age_two",
        "age_one",
        "feedback",
        "shadow",
        "slow_cue_units",
        "slow_other_units",
        "uniform",
        "no_recurrence",
    )
    ledger = [dict(component=name, attempted=True, returned=True) for name in names]
    report = {"construction": ledger}
    h8._audit_construction(report)
    ledger[-1]["returned"] = False
    with pytest.raises(ValueError, match="construction ledger"):
        h8._audit_construction(report)
    ledger[-1]["returned"] = True
    ledger[1], ledger[2] = ledger[2], ledger[1]
    with pytest.raises(ValueError, match="construction ledger"):
        h8._audit_construction(report)


def test_malformed_teacher_payload_cannot_erase_the_original_charges() -> None:
    report = h8._new_report({})
    report.update(phase="teacher", reason="invalid teacher metadata")
    report["work"].update(teacher_steps_attempted=4, teacher_steps_returned=4)
    report["teacher"] = [
        dict(case=(0, -2, 9), rows=["earlier payload"]),
        dict(case=(0, -2, 10), rows=[float("nan")]),
    ]
    saved = json.loads(h8._bounded_receipt(report))
    assert saved["status"] == "incomplete" and saved["comparisons"] == {}
    assert saved["phase"] == "teacher" and saved["reason"] == "invalid teacher metadata"
    assert saved["work"]["teacher_steps_attempted"] == saved["work"]["teacher_steps_returned"] == 4
    assert saved["teacher"] == [{"case": [0, -2, 9]}, {"case": [0, -2, 10]}]
    assert saved["export_failure"].endswith("ValueError")
    assert all("summary" not in arm for arm in saved["arms"].values())
