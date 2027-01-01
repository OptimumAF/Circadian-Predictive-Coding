"""Invented links only. Result digests deliberately collide within each documented pair."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

from src.app.historical_p612_links import verify_links

_Row = dict[str, Any]
_PRIMARY = {71: 77, 81: 84, 97: 103}


def _pin(index: int) -> _Row:
    value = _PRIMARY.get(index, index)
    return {"byte_count": 1 if value == 103 else value, "sha256": f"{value:064x}"}


def _gates(new: int, related: int, quality: int) -> _Row:
    return {"new": _pin(new), "related": _pin(related), "static": _pin(quality)}


def _pair(first: int, repeat: int, result: int) -> _Row:
    return {
        "first": _pin(first),
        "second": _pin(repeat),
        "body": _pin(result),
        "again": _pin(result),
    }


def _fixture() -> tuple[dict[int, _Row], dict[int, _Row]]:
    ids = {i: _pin(i) for i in range(65, 104)}
    records: dict[int, _Row] = {i: {} for i in ids if i not in {71, 77, 81, 84, 97, 103}}

    # The same source digest is an incidental match, independent of the
    # preserved failed check. Opaque labels have no positional authority.
    for actual, handoff, acceptance, first, repeat, result, freeze, gates in (
        (65, 66, 68, 76, 70, 77, 74, (67, 69, 75)),
        (89, 91, 94, 102, 96, 103, 98, (92, 95, 100)),
    ):
        activity = actual == 65
        direct = "output_identity" if activity else "whole_output_identity"
        records[actual] = {
            "correctness_records": _gates(*gates),
            "prospective_freeze_identity": _pin(freeze),
            "operations": [
                {"operation": {"operation_identity": _pin(k), "output_identity": _pin(result)}}
                for k in (first, repeat)
            ],
        }
        for k in (first, repeat):
            saved = records[k]
            saved["prospective_freeze_identity"] = _pin(freeze)
            if activity:
                saved["whole_output_identity"] = _pin(result)
            else:
                saved["audit"] = {"identity": _pin(result)}
        records[acceptance]["operations"] = [
            {"operation_identity": _pin(k), direct: _pin(result)} for k in (first, repeat)
        ]
        records[handoff]["current_output_files"] = _pair(first, repeat, result)
        for k in (acceptance, handoff):
            refs: _Row = {
                "actual_receipt": _pin(actual),
                "correctness_records": _gates(*gates),
                "prospective_freeze": _pin(freeze),
            }
            if activity:
                refs["preserved_source_preflight_failures"] = {
                    "a": {"identity": _pin(72)},
                    "b": {"identity": _pin(73)},
                }
            else:
                refs["failed_first_checks"] = {
                    "p612-development-findings-new-checks.json": _pin(93),
                    "p612-development-findings-static-checks.json": _pin(101),
                }
                refs["failed_first_snapshot_preservation"] = {"retained": {"identity": _pin(90)}}
                records[k]["source_sha256"] = {"unrelated": _pin(90)["sha256"]}
            records[k]["references"] = refs
        original = "original_b2a_acceptance_audit" if activity else "original_b1_acceptance_audit"
        records[handoff]["references"][original] = _pin(acceptance)

    for k in (82, 85, 88):
        records[k] = {
            "correctness_gate_references": _gates(80, 83, 87),
            "prospective_source_input_freeze": _pin(86),
        }
    for k in (82, 85):
        records[k]["result_identity"] = _pin(84)
    records[88]["observations"] = [
        {"summary": {"operation_identity": _pin(k), "operation": deepcopy(records[k])}}
        for k in (82, 85)
    ]
    for k in (78, 79):
        records[k]["current_output_files"] = {
            key: {"operation.json": _pin(op), "findings.result.json": _pin(84)}
            for key, op in (("x", 82), ("y", 85))
        }
    records[78].update(
        actual_derivation_receipt=_pin(88),
        prospective_source_input_freeze=_pin(86),
        requirements_and_evidence={
            **{f"item-{k}": _pin(k) for k in (80, 84, 86, 88)},
            "related_331_test_gate_and_zero_skips": _pin(83),
            "ruff_four_file_format_mypy490_diff_quality_gate": _pin(87),
        },
    )
    records[79]["references"] = {
        "actual_derivation_receipt": _pin(88),
        "correctness_gates": _gates(80, 83, 87),
        "original_acceptance_audit": _pin(78),
        "source_freeze": {"sha256": _pin(86)["sha256"]},
    }
    return ids, records


def test_all_three_pairs_bind_to_separate_saved_attempts() -> None:
    ids, records = _fixture()
    assert len(ids) == 39 and len(records) == 33
    verify_links(ids, records)


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_repeat",
        "reader_leak",
        "attempt_order",
        "repeat_omitted",
        "bool_size",
        "first_failure",
        "source_coincidence",
        "wrong_kind",
        "nested_gate",
        "unrelated_claim",
        "paired_bundle",
    ],
)
def test_rebound_or_lost_receipt_is_not_interchangeable(fault: str) -> None:
    ids, records = _fixture()
    if fault == "wrong_repeat":
        ids[71] = _pin(761)
    elif fault == "reader_leak":
        records[81] = {}
    elif fault == "attempt_order":
        records[65]["operations"].reverse()
    elif fault == "repeat_omitted":
        records[89]["operations"][1]["operation"]["operation_identity"] = _pin(102)
    elif fault == "bool_size":
        records[96]["audit"]["identity"]["byte_count"] = True
    elif fault == "first_failure":
        records[68]["references"]["preserved_source_preflight_failures"]["b"]["identity"] = _pin(72)
    elif fault == "source_coincidence":
        records[91]["references"]["failed_first_snapshot_preservation"] = {}
    elif fault == "wrong_kind":
        checks = records[94]["references"]["failed_first_checks"]
        checks["p612-development-findings-new-checks.json"] = _pin(92)
    elif fault == "nested_gate":
        operation = records[88]["observations"][1]["summary"]["operation"]
        operation["correctness_gate_references"]["related"] = _pin(80)
    elif fault == "unrelated_claim":
        records[78]["requirements_and_evidence"]["item-84"] = _pin(83)
    elif fault == "paired_bundle":
        records[79]["current_output_files"]["y"]["operation.json"] = _pin(82)
    else:
        raise AssertionError("unknown synthetic mutation")
    with pytest.raises(ValueError):
        verify_links(ids, records)
