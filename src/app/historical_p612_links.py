"""Check saved P6.12 links by field against registered identities, without reading results."""

from collections.abc import Iterable
import re
from typing import Any

_Row = dict[str, Any]
_Records = dict[int, _Row]
_Results = ((71, 77), (81, 84), (97, 103))
_GATES = ("new", "related", "static")


def _check(condition: bool) -> None:
    if not condition:
        raise ValueError("saved P6.12 receipt link differs")


def _register(ids: _Records, records: _Records) -> None:
    # docs/derived-reports.md, rows 65–103. The two paths in each pair are
    # distinct publications of the same result. Neither body belongs here.
    expected = set(range(65, 104))
    results = {position for pair in _Results for position in pair}
    for values, positions in ((ids, expected), (records, expected - results)):
        _check(type(values) is dict and values.keys() == positions)
        _check(all(type(key) is int and type(row) is dict for key, row in values.items()))
    for pin in ids.values():
        size, digest = pin["byte_count"], pin["sha256"]
        _check(type(size) is int and size > 0)
        _check(type(digest) is str and re.fullmatch("[0-9a-f]{64}", digest) is not None)
    # Only the three publication pairs have matching registered identities.
    _check(len({pin["sha256"] for pin in ids.values()}) == len(ids) - len(_Results))
    for left, right in _Results:
        _check(ids[left]["sha256"] == ids[right]["sha256"])
        _check(ids[left]["byte_count"] == ids[right]["byte_count"])


def _bind(ids: _Records, claim: _Row, position: int) -> None:
    expected = ids[position]
    _check(type(claim) is dict and claim["sha256"] == expected["sha256"])
    if "byte_count" in claim:
        count = claim["byte_count"]
        _check(type(count) is int and count == expected["byte_count"])


def _coverage(ids: _Records, values: Iterable[Any], *positions: int) -> None:
    # Labels in these maps can be private file names. Compare the set of saved
    # references at this depth only, leaving unrelated, unregistered files alone.
    expected = {ids[i]["sha256"]: i for i in positions}
    registered = {pin["sha256"] for pin in ids.values()}
    seen: set[str] = set()
    for entry in values:
        if type(entry) is dict and "sha256" in entry:
            digest = entry["sha256"]
            if digest in registered:
                _check(digest in expected)
                _bind(ids, entry, expected[digest])
                seen.add(digest)
    _check(seen == set(expected))


def _gates(ids: _Records, claims: _Row, positions: tuple[int, int, int]) -> None:
    for name, index in zip(_GATES, positions, strict=True):
        _bind(ids, claims[name], index)


def _failed_checks(ids: _Records, references: _Row, activity: bool) -> None:
    # An equal digest in a source map cannot stand in for a failure reference.
    # The original row 99 freeze stays catalogued; only the v2 freeze is linked.
    if activity:
        failures = references["preserved_source_preflight_failures"]
        claims = (item.get("identity") for item in failures.values() if type(item) is dict)
        _coverage(ids, claims, 72, 73)
    else:
        failed = references["failed_first_checks"]
        _bind(ids, failed["p612-development-findings-new-checks.json"], 93)
        _bind(ids, failed["p612-development-findings-static-checks.json"], 101)
        snapshots = references["failed_first_snapshot_preservation"]
        claims = (item.get("identity") for item in snapshots.values() if type(item) is dict)
        _coverage(ids, claims, 90)


def _phase(
    ids: _Records,
    records: _Records,
    *,
    activity: bool,
    validation: int,
    acceptance: int,
    handoff: int,
    operations: tuple[int, int],
    result: int,
    freeze: int,
    checks: tuple[int, int, int],
) -> None:
    for index in operations:
        operation = records[index]
        _bind(ids, operation["prospective_freeze_identity"], freeze)
        output = operation["whole_output_identity"] if activity else operation["audit"]["identity"]
        _bind(ids, output, result)

    receipt, audit, close = records[validation], records[acceptance], records[handoff]
    _gates(ids, receipt["correctness_records"], checks)
    _bind(ids, receipt["prospective_freeze_identity"], freeze)
    # Validation wraps the child summary. Acceptance flattens the operation
    # and the development audit uses a different saved output field.
    for index, item, accepted in zip(
        operations, receipt["operations"], audit["operations"], strict=True
    ):
        saved = item["operation"]
        _bind(ids, saved["operation_identity"], index)
        _bind(ids, saved["output_identity"], result)
        _bind(ids, accepted["operation_identity"], index)
        _bind(ids, accepted["output_identity" if activity else "whole_output_identity"], result)

    for record in (audit, close):
        references = record["references"]
        _bind(ids, references["actual_receipt"], validation)
        _bind(ids, references["prospective_freeze"], freeze)
        _gates(ids, references["correctness_records"], checks)
        _failed_checks(ids, references, activity)
    audit_key = "original_b2a_acceptance_audit" if activity else "original_b1_acceptance_audit"
    _bind(ids, close["references"][audit_key], acceptance)
    _coverage(ids, close["current_output_files"].values(), *operations, result)


def _findings(ids: _Records, records: _Records) -> None:
    gates = (80, 83, 87)
    receipt, audit, close = records[88], records[78], records[79]
    _gates(ids, receipt["correctness_gate_references"], gates)
    _bind(ids, receipt["prospective_source_input_freeze"], 86)
    for index, item in zip((82, 85), receipt["observations"], strict=True):
        summary = item["summary"]
        _bind(ids, summary["operation_identity"], index)
        for operation in (records[index], summary["operation"]):
            _bind(ids, operation["result_identity"], 84)
            _bind(ids, operation["prospective_source_input_freeze"], 86)
            _gates(ids, operation["correctness_gate_references"], gates)

    for record in (audit, close):
        bundles = [item for item in record["current_output_files"].values() if type(item) is dict]
        _coverage(ids, (item.get("operation.json") for item in bundles), 82, 85)
        _coverage(ids, (item.get("findings.result.json") for item in bundles), 84)
    _bind(ids, audit["actual_derivation_receipt"], 88)
    _bind(ids, audit["prospective_source_input_freeze"], 86)
    evidence = audit["requirements_and_evidence"]
    _coverage(ids, evidence.values(), 80, 83, 84, 86, 87, 88)
    _bind(ids, evidence["related_331_test_gate_and_zero_skips"], 83)
    _bind(ids, evidence["ruff_four_file_format_mypy490_diff_quality_gate"], 87)
    references = close["references"]
    _bind(ids, references["actual_derivation_receipt"], 88)
    _bind(ids, references["original_acceptance_audit"], 78)
    _bind(ids, references["source_freeze"], 86)
    _gates(ids, references["correctness_gates"], gates)


def verify_links(ids: _Records, records: _Records) -> None:
    """Verify only the saved publication links; no completion or execution is inferred."""
    try:
        _register(ids, records)
        _findings(ids, records)
        _phase(
            ids,
            records,
            activity=True,
            validation=65,
            acceptance=68,
            handoff=66,
            operations=(76, 70),
            result=77,
            freeze=74,
            checks=(67, 69, 75),
        )
        _phase(
            ids,
            records,
            activity=False,
            validation=89,
            acceptance=94,
            handoff=91,
            operations=(102, 96),
            result=103,
            freeze=98,
            checks=(92, 95, 100),
        )
    except (LookupError, AttributeError, TypeError, ValueError):
        raise ValueError("invalid historical P6.12 reference") from None
