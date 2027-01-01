"""P9.5b checks of tracked publication metadata. Run names below are strings only."""

from collections import Counter
import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
REGISTER = "constraints/published-run-environments-2026-10-06.publications.json"
FAMILY = "derived-outcome-costs"
PREFIX = "artifacts/runs/p610-outcome-cost"
PURE = PREFIX + "-pure"
TIMEOUT = PREFIX + "s"
REPAIRED = TIMEOUT + "-v2"
TEXT = "outcome-costs.md"
RESULT = "outcome-costs.result.json"
JSON_PARTS = {
    "request": "outcome-costs.request.json",
    "result": RESULT,
    "audit": "outcome-costs.audit.json",
}
Metadata = dict[str, Any]


def _metadata(name: str) -> Metadata:
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def _registered_assertions() -> dict[str, int]:
    """Number of saved dependency assertions at each path, including nested ones."""
    counts = {
        PREFIX + "-input-inspection.json": 0,
        PREFIX + "-presentation-source.json": 0,
        PREFIX + "-presentation-correctness-validation.json": 0,
        PREFIX + "-presentation-validation.json": 0,
        PREFIX + "-presentation-handoff-validation.json": 8,
        f"{PURE}/{RESULT}": 0,
        f"{PURE}-repeat/{RESULT}": 0,
        TIMEOUT + "-source.json": 14,
        TIMEOUT + "-correctness-validation.json": 0,
        TIMEOUT + "-validation-timeout.json": 0,
        TIMEOUT + "-timeout-preservation.json": 0,
        REPAIRED + "-source.json": 14,
        REPAIRED + "-correctness-validation.json": 0,
        REPAIRED + "-validation.json": 8,
        REPAIRED + "-handoff-validation.json": 32,
    }
    # The occupied first result has assertions too. They confer no terminal status.
    for directory in (TIMEOUT, REPAIRED, REPAIRED + "-repeat"):
        counts[f"{directory}/{JSON_PARTS['request']}"] = 14
        counts[f"{directory}/{RESULT}"] = 12
        counts[f"{directory}/{JSON_PARTS['audit']}"] = 12
    for directory in (REPAIRED, REPAIRED + "-repeat"):
        counts[directory + "/publication.trace.jsonl"] = 0
        counts[directory + "/independent-readback.trace.jsonl"] = 0
    return counts


@pytest.fixture(scope="module")
def register() -> Metadata:
    return _metadata(REGISTER)


def _members(register: Metadata) -> dict[str, Metadata]:
    expected = _registered_assertions()
    (family,) = [item for item in register["publications"] if item["id"] == FAMILY]
    assert family["document"] == "docs/p610-outcome-cost-presentation.md"
    assert family["prefixes"] == [PREFIX]
    assert family["paths"] == []
    assert family["explicit_absent_original_paths"] == []
    assert family["missing_originals_without_known_filenames"] == []
    assert Counter(family["original_paths"]) == Counter(expected.keys())

    # Reconcile the reverse membership before indexing. Duplicates cannot
    # vanish into a dictionary and no extra member may hide outside the prefix.
    records = [
        row
        for row in register["records"]
        if row["path"].startswith(PREFIX) or FAMILY in row["publication_ids"]
    ]
    assert Counter(row["path"] for row in records) == Counter(expected.keys())
    for row in records:
        path = row["path"]
        metadata = row["original_saved_metadata"]
        assert row["publication_ids"] == [FAMILY], path
        assert metadata["path"] == path, path
        assert metadata["identity"] == row["identity"], path
        assert len(metadata["exact_saved_dependency_assertions"]) == expected[path], path
        assert metadata["original_dependency_assertions_present"] is (expected[path] > 0), path
    return {row["path"]: row["identity"] for row in records}


def test_register_counts_are_files_and_files_with_saved_assertions(register: Metadata) -> None:
    members = _members(register)
    counts = _registered_assertions()
    total = len(members)
    with_assertions = sum(value > 0 for value in counts.values())
    assert (total, with_assertions) == (28, 14)
    guide = (ROOT / "docs/published-experiment-register.md").read_text(encoding="utf-8")
    (row,) = [line for line in guide.splitlines() if line.startswith(f"| `{FAMILY}`")]
    assert f"| {total} / {with_assertions} |" in row
    assert (
        "Nested upstream environment assertions never become the enclosing report environment."
        in row
    )
    assert "Saved files / files with version assertions" in guide


def _pure_and_trace_pins(members: dict[str, Metadata], guide: str) -> None:
    # The original pure receipts are paired with citations in both directions.
    for suffix in (
        "input-inspection",
        "presentation-source",
        "presentation-correctness-validation",
        "presentation-validation",
        "presentation-handoff-validation",
    ):
        path = f"{PREFIX}-{suffix}.json"
        identity = members[path]
        pin = f"**{identity['byte_count']:,} bytes**, SHA `{identity['sha256']}`"
        if suffix == "presentation-correctness-validation":
            assert f"{pin} at `{path}`" in guide
        else:
            assert any(f"`{path}`{separator}{pin}" in guide for separator in (", ", ": ", " is "))
    for directory in (PURE, PURE + "-repeat"):
        identity = members[f"{directory}/{RESULT}"]
        assert f"| {RESULT} | {identity['byte_count']:,} | {identity['sha256']} |" in guide

    # The guide reports operations without the four individual trace pins.
    # These are metadata from register blob 5e60a55791f8ad21e1687b1468428e2687cb29c2.
    for directory, publication, readback in (
        (
            REPAIRED,
            (5354, "2ea79771f7cf0db7bf01b437f19e0b7886ef65b197bf674cd65de6afaf2289e4"),
            (5350, "2e64b3573d96d6ca91c6bbd0fed3ffa4e5e16e96d3bb1468af5c5547d3722728"),
        ),
        (
            REPAIRED + "-repeat",
            (5359, "214751a55d206508faba4efa1792190be6d5cc1f73b22dfc57e9cdff6eb0915b"),
            (5362, "c04fa1f6d1195bf9566a7b7492b7a6cf27d30af05ec8fcb256ebc6fb62423979"),
        ),
    ):
        for role, (size, digest) in (
            ("publication", publication),
            ("independent-readback", readback),
        ):
            assert members[f"{directory}/{role}.trace.jsonl"] == {
                "byte_count": size,
                "sha256": digest,
            }


def _downstream(members: dict[str, Metadata], inputs: Metadata, publication: Metadata) -> None:
    # Roles shared with P6.12: 8 receipts, 3 occupied JSON parts, 2 x 3 repaired JSON parts.
    saved = inputs["records"]
    historical = {path for path in members if path.startswith(TIMEOUT) and path in saved}
    assert len(historical) == 11
    for path in historical:
        assert saved[path] == members[path], path

    partial = inputs["failure_groups"]["p610_timeout"]["partial_parts"]
    for name in JSON_PARTS.values():
        assert partial[name] == f"{TIMEOUT}/{name}"
    assert set(partial.values()) & members.keys() == {
        f"{TIMEOUT}/{name}" for name in JSON_PARTS.values()
    }
    bundles = [
        bundle for bundle in publication["current_bundles"] if bundle["kind"] == "outcome_costs"
    ]
    assert sorted(bundle["directory"] for bundle in bundles) == [REPAIRED, REPAIRED + "-repeat"]
    reconciled = historical.copy()
    for bundle in bundles:
        directory = bundle["directory"]
        for role, name in JSON_PARTS.items():
            path = f"{directory}/{name}"
            assert bundle["parts"][role] == {"path": path, "identity": members[path]}
            reconciled.add(path)
        assert bundle["parts"]["markdown"]["path"] == f"{directory}/{TEXT}"
    assert len(reconciled) == 17
    assert members.keys() - reconciled == {
        path for path in members if path.startswith(PREFIX + "-") or path.endswith(".trace.jsonl")
    }
    # The occupied claim, the views, and the preserved snapshots are companions.
    assert partial["outcome-costs.claim"] == f"{TIMEOUT}/outcome-costs.claim"
    assert partial[TEXT] == f"{TIMEOUT}/{TEXT}"
    snapshots = {path for path in saved if path.startswith(TIMEOUT + "-attempt-v1-source/")}
    assert len(snapshots) == 11
    acceptance = "artifacts/runs/p610-original-acceptance-audit.json"
    assert acceptance in saved
    companions = {
        acceptance,
        partial["outcome-costs.claim"],
        *snapshots,
        *(f"{directory}/{TEXT}" for directory in (TIMEOUT, REPAIRED, REPAIRED + "-repeat")),
    }
    assert companions.isdisjoint(members)


def _guide() -> str:
    return " ".join(
        (ROOT / "docs/p610-outcome-cost-presentation.md").read_text(encoding="utf-8").split()
    )


def test_saved_identities_reconcile_with_the_guide_and_later_catalogs(register: Metadata) -> None:
    members = _members(register)
    _pure_and_trace_pins(members, _guide())
    _downstream(
        members,
        _metadata("src/config/p612_findings_inputs.json"),
        _metadata("src/config/p612_findings_publication.json"),
    )


@pytest.mark.parametrize(
    "replacement",
    [
        f"{PURE}/{RESULT}",
        f"{REPAIRED}-repeat/{TEXT}",
        f"{TIMEOUT}/outcome-costs.claim",
        REPAIRED + "-repeat/publication.trace.jsonl",
    ],
)
def test_count_preserving_trace_replacement_is_rejected(
    register: Metadata, replacement: str
) -> None:
    (original,) = [item for item in register["publications"] if item["id"] == FAMILY]
    removed = REPAIRED + "-repeat/independent-readback.trace.jsonl"
    paths = [replacement if path == removed else path for path in original["original_paths"]]
    with pytest.raises(AssertionError):
        _members({**register, "publications": [{**original, "original_paths": paths}]})


def test_saved_versions_cannot_move_to_an_unrelated_role(register: Metadata) -> None:
    rows = list(register["records"])
    by_path = {item["path"]: item["original_saved_metadata"] for item in rows}
    pure, occupied = f"{PURE}/{RESULT}", f"{TIMEOUT}/{RESULT}"
    for index, row in enumerate(rows):
        if row["path"] in (pure, occupied):
            original = by_path[row["path"]]
            other = by_path[occupied if row["path"] == pure else pure]
            switched = {
                **original,
                "original_dependency_assertions_present": other[
                    "original_dependency_assertions_present"
                ],
                "exact_saved_dependency_assertions": other["exact_saved_dependency_assertions"],
            }
            rows[index] = {**row, "original_saved_metadata": switched}
    with pytest.raises(AssertionError):
        _members({**register, "records": rows})


@pytest.mark.parametrize("change", ["duplicate", "orphan", "other-family", "nested-identity"])
def test_reverse_register_requires_each_original_role_once(register: Metadata, change: str) -> None:
    path = f"{TIMEOUT}/{RESULT}"
    records = [row for row in register["records"] if row["path"] != path]
    (original,) = [row for row in register["records"] if row["path"] == path]
    if change == "duplicate":
        records.extend([original, original])
    elif change == "orphan":
        records.append({**original, "publication_ids": []})
    elif change == "other-family":
        records.extend(
            [original, {**original, "path": "artifacts/runs/p610-original-acceptance-audit.json"}]
        )
    else:
        records.append({**original, "identity": _members(register)[f"{REPAIRED}/{RESULT}"]})
    with pytest.raises(AssertionError):
        _members({**register, "records": records})


@pytest.mark.parametrize("role", ["publication", "independent-readback"])
def test_repeat_cannot_reuse_a_primary_trace(register: Metadata, role: str) -> None:
    members = _members(register)
    members[f"{REPAIRED}-repeat/{role}.trace.jsonl"] = members[f"{REPAIRED}/{role}.trace.jsonl"]
    with pytest.raises(AssertionError):
        _pure_and_trace_pins(members, _guide())


@pytest.mark.parametrize("directory", [TIMEOUT, REPAIRED, REPAIRED + "-repeat"])
def test_attempt_result_cannot_change_without_its_other_pin(
    register: Metadata, directory: str
) -> None:
    members = _members(register)
    other = REPAIRED if directory == TIMEOUT else TIMEOUT
    members[f"{directory}/{RESULT}"] = members[f"{other}/{RESULT}"]
    with pytest.raises(AssertionError):
        _downstream(
            members,
            _metadata("src/config/p612_findings_inputs.json"),
            _metadata("src/config/p612_findings_publication.json"),
        )


@pytest.mark.parametrize(
    "path",
    [
        f"{PURE}/{RESULT}",
        f"{PURE}-repeat/{RESULT}",
        PREFIX + "-presentation-correctness-validation.json",
        PREFIX + "-presentation-handoff-validation.json",
    ],
)
def test_pure_metadata_must_keep_its_own_guide_identity(register: Metadata, path: str) -> None:
    members = _members(register)
    members[path] = members[f"{REPAIRED}/{RESULT}"]
    with pytest.raises(AssertionError):
        _pure_and_trace_pins(members, _guide())
