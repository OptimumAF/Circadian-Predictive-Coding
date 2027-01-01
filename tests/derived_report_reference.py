"""Independent expectations from public metadata. Run-relative labels are never opened."""

from collections import Counter
from hashlib import sha1
import json
from pathlib import Path
import re
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
_REGISTER = _ROOT / "constraints" / "published-run-environments-2026-10-06.publications.json"
_BLOB = "5e60a55791f8ad21e1687b1468428e2687cb29c2"
_GUIDE = _ROOT / "docs" / "derived-report-pairs.md"
Plan = dict[str, tuple[int, str, str, str]]
_Record = dict[str, Any]

# The eleven Partial entries of the dated presentation routes, in publication order.
# The two complete-findings families have their own acceptance history.
_COUNTS = {
    "derived-matrix": 11,
    "derived-resources": 11,
    "derived-retention-costs": 11,
    "derived-outcome-costs": 28,
    "derived-cost-join": 5,
    "derived-confirmation-report": 10,
    "derived-confirmation-findings": 11,
    "derived-development-findings": 15,
    "derived-confirmation-activity": 13,
    "derived-pilot-variability": 41,
    "derived-precision-feasibility": 34,
}
FAMILIES = tuple(_COUNTS)


def _register() -> _Record:
    """Check the original Git object before looking at its membership or saved roles."""
    raw = _REGISTER.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    assert raw == lf or raw == lf.replace(b"\n", b"\r\n")
    framed = f"blob {len(lf)}\0".encode("ascii") + lf
    assert sha1(framed, usedforsecurity=False).hexdigest() == _BLOB
    return json.loads(lf.decode("utf-8"))


def _owners(register: _Record) -> dict[str, str]:
    # The primary-pair guide selects publications. Never infer accepted paths from a suffix.
    guide = _GUIDE.read_text(encoding="utf-8")
    headings = re.findall(r"^### (derived-[a-z-]+)$", guide, re.MULTILINE)
    assert tuple(headings) == FAMILIES
    owners: dict[str, str] = {}
    for family in headings:
        (publication,) = [item for item in register["publications"] if item["id"] == family]
        assert publication["kind"] == "derived_report_or_metadata_publication"
        assert len(publication["original_paths"]) == _COUNTS[family]
        for path in publication["original_paths"]:
            assert path not in owners and path.startswith("artifacts/runs/")
            owners[path] = family
    return owners


def evidence() -> tuple[Plan, list[_Record]]:
    """Return fresh public register pins and their complete original records in record order."""
    register = _register()
    owners = _owners(register)
    records: list[_Record] = []
    expected: Plan = {}
    for record in register["records"]:
        path = record["path"]
        if path not in owners:
            assert not set(record["publication_ids"]).intersection(FAMILIES)
            continue
        family = owners[path]
        assert record["publication_ids"] == [family] and path not in expected
        saved = record["original_saved_metadata"]
        identity = record["identity"]
        assert saved["path"] == path and saved["identity"] == identity
        assert saved["analysis_key"] == identity["sha256"]
        expected[path] = (
            identity["byte_count"],
            identity["sha256"],
            family,
            saved["origin_kind"],
        )
        records.append(record)

    assert len(expected) == len(records) == 190
    assert expected.keys() == owners.keys()
    assert sum(pin[0] for pin in expected.values()) == 696_611_006
    assert max(pin[0] for pin in expected.values()) == 112_635_395
    assert Counter(pin[3] for pin in expected.values()) == {
        "saved_result_or_observation": 155,
        "saved_audit_with_possible_upstream_assertions": 20,
        "saved_request_declaration": 11,
        "saved_journal_assertions": 4,
    }
    return expected, records
