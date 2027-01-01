"""Reconcile the public register and guides with the complete in-memory CSV."""

from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
import re

from derived_report_reference import evidence
import pytest

from scripts.derived_report_tables import render_csv
from src.app.historical_derived_reports import project

DOCS = Path(__file__).resolve().parents[1] / "docs"
RUN = "artifacts/runs/"
CSV_SHA256 = "20f95d749108cc3ddab7aa60073ae2a47272f89252d10de274ebb574ed488805"
AUDITS_WITHOUT_DOTTED_SUFFIX = {
    RUN + "p612-confirmation-activity-original-b2a-acceptance-audit.json",
    RUN + "p612-confirmation-findings-acceptance-audit.json",
    RUN + "p612-development-findings-original-b1-acceptance-audit.json",
    RUN + "p67-pilot-audit-first-attempt-preservation.json",
    RUN + "p67-pilot-audit-first-attempt/p67-pilot-audit-operation-v2.json",
    RUN + "p67-pilot-audit-operation-v2.json",
    RUN + "p67-pilot-audit-operation-v3.json",
    RUN + "p67-precision-audit-operation-v2.json",
    RUN + "p67-precision-audit-validation-v2.json",
}
HEADER = [
    "row",
    "path",
    "bytes",
    "sha256",
    "family",
    "origin_kind",
    "role",
    "publication",
    "primary",
    "matching_rows",
]


def _primary() -> dict[str, str]:
    guide = (DOCS / "derived-report-pairs.md").read_text(encoding="utf-8")
    pairs = guide.split("## Match the primary reports\n", 1)[1].split("## Why two views", 1)[0]
    groups = pairs.split("### ")[1:]
    assert len(groups) == 11
    public = {}
    for group in groups:
        accepted, repeat = re.findall(r"^- `([^`]+\.json)`$", group, flags=re.MULTILINE)
        public[RUN + accepted] = "accepted"
        public[RUN + repeat] = "repeat"
    assert len(public) == 22
    return public


def _exceptions() -> dict[str, str]:
    guide = (DOCS / "derived-report-exceptions.md").read_text(encoding="utf-8")
    section = guide.split("## Publication lookup\n", 1)[1].split("\n## ", 1)[0]
    entries = re.findall(
        r"^\| `(artifacts/runs/[^`]+)` \| (failed|timeout) \|$", section, flags=re.MULTILINE
    )
    assert len(entries) == len(dict(entries)) == 27
    assert Counter(label for _, label in entries) == {"timeout": 5, "failed": 22}
    return dict(entries)


def _result_companions() -> set[str]:
    # The publication guide distinguishes the earlier pure results from the accepted v2
    # pair. The interrupted result also keeps its result role and its own timeout status.
    return {
        RUN + "p610-outcome-cost-pure/outcome-costs.result.json",
        RUN + "p610-outcome-cost-pure-repeat/outcome-costs.result.json",
        RUN + "p610-outcome-costs/outcome-costs.result.json",
    }


def test_publication_csv_matches_all_registered_roles_and_byte_groups() -> None:
    plan, records = evidence()
    public = _primary()
    exceptions = _exceptions()
    assert public.keys().isdisjoint(exceptions)
    assert public.keys() <= plan.keys()
    assert list(exceptions) == [
        record["path"] for record in records if record["path"] in exceptions
    ]
    companions = _result_companions()
    assert companions.isdisjoint(public)
    assert companions.issubset(plan)
    assert exceptions[RUN + "p610-outcome-costs/outcome-costs.result.json"] == "timeout"

    table = render_csv(project(plan))
    raw = table.encode("utf-8")
    assert len(raw) == 40_295
    assert sha256(raw).hexdigest() == CSV_SHA256
    reader = csv.DictReader(StringIO(table, newline=""), strict=True)
    assert reader.fieldnames == HEADER
    rows = list(reader)
    assert len(rows) == len(records) == 190
    assert [row["path"] for row in rows] == [record["path"] for record in records]

    # Register tags decide audit, request and journal roles. Body membership comes
    # from the guides, including the two direct cost-join files with plain JSON names.
    tags = {
        "saved_audit_with_possible_upstream_assertions": "audit",
        "saved_request_declaration": "request",
        "saved_journal_assertions": "journal",
        "saved_result_or_observation": "support",
    }
    for index, (row, record) in enumerate(zip(rows, records, strict=True)):
        path = record["path"]
        (family,) = record["publication_ids"]
        identity = record["identity"]
        origin = record["original_saved_metadata"]["origin_kind"]
        role = tags[origin]
        if path in public or path in companions:
            assert origin == "saved_result_or_observation"
            role = "result"
        matches = [
            str(position)
            for position, other in enumerate(records)
            if other["path"] != path and other["identity"] == identity
        ]
        assert row == {
            "row": str(index),
            "path": path,
            "bytes": str(identity["byte_count"]),
            "sha256": identity["sha256"],
            "family": family,
            "origin_kind": origin,
            "role": role,
            "publication": public.get(path, exceptions.get(path, "support")),
            "primary": "yes" if path in public else "no",
            "matching_rows": " ".join(matches),
        }
    assert Counter(row["role"] for row in rows) == {
        "result": 25,
        "request": 11,
        "audit": 20,
        "journal": 4,
        "support": 130,
    }
    assert rows[68]["path"] == RUN + "p612-confirmation-activity-original-b2a-acceptance-audit.json"
    assert {
        row["path"]
        for row in rows
        if row["role"] == "audit" and not row["path"].endswith(".audit.json")
    } == AUDITS_WITHOUT_DOTTED_SUFFIX


@pytest.mark.parametrize("fault", ["path", "order"])
def test_reject_drift_even_with_unchanged_identity_multiset(fault: str) -> None:
    plan, _ = evidence()
    if fault == "path":
        plan = {
            name.upper() if i == 68 else name: pin for i, (name, pin) in enumerate(plan.items())
        }
    else:
        items = list(plan.items())
        items[67], items[68] = items[68], items[67]
        plan = dict(items)
    with pytest.raises(ValueError):
        project(plan)
