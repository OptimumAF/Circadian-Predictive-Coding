"""Synthetic publication identities. Paths are labels and never opened."""

import pytest

from src.app import historical_derived_reports as reports

Plan = dict[str, tuple[int, str, str, str]]
ROOT = "artifacts/runs/"
COST = "derived-outcome-costs"
JOIN = "derived-cost-join"
ACTIVITY = "derived-confirmation-activity"
OBSERVATION = "saved_result_or_observation"
AUDIT = "saved_audit_with_possible_upstream_assertions"
REQUEST = "saved_request_declaration"
JOURNAL = "saved_journal_assertions"
STEM = ROOT + "p610-outcome-costs"
RESULT = STEM + "-v2/outcome-costs.result.json"
REPEAT = STEM + "-v2-repeat/outcome-costs.result.json"
PURE = ROOT + "p610-outcome-cost-pure/outcome-costs.result.json"
TIMEOUT = STEM + "/outcome-costs.result.json"
FAILED = ROOT + "p612-confirmation-activity-source-preflight-failure.json"
JOINED = ROOT + "p611-confirmation-costs.json"
JOINED_REPEAT = ROOT + "p611-confirmation-costs-repeat.json"
GUARD = STEM + "-v2/outcome-costs.audit.json"
DECLARATION = STEM + "-v2/outcome-costs.request.json"
TRACE = STEM + "-v2/publication.trace.jsonl"
SOURCE = STEM + "-v2-source.json"
SECOND_SOURCE = ROOT + "p611-confirmation-cost-source.json"


@pytest.fixture
def plan(monkeypatch: pytest.MonkeyPatch) -> Plan:
    # Keep declared path shapes, shorten the inventory, invent all sizes and digests.
    # Repeat precedes original in these register entries, independent of publication order.
    entries = {
        PURE: (31, "a" * 64, COST, OBSERVATION),
        TIMEOUT: (31, "a" * 64, COST, OBSERVATION),
        SOURCE: (17, "b" * 64, COST, OBSERVATION),
        REPEAT: (31, "a" * 64, COST, OBSERVATION),
        GUARD: (7, "c" * 64, COST, AUDIT),
        DECLARATION: (8, "d" * 64, COST, REQUEST),
        RESULT: (31, "a" * 64, COST, OBSERVATION),
        TRACE: (9, "e" * 64, COST, JOURNAL),
        SECOND_SOURCE: (17, "b" * 64, JOIN, OBSERVATION),
        JOINED_REPEAT: (31, "f" * 64, JOIN, OBSERVATION),
        JOINED: (31, "f" * 64, JOIN, OBSERVATION),
        FAILED: (12, "0" * 64, ACTIVITY, OBSERVATION),
    }
    members = {path: (family, tag) for path, (_, _, family, tag) in entries.items()}
    monkeypatch.setattr(reports, "_MEMBERS_SHA256", reports._membership(members))
    monkeypatch.setattr(reports, "_PRIMARY", {RESULT: REPEAT, JOINED: JOINED_REPEAT})
    monkeypatch.setattr(reports, "_EXCEPTIONS", {TIMEOUT: "timeout", FAILED: "failed"})
    return entries


def test_keep_support_and_unsuccessful_attempts_distinct_from_publications(plan: Plan) -> None:
    original = plan.copy()
    rows = reports.project(plan)
    assert plan == original
    assert [row["path"] for row in rows] == list(original)
    # Both repeated results for the accepted pairs are still separate registered paths.
    expected = {
        PURE: ("result", "support", False, [TIMEOUT, REPEAT, RESULT]),
        TIMEOUT: ("result", "timeout", False, [PURE, REPEAT, RESULT]),
        SOURCE: ("support", "support", False, [SECOND_SOURCE]),
        REPEAT: ("result", "repeat", True, [PURE, TIMEOUT, RESULT]),
        GUARD: ("audit", "support", False, []),
        DECLARATION: ("request", "support", False, []),
        RESULT: ("result", "accepted", True, [PURE, TIMEOUT, REPEAT]),
        TRACE: ("journal", "support", False, []),
        SECOND_SOURCE: ("support", "support", False, [SOURCE]),
        JOINED_REPEAT: ("result", "repeat", True, [JOINED]),
        JOINED: ("result", "accepted", True, [JOINED_REPEAT]),
        FAILED: ("support", "failed", False, []),
    }
    for row in rows:
        path = row["path"]
        size, digest, family, tag = original[path]
        role, publication, primary, matches = expected[path]
        assert row == {
            "path": path,
            "bytes": size,
            "sha256": digest,
            "family": family,
            "origin_kind": tag,
            "role": role,
            "publication": publication,
            "primary": primary,
            "matching_paths": matches,
        }
        assert row["primary"] is primary


@pytest.mark.parametrize(
    "fault",
    [
        "missing_support",
        "reordered",
        "path_substitution",
        "extra_family",
        "family_swap",
        "audit_as_result",
        "result_as_request",
        "repeat_drift",
        "size_alias",
        "boolean_size",
        "malformed_sha",
    ],
)
def test_refuse_changed_membership_or_byte_declarations(plan: Plan, fault: str) -> None:
    if fault == "missing_support":
        del plan[TRACE]
    elif fault == "reordered":
        plan = dict(reversed(plan.items()))
    elif fault == "path_substitution":
        plan = {path.upper() if path == GUARD else path: value for path, value in plan.items()}
    elif fault == "extra_family":
        plan[ROOT + "invented.json"] = (19, "7" * 64, "unregistered", OBSERVATION)
    elif fault == "family_swap":
        plan[SOURCE], plan[SECOND_SOURCE] = plan[SECOND_SOURCE], plan[SOURCE]
    elif fault == "audit_as_result":
        plan[GUARD] = (7, "c" * 64, COST, OBSERVATION)
    elif fault == "result_as_request":
        plan[REPEAT] = (31, "a" * 64, COST, REQUEST)
    elif fault == "repeat_drift":
        plan[JOINED_REPEAT] = (31, "9" * 64, JOIN, OBSERVATION)
    elif fault == "size_alias":
        plan[SECOND_SOURCE] = (18, "b" * 64, JOIN, OBSERVATION)
    elif fault == "boolean_size":
        plan[DECLARATION] = (True, "d" * 64, COST, REQUEST)
    elif fault == "malformed_sha":
        plan[FAILED] = (12, "z" * 64, ACTIVITY, OBSERVATION)
    with pytest.raises(ValueError):
        reports.project(plan)
