"""Reconcile saved P6.11 publication identities with their historical citations.

All run names are labels. Only tracked register metadata and guide text are read.
"""

from collections import Counter
import json
from pathlib import Path
from typing import Any, NamedTuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
REGISTER = "constraints/published-run-environments-2026-10-06.publications.json"
INDEX = "docs/published-experiment-register.md"
LOG = "docs/development-log.md"
HANDOFF = "p611-confirmation-cost-handoff-validation.json"
RUN_PREFIX = "artifacts/runs/"
TABLE = "| `{path}` | {size} | `{digest}` |"
REPORT_ROW = "| {relative} | {size} | {digest} |"
SOURCE = "`{path}`, {size} bytes, SHA `{digest}`"
Metadata = dict[str, Any]


class Member(NamedTuple):
    relative: str
    assertions: int = 0
    citation: str = TABLE
    source: str | None = None


class Family(NamedTuple):
    name: str
    prefix: str
    guide: str
    members: tuple[Member, ...]


COSTS = Family(
    "derived-cost-join",
    "p611-confirmation-cost",
    "docs/p611-confirmation-cost-join.md",
    (
        Member("p611-confirmation-cost-source.json", 2),
        Member("p611-confirmation-costs.json"),
        Member("p611-confirmation-costs-repeat.json"),
        Member("p611-confirmation-cost-validation.json"),
        Member(
            HANDOFF,
            citation="| {path} | {size} | {digest} |",
            source=LOG,
        ),
    ),
)
SHARED_RESULT = "| Both confirmation-report.result.json files | {size} | {digest} |"
REPORT = Family(
    "derived-confirmation-report",
    "p611-confirmation-report",
    "docs/p611-confirmation-report.md",
    (
        Member("p611-confirmation-report-source.json", 2, SOURCE),
        Member(
            "p611-confirmation-report-cost-input.json",
            0,
            "The compact original cost input is {size} bytes, SHA `{digest}`",
        ),
        Member("p611-confirmation-report/confirmation-report.request.json", 2, REPORT_ROW),
        Member("p611-confirmation-report-repeat/confirmation-report.request.json", 2, REPORT_ROW),
        Member("p611-confirmation-report/confirmation-report.result.json", 4, SHARED_RESULT),
        Member("p611-confirmation-report-repeat/confirmation-report.result.json", 4, SHARED_RESULT),
        Member("p611-confirmation-report/confirmation-report.audit.json", 0, REPORT_ROW),
        Member("p611-confirmation-report-repeat/confirmation-report.audit.json", 0, REPORT_ROW),
        Member("p611-confirmation-report-validation.json", 0, REPORT_ROW),
        Member("p611-confirmation-report-handoff-validation.json", 0, SOURCE),
    ),
)


def _prose(name: str) -> str:
    return " ".join((ROOT / name).read_text(encoding="utf-8").split())


@pytest.fixture(scope="module")
def register() -> Metadata:
    return json.loads((ROOT / REGISTER).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def guides() -> dict[str, str]:
    pages = {name: _prose(name) for name in (COSTS.guide, REPORT.guide, INDEX)}
    # The cost handoff has one historical log row outside the two family guides.
    with (ROOT / LOG).open(encoding="utf-8") as log:
        (citation,) = [line for line in log if HANDOFF in line]
    pages[LOG] = citation
    return pages


def _reconcile(family: Family, register: Metadata, guides: dict[str, str]) -> dict[str, Metadata]:
    (publication,) = [item for item in register["publications"] if item["id"] == family.name]
    assert publication["document"] == family.guide
    prefix = RUN_PREFIX + family.prefix
    assert publication["prefixes"] == [prefix]
    assert publication["paths"] == []
    assert publication["explicit_absent_original_paths"] == []
    assert publication["missing_originals_without_known_filenames"] == []
    roles = {RUN_PREFIX + member.relative: member for member in family.members}
    assert len(roles) == len(family.members)
    assert Counter(publication["original_paths"]) == Counter(roles.keys())
    records = [
        row
        for row in register["records"]
        if family.name in row["publication_ids"] or row["path"].startswith(prefix)
    ]
    assert Counter(record["path"] for record in records) == Counter(roles.keys())
    identities = {}
    for record in records:
        path = record["path"]
        role = roles[path]
        assert record["publication_ids"] == [family.name], path
        saved = record["original_saved_metadata"]
        assert saved["path"] == path, path
        assert len(saved["exact_saved_dependency_assertions"]) == role.assertions, path
        assert saved["original_dependency_assertions_present"] is (role.assertions > 0), path
        identity = record["identity"]
        assert saved["identity"] == identity, path
        citation = role.citation.format(
            path=path,
            relative=role.relative,
            size=f"{identity['byte_count']:,}",
            digest=identity["sha256"],
        )
        source = role.source or family.guide
        assert guides[source].count(citation) == 1, path
        identities[role.relative] = identity

    # The second count means files with assertions, including nested ones.
    guide = guides[INDEX]
    files_with_assertions = sum(member.assertions > 0 for member in family.members)
    label = f"| `{family.name}`"
    assert guide.count(label) == 1
    row = guide.split(label)[1].split(" | `", 1)[0]
    assert (
        f"[{family.guide}]({Path(family.guide).name}), original line 1 | {len(roles)} / {files_with_assertions} |"
        in row
    )
    assert "not new training or independent seeds." in row
    assert (
        "Nested upstream environment assertions never become the enclosing report environment."
        in row
    )
    return identities


@pytest.mark.parametrize("family", [COSTS, REPORT], ids=lambda family: family.name)
def test_exact_path_and_guide_coverage(
    family: Family, register: Metadata, guides: dict[str, str]
) -> None:
    _reconcile(family, register, guides)


def _cost_links(
    costs: dict[str, Metadata], reports: dict[str, Metadata], cost_guide: str, report_guide: str
) -> None:
    whole = costs["p611-confirmation-costs.json"]
    assert costs["p611-confirmation-costs-repeat.json"] == whole
    # One projection inside an envelope has a separate citation and no family member path.
    projection = "42bbe9049ddd863cf8daa7cca0dc4d62bd26ba9f1be5f7ae05be300107e27868"
    assert f"| Standalone complete cost projection | 103,705,403 | `{projection}` |" in cost_guide
    assert (
        f"All 60 shared proof contexts retain exact pointers into both {whole['byte_count']:,}-byte "
        f"original cost artifacts at SHA `{whole['sha256'][:8]}...{whole['sha256'][-5:]}`; "
        f"standalone projection is `{projection[:8]}...{projection[-5:]}`."
    ) in report_guide
    compact = reports["p611-confirmation-report-cost-input.json"]
    assert compact["byte_count"] < 103_705_403 < whole["byte_count"]
    assert len({compact["sha256"], projection, whole["sha256"]}) == 3

    # Only the JSON report displays one common citation for two path roles.
    for role in ("result", "audit", "request"):
        part = f"/confirmation-report.{role}.json"
        primary, repeat = reports[REPORT.prefix + part], reports[REPORT.prefix + "-repeat" + part]
        assert (primary["sha256"] == repeat["sha256"]) is (role == "result")
        assert (primary["byte_count"] == repeat["byte_count"]) is (role == "result")


def _scope(cost_guide: str, report_guide: str) -> None:
    for claim in (
        "560 unique complete cost keys, 60 contexts and 1,680 checkpoint cost rows.",
        "Work is 13,440 wake + 1,724 applied replay + 46 rejected-executed replay = 15,210 actual updates;",
        "shared retained array bytes before copies remain 46,080.",
        "No per-arm time, RSS or FLOP estimate is created.",
    ):
        assert claim in cost_guide
    for claim in (
        "All 560 cells and 1,680 endpoints succeeded.",
        "The two undefined retention observations are schedule seed 233 / pc_12_no_sleep and parent seed 373 / pc_13_off.",
        "unmeasured per-arm wall/RSS/guard durations.",
        "raw unclipped intervals.",
        "All 626 vectors / 6,260 planned seed observations and all 116 primary statements remain present.",
        "each retains its raw endpoints and `zero_a_after_a` reason.",
        "Model-based interval assumptions and the planned ten-seed replication unit remain explicit.",
        "The 180-second measurements are derivative validation costs;",
        "Each actual operation uses complete current readers, not that fixture.",
        "wall/RSS remain separate from arm costs. Repeats add no seed replications.",
        "Rejected-executed work is counted.",
        "descriptive only 54 and incomplete observations 2.",
        "There are 105 eligible simultaneous primary intervals.",
        "The other eleven primary statements are retained with observed mean/SD zero",
        "All **935 negative observations** remain.",
        "its sign alone is not a generic win/loss claim.",
    ):
        assert claim in report_guide


def test_cost_lineage_and_historical_limits(register: Metadata, guides: dict[str, str]) -> None:
    costs = _reconcile(COSTS, register, guides)
    reports = _reconcile(REPORT, register, guides)
    _cost_links(costs, reports, guides[COSTS.guide], guides[REPORT.guide])
    _scope(guides[COSTS.guide], guides[REPORT.guide])


@pytest.mark.parametrize("family", [COSTS, REPORT], ids=lambda family: family.name)
def test_equal_count_cannot_replace_a_missing_handoff(
    family: Family, register: Metadata, guides: dict[str, str]
) -> None:
    (publication,) = [item for item in register["publications"] if item["id"] == family.name]
    paths = [
        path.replace("-handoff-validation.json", "-validation.json")
        for path in publication["original_paths"]
    ]
    with pytest.raises(AssertionError):
        _reconcile(
            family, {**register, "publications": [{**publication, "original_paths": paths}]}, guides
        )


@pytest.mark.parametrize("family", [COSTS, REPORT], ids=lambda family: family.name)
def test_reverse_record_must_name_the_family(
    family: Family, register: Metadata, guides: dict[str, str]
) -> None:
    records = [
        {**row, "publication_ids": []}
        if row["path"] == RUN_PREFIX + family.prefix + "-source.json"
        else row
        for row in register["records"]
    ]
    with pytest.raises(AssertionError):
        _reconcile(family, {**register, "records": records}, guides)


@pytest.mark.parametrize("part", ["request", "audit", "result"])
def test_switched_repeated_roles_are_detected(
    register: Metadata, guides: dict[str, str], part: str
) -> None:
    guide = guides[REPORT.guide]
    name = f"confirmation-report.{part}.json"
    old = f"p611-confirmation-report-repeat/{name}" if part != "result" else f"Both {name} files"
    assert old in guide
    shifted = guide.replace(old, f"p611-confirmation-report/{name}")
    with pytest.raises(AssertionError):
        _reconcile(REPORT, register, {**guides, REPORT.guide: shifted})


@pytest.mark.parametrize(
    "document,old,new",
    [
        (COSTS, "46 rejected-executed replay", "zero rejected-executed replay"),
        (COSTS, "before copies", "per arm"),
        (COSTS, "No per-arm time", "An isolated per-arm time"),
        (REPORT, "no seed replications", "new seed replications"),
        (REPORT, "105 eligible", "116 eligible"),
        (REPORT, "zero_a_after_a", "unreported"),
        (REPORT, "ten-seed replication unit", "twenty-seed replication unit"),
        (REPORT, "935 negative", "zero negative"),
        (REPORT, "derivative validation costs", "training costs"),
        (REPORT, "unmeasured per-arm", "sampled per-arm"),
        (REPORT, "raw unclipped intervals", "clipped intervals"),
    ],
)
def test_expanded_accounting_is_rejected(
    document: Family, old: str, new: str, guides: dict[str, str]
) -> None:
    assert old in guides[document.guide]
    changed = {**guides, document.guide: guides[document.guide].replace(old, new)}
    with pytest.raises(AssertionError):
        _scope(changed[COSTS.guide], changed[REPORT.guide])


@pytest.mark.parametrize("family", [COSTS, REPORT], ids=lambda family: family.name)
def test_handoff_requires_its_own_cited_digest(
    family: Family, register: Metadata, guides: dict[str, str]
) -> None:
    (handoff,) = [
        role for role in family.members if role.relative.endswith("-handoff-validation.json")
    ]
    guide = handoff.source or family.guide
    saved = _reconcile(family, register, guides)
    digest = saved[handoff.relative]["sha256"]
    changed = guides[guide].replace(digest, saved[family.prefix + "-source.json"]["sha256"])
    with pytest.raises(AssertionError):
        _reconcile(family, register, {**guides, guide: changed})


@pytest.mark.parametrize("role", ["compact", "full", "projection"])
def test_report_cannot_mix_compact_costs_with_both_larger_identities(
    register: Metadata, guides: dict[str, str], role: str
) -> None:
    costs = _reconcile(COSTS, register, guides)
    reports = _reconcile(REPORT, register, guides)
    if role == "compact":
        reports["p611-confirmation-report-cost-input.json"] = costs["p611-confirmation-costs.json"]
    elif role == "full":
        costs["p611-confirmation-costs-repeat.json"] = costs["p611-confirmation-cost-source.json"]
    guide = guides[REPORT.guide]
    if role == "projection":
        guide = guide.replace("42bbe904...27868", "214ce7ad...d81dd")
    with pytest.raises(AssertionError):
        _cost_links(costs, reports, guides[COSTS.guide], guide)


@pytest.mark.parametrize("family", [COSTS, REPORT], ids=lambda family: family.name)
def test_same_total_cannot_redirect_original_dependency_assertions(
    family: Family, register: Metadata, guides: dict[str, str]
) -> None:
    # Move both saved metadata fields while retaining each original file identity.
    origin = RUN_PREFIX + family.prefix + "-source.json"
    target = RUN_PREFIX + family.prefix + "-validation.json"
    by_path = {record["path"]: record for record in register["records"]}
    saved = {path: by_path[path]["original_saved_metadata"] for path in (origin, target)}
    for path, donor in ((origin, target), (target, origin)):
        record = by_path[path]
        other = saved[donor]
        metadata = {**record["original_saved_metadata"]}
        for field in (
            "exact_saved_dependency_assertions",
            "original_dependency_assertions_present",
        ):
            metadata[field] = other[field]
        by_path[path] = {**record, "original_saved_metadata": metadata}
    with pytest.raises(AssertionError):
        _reconcile(family, {**register, "records": list(by_path.values())}, guides)


def test_compact_input_cannot_cite_the_whole_cost_digest(
    register: Metadata, guides: dict[str, str]
) -> None:
    reports = _reconcile(REPORT, register, guides)
    compact = reports["p611-confirmation-report-cost-input.json"]["sha256"]
    full = _reconcile(COSTS, register, guides)["p611-confirmation-costs.json"]["sha256"]
    changed = guides[REPORT.guide].replace(compact, full)
    with pytest.raises(AssertionError):
        _reconcile(REPORT, register, {**guides, REPORT.guide: changed})
