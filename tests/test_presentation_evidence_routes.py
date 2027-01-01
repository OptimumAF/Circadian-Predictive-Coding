"""Reconcile tracked report navigation without opening experiment records."""

from collections import Counter
from pathlib import Path
import re

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
ROUTES = DOCS / "presentation-evidence-routes.md"


def rows(text: str, heading: str) -> list[list[str]]:
    """Read the named table only. The frozen guides also contain other tables."""
    assert text.count(heading) == 1, heading
    table = text.split(heading, 1)[1].split("\n\n", 1)[0]
    lines = table.splitlines()[2:]
    assert lines and all(line.startswith("| ") and line.endswith(" |") for line in lines)
    return [[field.strip() for field in line[1:-1].split("|")] for line in lines]


def link(cell: str) -> tuple[str, str]:
    matched = re.fullmatch(r"\[([^]]+)\]\(([^)]+)\)", cell)
    assert matched, cell
    return matched[1], matched[2]


def frozen_families() -> dict[str, tuple[int, str, bool]]:
    index = (DOCS / "research-presentation-index.md").read_text(encoding="utf-8")
    coverage = (DOCS / "research-presentation-coverage.md").read_text(encoding="utf-8")
    register = (DOCS / "published-experiment-register.md").read_text(encoding="utf-8")
    indexed = rows(index, "| Family | Kind |")
    claims = rows(coverage, "| Family | Original claim document |")
    registered = rows(register, "| ID / result |")
    result = {}
    for indexed_row, claim, publication in zip(indexed, claims, registered, strict=True):
        family, _, count, scope, _ = indexed_row
        identity, _, origin, counts, _ = publication
        assert identity.startswith(f"`{family}` ") and family == claim[0]
        assert family not in result, family
        document, target = link(origin.split(", original line ", 1)[0])
        assert document == claim[1], family
        assert count == counts.split(" / ")[0], family
        result[family] = (int(count), target, scope.startswith("Pending"))
    assert len(result) == 62
    assert sum(count for count, _, _ in result.values()) == 589
    return result


def check_routes(text: str) -> None:
    expected = frozen_families()
    labels = Counter[str]()
    for line in text.splitlines():
        if not line.startswith("| ["):
            continue
        claim, count, review, action = (field.strip() for field in line[1:-1].split("|"))
        family, target = link(claim)
        assert family in expected, f"duplicate or unknown family {family}"
        paths, original, pending = expected.pop(family)
        assert target == original, f"claim path changed for {family}"
        assert count == str(paths), f"wrong path count for {family}"
        label = review.split(" · ")[0]
        assert (label == "Indexed") == (not pending), f"dated scope changed for {family}"
        assert label in {"Review", "Gap", "Indexed", "Later", "Partial"}, family
        assert label == "Review" or re.search(r"\[[^]]+\]\([^)]+\.md\)", review), (
            f"missing guide for {family}"
        )
        assert action, family
        labels[label] += 1
    assert not expected, f"missing families {list(expected)}"
    counts = rows(text, "| Label | Families |")
    assert {name: int(n) for name, n, reason in counts if reason} == labels
    assert len(counts) == len(labels) == 5
    for target in re.findall(r"\]\(([^)]+)\)", text):
        if target.startswith("https://"):
            assert target.endswith("/issues/33"), target
            continue
        assert target == "../README.md" or re.fullmatch(r"[a-z0-9-]+\.md", target), target
        assert (DOCS / target).is_file(), f"missing guide {target}"


def check_assets(text: str) -> None:
    coverage = (DOCS / "research-presentation-coverage.md").read_text(encoding="utf-8")
    assets = rows(coverage, "| Asset | Retained role |")
    original = {path.removeprefix("docs/"): role for path, role in assets}
    assert len(original) == len(assets) == 12
    groups = rows(text, "| Family | Role | Asset paths relative to this guide |")
    counts = Counter[str]()
    for family, _, filenames in groups:
        for name in filenames.split(", "):
            assert name.startswith("`") and name.endswith("`")
            target = name[1:-1]
            assert target in original, f"unknown or duplicate asset {target}"
            role = original.pop(target)
            assert (DOCS / target).is_file(), target
            if "historical source-missing" in role or "navigation page" in role:
                expected = "legacy-multiseed-charts"
            elif "illustrative" in role:
                expected = "illustrative-circadian"
            else:
                assert "earlier-profile" in role
                expected = "legacy-hardest-animation"
            assert family == expected, f"wrong asset family for {target}"
            counts[family] += 1
    assert not original, f"missing assets {list(original)}"
    assert sorted(counts.values()) == [1, 2, 9]


def test_all_registered_asset_names_have_their_original_roles():
    check_assets(ROUTES.read_text(encoding="utf-8"))


def test_static_chart_cannot_be_reclassified_as_an_illustration():
    text = ROUTES.read_text(encoding="utf-8")
    with pytest.raises(AssertionError, match="wrong asset family"):
        check_assets(
            text.replace(
                "| legacy-multiseed-charts | Static", "| illustrative-circadian | Static", 1
            )
        )


def test_routes_match_all_three_historical_inventories():
    check_routes(ROUTES.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        ("legacy-cifar-full-48", "legacy-multiseed-charts", "duplicate or unknown"),
        ("| 0 | Gap", "| 1 | Gap", "wrong path count"),
        (
            "[legacy-pareto](historical-benchmark-provenance.md)",
            "[legacy-pareto](../README.md)",
            "claim path changed",
        ),
        ("legacy-policy-sweep-figures.md", "no-such-sweep-guide.md", "missing guide"),
        ("Indexed · [b3", "Later · [b3", "dated scope changed"),
    ],
)
def test_modified_document_cannot_silently_change_coverage(old, new, reason):
    text = ROUTES.read_text(encoding="utf-8")
    assert old in text
    with pytest.raises(AssertionError, match=reason):
        check_routes(text.replace(old, new, 1))


def test_omitting_a_family_fails_even_when_the_rest_of_its_group_remains():
    text = ROUTES.read_text(encoding="utf-8")
    reduced = "\n".join(
        line for line in text.splitlines() if not line.startswith("| [vision-memory-control]")
    )
    with pytest.raises(AssertionError, match="missing families"):
        check_routes(reduced)
