"""Public metadata only. Synthetic changes exercise ambiguous and invalid joins."""

import json
from typing import Any

import pytest

from scripts import research_publication_inventory as ledger


@pytest.fixture(scope="module")
def report() -> ledger.Row:
    return ledger.current()


def test_registered_paths_partition_the_whole_ledger(report: ledger.Row) -> None:
    summary = report["summary"]
    assert summary["families"] == 62
    assert summary["members"] == 589
    assert summary["unassigned"] == 135
    assert summary["members_with_saved_assertions"] == 90
    assert summary["distinct_member_identities"] == 439
    assert len({item["path"] for item in report["members"] + report["unassigned"]}) == 724
    assert summary["stages"] == {"Indexed": 13, "Later": 18, "Gap": 2, "Partial": 4, "Review": 25}
    assert summary["paths_by_stage"] == {
        "Indexed": 54,
        "Later": 45,
        "Gap": 9,
        "Partial": 200,
        "Review": 281,
    }
    assert sum(summary["mentions"].values()) == 589
    assert summary["mentions"]["same_line"] > 0
    assert summary["mentions"]["digest_only"] > 0
    assert summary["mentions"]["unseen"] > 0
    assert len({item["path"] for item in report["members"]}) == 589
    assert len(report["unassigned"]) == 135
    assert all("family" not in item for item in report["unassigned"])
    assert sum(family["files_with_assertions"] for family in report["families"]) == 90


def test_gaps_illustrations_and_deferrals_are_not_conflated(report: ledger.Row) -> None:
    families = {row["id"]: row for row in report["families"]}
    assert len(families["legacy-multiseed-charts"]["named_missing"]) == 2
    prose = families["legacy-cifar-full-48"]
    assert prose["paths"] == 0 and prose["unresolved"] and not prose["named_missing"]
    assert families["phase6-smoke"]["stage"] == "Partial"
    assert "28" in families["phase6-smoke"]["limit"] and "ten" in families["phase6-smoke"]["limit"]
    assert not prose["same_document"]
    assert prose["original_line"] == 232
    assert families["illustrative-circadian"]["kind"] == "illustration_not_experiment"


def test_readme_links_and_assets_are_counted_separately(report: ledger.Row) -> None:
    assets = [row for row in report["members"] if "legacy_asset" in row]
    assert len(assets) == 12
    assert len({row["family"] for row in assets}) == 3
    assert all(row["legacy_asset"]["tracked"] for row in assets)
    assert sum(row["legacy_asset"]["readme_target"] for row in assets) == 9
    assert report["summary"]["readme_claim_families"] == 17
    assert report["summary"]["readme_member_paths"] == 61
    links = [link for link in report["readme_links"] if link.get("legacy") is False]
    assert {link["target"] for link in links}.isdisjoint(row["path"] for row in assets)
    assert all(link["tracked"] for link in links if link["target"].endswith(".html"))


def test_later_local_inspectors_are_reported_separately_from_historical_assets() -> None:
    # Historical inline destinations at 646073f8. No checkout or local output is required.
    sample = """
    [FIFO](artifacts/runs/saved-fifo-inspector-20261019/inspector.html)
    [profile](artifacts/runs/neutral-endpoint-profile-20261018/profile-inspector.html)
    [BP](artifacts/runs/learnability-inspector-20261018/bp-final.html)
    [memory](artifacts/runs/r47-public-history-inspector-20261017/memory-live.html)
    [comparison](artifacts/runs/r47-coherent-stream-inspector-20261017/learning-comparison.html)
    [MiniGrid](artifacts/runs/r47-minigrid-inspector-20261016/inspector.html)
    """
    links = ledger._readme_links(sample, set(), {})
    assert len({link["target"] for link in links}) == 6
    assert all(not link["tracked"] and not link["legacy"] for link in links)
    populated = ledger._readme_links(sample, {links[0]["target"]}, {})
    assert [link["tracked"] for link in populated] == [True, False, False, False, False, False]
    assert all(not link["legacy"] for link in populated)


def test_parent_prefix_does_not_own_its_more_specific_children(report: ledger.Row) -> None:
    records = [r for r in report["members"] if r["path"].startswith("artifacts/benchmark_cifar_")]
    assert len(records) == 16
    assert sum(row["family"] == "vision-random-cifar" for row in records) == 7
    assert sum(row["family"].startswith("vision-pretrained-") for row in records) == 9


def test_shared_citations_must_preserve_both_physical_roles(report: ledger.Row) -> None:
    pair = [
        row
        for row in report["members"]
        if row["family"] == "derived-cost-join" and row["byte_count"] == 112635395
    ]
    assert len(pair) == 2 and pair[0]["path"] != pair[1]["path"]
    assert pair[0]["sha256"] == pair[1]["sha256"]
    assert all(row["paths_with_identity"] >= 2 for row in pair)
    assert all(row["mention"] == "same_line" for row in pair)


@pytest.mark.parametrize(
    "line,expected",
    [
        ("{path} | 1,024 | {sha}", True),
        ("`{path}` | 1024 | {sha}", True),
        ("{path}.bak 1,024 {sha}", False),
        ("a/{path} 1024 {sha}", False),
        ("{path} 11,024 {sha}", False),
        ("{path} 1024\n{sha}", False),
        ("same.json 1024 {sha}", False),
        ("{path} 1024 x{sha}e", None),
    ],
)
def test_same_line_requires_complete_path_size_and_digest(line: str, expected: bool | None) -> None:
    path = "docs/demo/same.json"
    digest = "1" * 64
    identity = {"sha256": digest, "byte_count": 1024}
    paths = {name: {"identity": identity} for name in (path, "other/same.json")}
    hits = ledger._mentions(line.format(path=path, sha=digest), paths)
    assert hits.get(path) is expected
    assert hits.get("other/same.json") is (None if expected is None else False)


@pytest.mark.parametrize(
    "change", ["duplicate", "owner", "unknown", "absent", "record_path", "nested", "claim", "count"]
)
def test_equal_totals_and_wrong_reverse_metadata_are_rejected(change: str) -> None:
    record: dict[str, Any] = {
        "path": "one",
        "publication_ids": ["family"],
        "identity": {"sha256": "a" * 64, "byte_count": 1},
        "original_saved_metadata": None,
    }
    other = {**record, "path": "two", "publication_ids": []}
    family = {"id": "family", "original_paths": ["one"], "document": "README.md"}
    routes = {
        "family": {
            "stage": "Review",
            "paths": 1,
            "limit": "Keep losses visible.",
            "claim": "README.md",
        }
    }
    if change == "duplicate":
        other["path"] = "one"
    elif change == "owner":
        record["publication_ids"], other["publication_ids"] = [], ["family"]
    elif change == "unknown":
        family["original_paths"] = ["missing"]
    elif change == "absent":
        routes.clear()
    elif change == "record_path":
        record["original_saved_metadata"] = {"path": "two", "identity": record["identity"]}
    elif change == "nested":
        record["original_saved_metadata"] = {"path": "one", "identity": other}
    elif change == "claim":
        routes["family"]["claim"] = "docs/incorrect.md"
    else:
        routes["family"]["paths"] = 0
    data = {
        "records": [record, other],
        "publications": [family],
        "summary": {"all_record_rows": 2, "registered_families": 1},
    }
    with pytest.raises(ValueError):
        ledger._memberships(data, routes)


def test_readme_aliases_require_the_exact_pages_origin_and_path() -> None:
    paths: dict[str, ledger.Row] = {"docs/figures/a.png": {}}
    line = "![x](docs/figures/a.png) [p](https://optimumaf.github.io/Circadian-Predictive-Coding/figures/a.png) [x](https://elsewhere.org/figures/a.png) [m](artifacts/runs/missing.html)"
    local, pages, external, missing = ledger._readme_links(line, set(paths), paths)
    assert local["target"] == pages["target"] == "docs/figures/a.png"
    assert local["legacy"] and pages["tracked"]
    assert "target" not in external
    assert not missing["tracked"] and not missing["legacy"]


@pytest.mark.parametrize(
    "name",
    [
        "artifacts/runs/anything.md",
        "docs/../../inputs.json",
        "docs/index.html",
        "docs/f.md\nREADME.md",
    ],
)
def test_record_or_asset_names_cannot_become_batch_input(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ledger, "_git", lambda *a, **kw: pytest.fail("unexpected object read"))
    with pytest.raises(ValueError, match="documentation scope"):
        ledger._pages("a" * 40, [ledger.README, name])


def test_reader_fixates_the_revision_and_does_not_follow_run_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = ledger._git
    calls = []

    def traced(*args: str, data: bytes | None = None) -> bytes:
        calls.append((args, data))
        return original(*args, data=data)

    monkeypatch.setattr(ledger, "_git", traced)
    revision = ledger.current()["revision"]
    assert [args[0] for args, _ in calls] == [
        "rev-parse",
        "rev-parse",
        "cat-file",
        "cat-file",
        "cat-file",
        "ls-tree",
    ]
    for args, body in calls:
        if body is not None:
            assert all(
                line.startswith(revision + ":")
                and line.endswith(".md")
                and "artifacts/" not in line
                for line in body.decode().splitlines()
            )


def test_family_filter_preserves_global_totals_and_rejects_unknown(
    report: ledger.Row, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(ledger, "current", lambda: dict(report))
    monkeypatch.setattr("sys.argv", ["inventory", "--family", "legacy-cifar-full-48"])
    ledger.main()
    output = json.loads(capsys.readouterr().out)
    assert output["members"] == [] and len(output["families"]) == 1
    assert "unassigned" not in output and output["summary"]["members"] == 589
    monkeypatch.setattr("sys.argv", ["inventory", "--family", "invented"])
    with pytest.raises(SystemExit) as error:
        ledger.main()
    assert error.value.code == 2


def test_duplicate_family_table_entry_fails_before_asset_counts() -> None:
    row = "| [family](../README.md) | 1 | Review | Keep unknowns. |"
    with pytest.raises(ValueError, match="duplicate family"):
        ledger._routes(row + "\n" + row)


def test_same_asset_cannot_enter_two_legacy_roles() -> None:
    text = "| Family | Role | Asset paths relative to this guide |\n| --- | --- | --- |\n| first | still | `figures/x.png` |\n| second | copy | `figures/x.png` |"
    with pytest.raises(ValueError, match="duplicate asset"):
        ledger._routes(text)


def test_changed_register_cannot_choose_another_blob(monkeypatch: pytest.MonkeyPatch) -> None:
    def new_pin(*args: str) -> bytes:
        assert args[0] == "rev-parse"
        return b"0" * 40

    monkeypatch.setattr(ledger, "_git", new_pin)
    with pytest.raises(ValueError, match="register identity"):
        ledger.current()


def test_deduplicated_readme_rows_are_not_inferred_from_a_similar_remote_basename() -> None:
    links = ledger._readme_links(
        "[a](https://another.example/figures/a.png) [b](docs/figures/ab.png)",
        {"docs/figures/a.png"},
        {"docs/figures/a.png": {}},
    )
    assert links[0]["delivery"] == "external"
    assert not links[1]["legacy"] and not links[1]["tracked"]
