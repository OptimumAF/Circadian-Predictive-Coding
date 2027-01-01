"""Check invented setting and role links between two stubbed ledger projections."""

from copy import deepcopy
from hashlib import sha256
import json
from typing import Any

import pytest

from src.app import historical_development_roles as roles

_Row = dict[str, Any]
_NAMES = ("gating", "replay", "sleep", "schedule", "combined", "parent")
_COUNTS = {
    "a_train": 72,
    "a_inner_guard": 24,
    "a_outer_selection": 24,
    "b_train": 36,
    "b_inner_guard": 12,
    "b_outer_selection": 12,
}
_PRIVATE = "invented-private-setting"


def _compact(record: _Row) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"))


def _digest(record: _Row) -> str:
    return sha256(_compact(record).encode("ascii")).hexdigest()


def _answer(name: str, manifest: _Row) -> _Row:
    pilot = name in ("gating", "replay")
    prefix = "source_role_" if pilot else "role_"
    records = []
    for seed in manifest["seeds"]:
        row: _Row = {"seed": seed, prefix + "counts": _COUNTS.copy()}
        row[prefix + "hashes"] = {
            key: sha256(f"toy-{seed}-{key}".encode()).hexdigest() for key in _COUNTS
        }
        records.append(row)
    facts: _Row = {"manifest": deepcopy(manifest), "seed_results": records}
    return {
        **(facts if pilot else {"train_facts": facts, "outer_selection_scored": True}),
        "final_released": False,
    }


def _identity(record: _Row) -> _Row:
    body = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("ascii")
    return {"sha256": sha256(body).hexdigest(), "byte_count": len(body)}


def _attempt(
    name: str, suffix: str, settings: _Row, sources: _Row, answer: _Row
) -> tuple[_Row, _Row]:
    stem = {"gating": "gating-pilot", "replay": "replay-factor-pilot"}.get(
        name, name + "-factor-development"
    )
    directory = f"artifacts/runs/p63-{stem}{suffix}"
    request = dict(
        manifest=deepcopy(settings),
        manifest_sha256=_digest(settings),
        source_sha256=sources.copy(),
        started_utc="repeat" if suffix else "first",
    )
    result = deepcopy(answer)
    audit = {
        "request_sha256": _identity(request)["sha256"],
        "result_sha256": _identity(result)["sha256"],
        "status": "completed",
    }
    parts = {"request": request, "audit": audit, "result": result}
    files = {part: _identity(body) for part, body in parts.items()}
    bundle = dict(family=name, directory=directory, parts=parts, files=files)
    link = dict(
        directory=directory.replace("/", "\\"),
        file_sha256={part: item["sha256"] for part, item in files.items()},
        result_bytes=files["result"]["byte_count"],
        source_sha256=sources.copy(),
    )
    return bundle, link


def _fixture() -> _Row:
    families: list[_Row] = []
    references: list[_Row] = []
    bundles: list[_Row] = []
    for index, name in enumerate(_NAMES):
        first = 1 + 3 * max(index - 1, 0)
        seeds = [first, first + 1, first + 2]
        arms = [f"toy_{i}" for i in range((3, 8, 9, 11, 17, 8)[index])]
        settings: _Row = {"seeds": seeds, "arms": arms, "note": _PRIVATE}
        sources = {"src/invented.py": "a" * 64}
        result = _answer(name, settings)
        family = dict(
            name=name,
            development_seeds=seeds,
            arms=arms,
            development_manifest_json=_compact(settings),
            development_manifest_sha256=_digest(settings),
            development_result_sha256=_identity(result)["sha256"],
            development_source_map_sha256=_digest(sources),
        )
        families.append(family)
        links = []
        for suffix in ("", "-repeat"):
            bundle, reference = _attempt(name, suffix, settings, sources, result)
            bundles.append(bundle)
            links.append(reference)
        references.append(dict(family=name, bundles=links))
    manifest = {"families": families, "role_counts": list(_COUNTS.values())}
    scope = {
        "schema_id": "p67_confirmation_scope_inspection_v1",
        "protocol_id": "continual_mechanism_confirmation_scope_v1",
        "confirmation_source_constructed": False,
        "confirmation_scored": False,
        "final_released": False,
        "manifest": manifest,
        "manifest_sha256": _digest(manifest),
        "development_references": references,
    }
    return {"original_inputs": {"original_scope": scope, "development_bundles": bundles}}


@pytest.fixture
def ledger(monkeypatch: pytest.MonkeyPatch) -> _Row:
    body = _fixture()
    admitted = [{"private": _PRIVATE}]

    def view(candidate: _Row) -> _Row:
        assert candidate is body
        return {"cells": admitted}

    def bind(cells: list[_Row], bindings: dict[str, list[_Row]]) -> list[_Row]:
        assert cells is admitted
        assert tuple(bindings) == _NAMES
        bundles = body["original_inputs"]["development_bundles"]
        for index, family in enumerate(_NAMES):
            pilot = family in ("gating", "replay")
            first = index * 2
            assert len(bindings[family]) == 3
            for position, record in enumerate(bindings[family]):
                root = (
                    f"/seed_results/{position}/source_role"
                    if pilot
                    else f"/train_facts/seed_results/{position}/role"
                )
                prefix = f"/original_inputs/original_scope/manifest/families/{index}"
                assert record["setting_pointer"] == prefix + "/development_manifest_json"
                assert record["original_bundle"] == first
                assert record["repeat_bundle"] == first + 1
                assert record["role_counts_pointer"] == root + "_counts"
                assert record["role_hashes_pointer"] == root + "_hashes"
                assert record["original_result"] is bundles[first]["parts"]["result"]
                assert record["repeat_result"] is bundles[first + 1]["parts"]["result"]
                assert record["seed"] == 1 + 3 * max(index - 1, 0) + position
        return [{"cell_index": 0}]

    monkeypatch.setattr(roles, "build_view", view)
    monkeypatch.setattr(roles, "bind_cells", bind)
    return body


def test_links_both_attempts_for_every_seed_without_exporting_proof(ledger: _Row) -> None:
    before = deepcopy(ledger)
    assert roles.build_rows(ledger) == [{"cell_index": 0}]
    assert ledger == before


@pytest.mark.parametrize(
    ("path", "change"),
    [
        ("original_scope.confirmation_scored", 0),
        ("development_bundles.1.parts.request.manifest.seeds.0", True),
        ("development_bundles.11.parts.request.source_sha256", {"src/edited.py": "c" * 64}),
        ("original_scope.development_references.5.bundles.1.file_sha256.audit", "3" * 64),
        ("original_scope.development_references.0.bundles.0.directory", "unbound"),
        ("development_bundles.9.parts.result.final_released", 0),
        ("development_bundles.0.parts.result.seed_results.0.seed", True),
        (
            "development_bundles.11.parts.result.train_facts.seed_results.2.role_counts.a_train",
            72.0,
        ),
        (
            "development_bundles.6.parts.result.train_facts.seed_results.0.role_hashes.b_train",
            "F" * 64,
        ),
    ],
)
def test_refuses_drift_in_attempt_or_scope(ledger: _Row, path: str, change: Any) -> None:
    record = ledger["original_inputs"]
    *parts, last = path.split(".")
    for key in parts:
        record = record[int(key) if key.isdecimal() else key]
    record[int(last) if last.isdecimal() else last] = change
    with pytest.raises(ValueError):
        roles.build_rows(ledger)


def test_rejects_duplicate_setting_key_even_when_last_occurrence_matches(ledger: _Row) -> None:
    scope = ledger["original_inputs"]["original_scope"]
    family = scope["manifest"]["families"][1]
    encoded = family["development_manifest_json"]
    family["development_manifest_json"] = '{"note":"shadow",' + encoded[1:]
    scope["manifest_sha256"] = _digest(scope["manifest"])
    with pytest.raises(ValueError):
        roles.build_rows(ledger)


def test_repeat_agreement_cannot_substitute_for_shared_seed_binding(ledger: _Row) -> None:
    for attempt in ledger["original_inputs"]["development_bundles"][2:4]:
        row = attempt["parts"]["result"]["seed_results"][1]
        row["source_role_hashes"]["a_outer_selection"] = "d" * 64
    with pytest.raises(ValueError):
        roles.build_rows(ledger)
