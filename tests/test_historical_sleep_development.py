"""Public register cross-check and invented in-memory P6.3 controls only."""

from collections import Counter
import json
from pathlib import Path
from typing import Any

import pytest

import src.app.historical_sleep_development as saved
import src.app.historical_sleep_scores as scores
import test_historical_sleep_preflight as train

Row = dict[str, Any]
FAMILY = "p63-sleep-factor-development"
PREFIX = "artifacts/runs/"
PROTOCOL = "continual_sleep_factor_outer_development_v1"
METRICS = "phase6_two_task_accuracy_v1"
GUIDE = "docs/p63-sleep-factor-development-results.md"


def _key(index: int, kind: str) -> str:
    run = FAMILY if index == 0 else FAMILY + "-repeat"
    return f"{run}/sleep-factor-development.{kind}.json"


KEYS = [_key(i, kind) for i in range(2) for kind in ("request", "result", "audit")]


def test_tracked_register_binds_every_pin() -> None:
    root = Path(__file__).resolve().parents[1]
    register = root / "constraints/published-run-environments-2026-10-06.publications.json"
    with register.open("rb") as stream:
        raw = stream.read(8 * 1024 * 1024)
    assert len(raw) < 8 * 1024 * 1024
    data = json.loads(raw)
    assert data["schema_id"] == "original_publication_register_v2"
    (family,) = [item for item in data["publications"] if item["id"] == FAMILY]
    assert family["kind"] == "development_result"
    assert family["document"] == scores.PUBLISHED["path"] == GUIDE
    # Recover authored LF bytes even on a CRLF checkout. Preserve the final newline.
    with (root / GUIDE).open("rb") as stream:
        guide = stream.read(16 * 1024)
    assert len(guide) < 16 * 1024
    guide = guide.replace(b"\r\n", b"\n")
    identity = {"byte_count": len(guide), "sha256": train._digest(guide)}
    assert identity == family["document_identity"]
    assert identity["byte_count"] == 7675
    assert scores.PUBLISHED == {
        "path": GUIDE,
        "sha256": "1022e60b4d2b8335d3433fc4d81c82a3617e513081278e20ad6f2ffe58d28d1f",
        "structure_delta_mean": "-.013889",
        "structure_delta_mean_sd": ".024056",
        "structure_delta_forget": "+.027778",
        "structure_delta_forget_sd": ".048113",
        "homeostasis": "exactly zero",
        "gating_reset": "exactly zero",
    }
    assert identity["sha256"] == scores.PUBLISHED["sha256"]
    assert saved.REFERENCE_SHA256 == train.saved.PINS[train._key(0, "result")][1]

    paths = [PREFIX + key for key in KEYS]
    assert Counter(family["original_paths"]) == Counter(paths)
    members = [
        row
        for row in data["records"]
        if FAMILY in row["publication_ids"] or row["path"].startswith(PREFIX + FAMILY)
    ]
    assert Counter(row["path"] for row in members) == Counter(paths)
    pins = {}
    for row in members:
        assert row["publication_ids"] == [FAMILY]
        metadata = row["original_saved_metadata"]
        assert metadata["path"] == row["path"]
        assert row["identity"] == metadata["identity"]
        identity = row["identity"]
        pins[row["path"].removeprefix(PREFIX)] = (identity["byte_count"], identity["sha256"])
    assert saved.PINS == pins
    assert sum(size for size, _ in pins.values()) == 133_950


# Literal counts consistent with the published table, without any model or data.
HITS = {
    67: [
        (22, 22, 12),
        (10, 22, 9),
        (10, 22, 9),
        (12, 22, 9),
        (10, 22, 9),
        (10, 22, 9),
        (10, 22, 9),
        (22, 22, 12),
        (0, 17, 11),
    ],
    71: [
        (24, 23, 11),
        (23, 23, 12),
        (23, 23, 12),
        (23, 23, 11),
        (23, 23, 12),
        (23, 23, 12),
        (23, 23, 12),
        (24, 24, 11),
        (24, 24, 11),
    ],
    73: [(23, 23, 11)] + [(24, 24, 11)] * 6 + [(22, 23, 11), (22, 22, 11)],
}
FIELDS = (
    "a_after_a",
    "a_after_b",
    "b_after_b",
    "final_mean_task_accuracy",
    "signed_forgetting_a",
)


def _scores(seed: int) -> Row:
    arms: list[Row] = []
    for name, (first, last, second) in zip(train.ARMS, HITS[seed], strict=True):
        arms.append(
            dict(
                name=name,
                a_after_a=first / 24,
                a_after_b=last / 24,
                b_after_b=second / 12,
                final_mean_task_accuracy=(last / 24 + second / 12) / 2,
                signed_forgetting_a=first / 24 - last / 24,
                retention_ratio_a=(last / 24) / (first / 24) if first else None,
            )
        )
    contrasts = []
    for left, right in ((3, 2), (4, 2), (6, 5)):
        delta = {key: arms[left][key] - arms[right][key] for key in FIELDS}
        contrasts.append(dict(left=train.ARMS[left], right=train.ARMS[right], **delta))
    return dict(seed=seed, arms=arms, contrasts=contrasts)


def _request(i: int, manifest: Row, reference: str) -> Row:
    request = train._request(i, manifest)
    request.update(
        schema_id="p63_sleep_factor_development_request_v1",
        protocol_id=PROTOCOL,
        metric_contract_id=METRICS,
        source_sha256=dict(saved._SOURCES),
        adapter_sha256=saved._ADAPTER,
        reference_sha256=reference,
        planned_outer_evaluations=81,
        planned_outer_examples=1620,
    )
    request["command"][2] = "scripts.run_p63_sleep_factor_development"
    return request


def _audit(i: int, request: bytes, result: bytes, reference: str) -> Row:
    audit = train._audit(i, request, result)
    del audit["guarded_sleep_attempts"]
    audit.update(
        schema_id="p63_sleep_factor_development_audit_v1",
        protocol_id=PROTOCOL,
        outer_evaluations=81,
        outer_examples=1620,
        reference_sha256=reference,
    )
    return audit


def _result(case: str, facts: Row, reference: str) -> Row:
    rows = [_scores(seed) for seed in train.SEEDS]
    result = dict(
        protocol_id=PROTOCOL,
        metric_contract_id=METRICS,
        reference_sha256=reference,
        train_facts=facts,
        scored_seeds=rows,
        outer_selection_scored=True,
        final_released=False,
    )
    first = rows[0]["arms"]
    pair = rows[1]["contrasts"][0]
    if case == "reference":
        result["reference_sha256"] = "a" * 64
    elif case == "scored":
        result["outer_selection_scored"] = 1
    elif case == "released":
        result["final_released"] = True
    elif case == "contract":
        result["metric_contract_id"] = "unknown"
    elif case == "seed":
        rows.reverse()
    elif case == "arm":
        first.pop()
    elif case == "order":
        first[1], first[2] = first[2], first[1]
    elif case == "ratio":
        first[8]["retention_ratio_a"] = 0.0
    elif case == "clipped":
        first[1]["retention_ratio_a"] = 1.0
    elif case == "forget":
        first[3]["signed_forgetting_a"] *= -1
    elif case == "display":
        first[0]["final_mean_task_accuracy"] = 0.958333
    elif case == "baseline":
        # Internally consistent replacement, yet inconsistent with the published table.
        first[0].update(a_after_a=1.0, signed_forgetting_a=1.0 - 22 / 24, retention_ratio_a=22 / 24)
    elif case == "logical":
        first[8]["a_after_a"] = False
    elif case == "left":
        pair["left"] = pair["right"]
    elif case == "delta":
        pair["final_mean_task_accuracy"] *= -1
    elif case == "pairing":
        rows[2]["contrasts"].reverse()
    elif case == "absent":
        rows[0]["contrasts"].pop()
    return result


def _pair(monkeypatch: pytest.MonkeyPatch, case: str) -> dict[str, bytes]:
    facts = train._result()
    # The original nested reference used sorted, indented JSON plus one trailing LF.
    authored = (json.dumps(facts, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if case == "compact":
        authored = train._json(facts)
    elif case == "newline":
        authored = authored[:-1]
    elif case == "rebound":
        facts["seed_results"][2]["final_released"] = True
        authored = (json.dumps(facts, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    elif case == "nested":
        facts["seed_results"][0]["arms"][0]["final_parameter_sha256"] = "b" * 64
    reference = train._digest(authored)
    monkeypatch.setattr(saved, "REFERENCE_SHA256", reference)
    result = train._json(_result(case, facts, reference))
    bodies: dict[str, bytes] = {}
    for i in range(2):
        request = _request(i, facts["manifest"], reference)
        if i and case == "manifest":
            request["manifest"]["width"] = 12
            request["manifest_sha256"] = train._digest(train._json(request["manifest"]))
        if i and case == "command":
            request["command"].pop()
        if i and case == "source":
            request["source_sha256"].popitem()
        if i and case == "adapter":
            request["adapter_sha256"] = "c" * 64
        if i and case == "planned":
            request["planned_outer_examples"] -= 1
        if i and case == "train":
            request["reference_sha256"] = "0" * 64
        raw = train._json(request)
        body = result + b" " if i and case == "different" else result
        audit = _audit(i, raw, body, reference)
        if i and case == "cross":
            audit["request_sha256"] = train._digest(bodies[_key(0, "request")])
        if i and case == "stale":
            audit["result_sha256"] = "a" * 64
        if i and case == "audit":
            audit["reference_sha256"] = "b" * 64
        if i and case == "rss":
            audit["process_rss"]["peak_bytes"] = train.RSS + 1
        if i and case == "elapsed":
            audit["elapsed_seconds"] = True
        if i and case == "work":
            audit["outer_evaluations"] -= 1
        receipt = train._json(audit)
        if i and case == "overflow":
            reported = json.dumps(audit["elapsed_seconds"]).encode()
            receipt = receipt.replace(reported, b"1e999")
        if i and case == "duplicate":
            receipt = b'{"status":"completed",' + receipt[1:]
        bodies[_key(i, "request")] = raw
        bodies[_key(i, "result")] = body
        bodies[_key(i, "audit")] = receipt
    assert sum(map(len, bodies.values())) < 133_950
    pins = {key: (len(body), train._digest(body)) for key, body in bodies.items()}
    monkeypatch.setattr(saved, "PINS", pins)
    return bodies


def test_projection_preserves_all_facts_and_costs(monkeypatch: pytest.MonkeyPatch) -> None:
    bodies = _pair(monkeypatch, "valid")
    view = saved.build_view(bodies)
    assert train._json(view["result"]) == bodies[_key(0, "result")]
    assert view["published"] == scores.PUBLISHED
    assert view["scope"]["schema_id"] == "p63_sleep_factor_development_view_v1"
    assert view["scope"]["historical_outer_development"] is True
    assert view["scope"]["byte_identical_repeat"] is True
    assert view["scope"]["independent_replicates"] is False
    assert view["scope"]["intervals_reported"] is False
    assert view["scope"]["descriptive_sample_sd_published"] is True
    assert view["scope"]["guard_role"] == "a_inner_guard"
    assert len(view["requests"]) == len(view["audits"]) == 2
    for i in range(2):
        request = json.loads(bodies[_key(i, "request")])
        del request["command"]
        assert view["requests"][i] == request
        assert train._json(view["audits"][i]) == bodies[_key(i, "audit")]
    assert b"PRIVATE-SHELL" not in train._json(view)
    assert view["pins"] == {
        key: {"bytes": len(body), "sha256": train._digest(body)} for key, body in bodies.items()
    }


@pytest.mark.parametrize("key", KEYS)
def test_reject_same_length_byte_change(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    bodies = _pair(monkeypatch, "valid")
    bodies[key] = b"[" + bodies[key][1:]
    with pytest.raises(ValueError, match="byte pin"):
        saved.build_view(bodies)


@pytest.mark.parametrize(
    "case",
    [
        "reference",
        "scored",
        "released",
        "contract",
        "seed",
        "arm",
        "order",
        "ratio",
        "clipped",
        "forget",
        "display",
        "baseline",
        "logical",
        "left",
        "delta",
        "pairing",
        "absent",
        "compact",
        "newline",
        "rebound",
        "nested",
        "manifest",
        "command",
        "source",
        "adapter",
        "planned",
        "train",
        "different",
        "cross",
        "stale",
        "audit",
        "rss",
        "elapsed",
        "work",
        "overflow",
        "duplicate",
    ],
)
def test_reject_relinked_inconsistency(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    bodies = _pair(monkeypatch, case)
    with pytest.raises(ValueError):
        saved.build_view(bodies)
