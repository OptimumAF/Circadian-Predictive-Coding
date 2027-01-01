"""Reconcile byte-admitted P6.7 receipts without opening a result or releasing a role."""

from collections import Counter
from hashlib import sha256
import json
import re
from typing import Any

_Row = dict[str, Any]
_Plan = dict[str, tuple[int, str]]
REFERENCE_REPORT_SHA256 = "cc1c1deb4c721af5d8250f17783c9daada2501c108be91f825fa37324626b001"
REFERENCE_REPORT_BYTES = 72050
ANALYSIS_CONTRACT_SHA256 = "5e33ef28862bcdf9d92fe14dd6cf6b71672a2336ffd760a1214ef04666b594b1"
_ENDPOINTS = ("a_after_a", "a_after_b", "b_after_b")
_TRAIN = "artifacts/runs/p67-confirmation-train"
_SCORED = "artifacts/runs/p67-confirmation-scored"
_ATTEMPTS = (("canonical", ""), ("repeat", "-repeat"))
COUNTS = {
    "release_attempts": 120,
    "release_successes": 120,
    "input_attempts": 120,
    "input_reads": 120,
    "target_attempts": 120,
    "target_reads": 120,
    "prediction_attempts": 1680,
    "prediction_returns": 1680,
    "prediction_numerical_errors": 0,
    "prediction_examples": 67200,
    "unexpected_prediction_errors": 0,
    "blocked_calls": 0,
}
KINDS = {"backprop": 420, "pc": 450, "circadian": 810}


def _require(ok: bool) -> None:
    if not ok:
        raise ValueError("inconsistent historical scoring links")


def _json(value: Any) -> bytes:
    # Compact canonical encoding also distinguishes bool/int and int/float.
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value: Any) -> str:
    return sha256(_json(value)).hexdigest()


def _match(actual: Any, expected: Any) -> None:
    _require(_json(actual) == _json(expected))


def _bundle(bodies: dict[str, _Row], plan: _Plan, manifest: _Row, name: str, suffix: str) -> _Row:
    directory = _TRAIN + suffix
    root = directory + "/confirmation-train."
    files = {}
    for role in ("request", "result", "audit"):
        size, digest = plan[root + role + ".json"]
        files[role] = {"byte_count": size, "sha256": digest}
    reference = {
        "name": name,
        "directory": directory,
        "result_bytes": files["result"]["byte_count"],
        **{key + "_sha256": value["sha256"] for key, value in files.items()},
    }
    request, audit = bodies[root + "request.json"], bodies[root + "audit.json"]
    _match(request["manifest"], manifest["train_manifest"])
    for body in (request, audit):
        _require(body["scope_record_sha256"] == manifest["scope_record_sha256"])
        _require(body["adapter_sha256"] == manifest["training_adapter_sha256"])
        _require(_digest(body["source_sha256"]) == manifest["training_source_map_sha256"])
        _require(body["manifest_sha256"] == manifest["analysis_contract"]["train_manifest_sha256"])
    _require(audit["request_sha256"] == reference["request_sha256"])
    _require(audit["result_sha256"] == reference["result_sha256"])
    return {
        "reference": reference,
        "files": files,
        "complete_readback": True,
        "work": audit["work"],
        "observed_updates": audit["observed_updates"],
        "process_rss": audit["process_rss"],
        "worker_elapsed_seconds": audit["worker_elapsed_seconds"],
        "elapsed_seconds": audit["elapsed_seconds"],
    }


def _links(request: _Row, audit: _Row, bodies: dict[str, _Row], plan: _Plan) -> list[_Row]:
    """Each scored attempt must name both TRAIN bundles, in declared order."""
    manifest = request["manifest"]
    train, analysis = manifest["train_manifest"], manifest["analysis_contract"]
    bundles = [_bundle(bodies, plan, manifest, *attempt) for attempt in _ATTEMPTS]
    result = bundles[0]["reference"]["result_sha256"]
    for key in ("result_sha256", "result_bytes"):
        _match(bundles[1]["reference"][key], bundles[0]["reference"][key])
    _require(request["complete_independent_final_required"] is True)
    for item in bundles:
        for key in ("work", "observed_updates"):
            _match(audit[key], item[key])
    _require(train["score_role"] == analysis["score_role"] == "independent_confirmation_final_test")
    _require(train["global_train_gate_required"] is True)
    _require(train["uncertainty_contract_required_before_scoring"] is True)
    _require(analysis["train_result_sha256"] == result)
    _require(analysis["train_manifest_sha256"] == _digest(train))
    _require(_digest(analysis) == ANALYSIS_CONTRACT_SHA256)
    families = train["families"]
    _require(type(families) is list)
    _match(
        analysis["families"],
        [
            {key: family[key] for key in ("name", "seeds", "arms", "contrasts")}
            | {"final_counts": family["expected_final_counts"]}
            for family in families
        ],
    )
    _match(
        manifest,
        {
            "train_manifest": train,
            "analysis_contract": analysis,
            "training_bundles": [item["reference"] for item in bundles],
            "protocol_id": "continual_mechanism_confirmation_final_scoring_v1",
            "scope_record_sha256": manifest["scope_record_sha256"],
            "training_source_map_sha256": manifest["training_source_map_sha256"],
            "training_adapter_sha256": manifest["training_adapter_sha256"],
            "analysis_contract_sha256": ANALYSIS_CONTRACT_SHA256,
            "evaluation_endpoints": _ENDPOINTS,
            "global_facts_match_required": True,
            "global_live_state_before_final_required": True,
            "global_live_state_after_final_required": True,
            "outer_selection_scored": False,
        },
    )
    _report(request, audit, analysis, bundles, result)
    return families


def _report(request: _Row, audit: _Row, analysis: _Row, bundles: list[_Row], result: str) -> None:
    identity = _digest(request["manifest"])
    for body in (request, audit):
        _require(body["manifest_sha256"] == identity)
        _require(body["analysis_contract_sha256"] == ANALYSIS_CONTRACT_SHA256)
        _require(body["reference_report_sha256"] == REFERENCE_REPORT_SHA256)
    report = request["reference_report"]
    _match(
        report,
        {
            "schema_id": "p67_confirmation_scoring_train_references_v1",
            "scoring_manifest_sha256": identity,
            "analysis_contract": analysis,
            "analysis_contract_sha256": ANALYSIS_CONTRACT_SHA256,
            "training_cost_facts_reference_sha256": result,
            "bundles": bundles,
            "validation_scope": "complete_train_bundle_readback_and_bound_reference_bytes_only",
            "final_release_authorized": False,
            "confirmation_source_constructed": False,
            "outer_selection_scored": False,
            "final_released": False,
        },
    )
    # Published reference bytes include indentation and LF, unlike the nested declarations.
    saved = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    _require(len(saved) == REFERENCE_REPORT_BYTES)
    _require(sha256(saved).hexdigest() == REFERENCE_REPORT_SHA256)


def _role(event: _Row, view: _Row) -> str:
    digest, ids = event["role_sha256"], event["sample_ids"]
    _require(type(digest) is str and re.fullmatch("[a-f0-9]{64}", digest) is not None)
    _require(type(ids) is list and len(ids) == view["example_count"])
    _require(all(type(i) is str and i and i.isascii() and "\x00" not in i for i in ids))
    _require(len(set(ids)) == len(ids))
    _match(event, {**view, "role_sha256": digest, "sample_ids": ids})
    return digest


def _kind(arm: str) -> str:
    # Frozen arm declarations in the admitted six-family manifest.
    if arm.startswith("backprop_"):
        return "backprop"
    if arm == "ordinary_pc" or arm.startswith("pc_"):
        return "pc"
    return "circadian"


def _events(observed: _Row, families: list[_Row]) -> None:
    releases = iter(observed["release_events"])
    sources = iter(observed["source_events"])
    predictions = iter(observed["prediction_events"])
    kinds: Counter[str] = Counter()
    examples = 0
    shared: dict[tuple[int, str], bytes] = {}
    for family in families:
        for seed in family["seeds"]:
            roles = {}
            for phase, count in zip(("a", "b"), family["expected_final_counts"], strict=True):
                view = dict(family=family["name"], seed=seed, phase=phase, example_count=count)
                event = next(releases)
                digest = _role(event, view)
                # Two families share the same phase and seed. Their private role facts must agree.
                facts = _json({key: value for key, value in event.items() if key != "family"})
                _require(shared.setdefault((seed, phase), facts) == facts)
                for field in ("test_input", "test_target"):
                    _match(next(sources), {**view, "field": field})
                roles[phase] = {**view, "role_sha256": digest}
            for arm in family["arms"]:
                # The middle call uses a B checkpoint with the original A role.
                for endpoint in _ENDPOINTS:
                    event = next(predictions)
                    kind = _kind(arm)
                    role = roles[endpoint[0]]
                    correct = event["result"]["correct_count"]
                    _require(type(correct) is int and 0 <= correct <= role["example_count"])
                    _match(
                        event,
                        {
                            **role,
                            "arm": arm,
                            "endpoint": endpoint,
                            "checkpoint": endpoint[-1],
                            "model_kind": kind,
                            "returned": True,
                            "result": {"correct_count": correct, "failure": None},
                        },
                    )
                    kinds[kind] += 1
                    examples += role["example_count"]
    _require(not any(list(stream) for stream in (releases, sources, predictions)))
    _match({name: kinds[name] for name in KINDS}, KINDS)
    _require(examples == COUNTS["prediction_examples"])


def _observation(row: _Row, families: list[_Row]) -> _Row:
    public = {"source_provenance_verified": False, **COUNTS}
    fields: _Row = {
        "schema_id": "p67_confirmation_final_observation_v1",
        "validation_scope": "actual_final_calls_for_supplied_held_inventory_only",
        "by_model_kind": KINDS,
        **public,
    }
    for key in ("release_events", "source_events", "prediction_events"):
        _require(type(row[key]) is list)
        fields[key] = row[key]
    _match(row, fields)
    _require(len(row["release_events"]) == COUNTS["release_successes"])
    _require(len(row["prediction_events"]) == COUNTS["prediction_returns"])
    _require(len(row["source_events"]) == COUNTS["input_reads"] + COUNTS["target_reads"])
    _events(row, families)
    return public


def scoring_links(bodies: dict[str, _Row], plan: _Plan) -> dict[str, _Row]:
    """Expose only guard counters after checking both recorded score receipts."""
    try:
        rows = {}
        for label, suffix in (("original", ""), ("repeat", "-repeat")):
            root = _SCORED + suffix + "/confirmation-scored."
            audit = bodies[root + "audit.json"]
            families = _links(bodies[root + "request.json"], audit, bodies, plan)
            rows[label] = _observation(audit["final_observation"], families)
        return rows
    except (
        KeyError,
        IndexError,
        StopIteration,
        AttributeError,
        TypeError,
        ValueError,
        OverflowError,
    ):
        raise ValueError("invalid scoring receipt links") from None
