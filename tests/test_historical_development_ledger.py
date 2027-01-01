"""Artificial P6.12 inputs. Exercise the in-memory projection after the custody boundary."""

from hashlib import sha256
import json
from typing import Any

import pytest
from test_historical_development_rows import _grid
from test_p63_audit_links import LABELS, PRIVATE, _pair

from src.app.historical_development_ledger import build_view

Row = dict[str, Any]


def _bundle(name: str, stage: str, attempt: str, plan: dict[str, tuple[int, str]]) -> Row:
    stem = {"gating": "gating-pilot", "replay": "replay-factor-pilot"}.get(
        name, f"{name}-factor-{stage}"
    )
    family = f"p63-{stem}"
    files = {}
    for role in ("request", "audit", "result"):
        length, digest = plan[LABELS[family, attempt, role]]
        files[role] = {"byte_count": length, "sha256": digest}
    request, audit = _pair(family, plan, attempt=attempt)
    audit.update(request_sha256=files["request"]["sha256"], result_sha256=files["result"]["sha256"])
    if "process_rss" in audit and attempt == "repeat":
        audit["process_rss"]["peak_bytes"] = 128
    return {
        "family": name,
        "directory": f"artifacts/runs/{family}" + ("-repeat" if attempt == "repeat" else ""),
        "files": files,
        "parts": {"request": request, "audit": audit, "result": {"private": PRIVATE}},
    }


def _ledger() -> Row:
    # Only declared identities are consumed here. Give each attempt a distinct
    # request and audit link, retaining an equal result identity across repeats.
    plan = {}
    for (family, attempt, role), label in LABELS.items():
        token = f"{family}/{role}" if role == "result" else label
        plan[label] = (len(token), sha256(token.encode()).hexdigest())
    cells, pairs, families = _grid()
    inputs: Row = {
        "schema_id": "p612_complete_current_development_inputs_v1",
        "input_catalog": {},
        "original_scope": {"manifest": {"families": families}},
        "scope_files": {},
        "source_sha256": {PRIVATE: "a" * 64},
        "source_map_sha256": "f" * 64,
        "validation_facts": {
            "unchanged_development_bundle_validations": 12,
            "unchanged_preflight_result_validations": 8,
            "complete_bundle_files": 60,
            "current_before_and_after_byte_source_bindings": True,
            "new_training_scoring_or_final_access": False,
            "fresh_confirmation_reader_authority": False,
        },
    }
    for stage, group in (("development", families), ("preflight", families[2:])):
        inputs[stage + "_bundles"] = [
            _bundle(family["name"], stage, attempt, plan)
            for family in group
            for attempt in ("original", "repeat")
        ]
    return {
        "schema_id": "p612_complete_fixed_development_ledger_v1",
        "original_inputs": inputs,
        "cells": cells,
        "paired_differences": pairs,
        "coverage": {
            "families": 6,
            "development_bundles": 12,
            "preflight_bundles": 8,
            "complete_bundle_files": 60,
            "cells": 168,
            "ordered_seed_pairs": 174,
            "original_stored_pairs": 162,
            "projected_pairs": 12,
            "family_seed_instances": 18,
            "distinct_source_seeds": 15,
        },
        "interpretation": {
            "evaluation_role": "original_outer_selection_development_not_independent_final_confirmation",
            "selection": "fixed_settings_all_arms_retained_no_score_based_candidate_selection_in_these_pilots",
            "metric_name": "final_mean_task_accuracy_describes_the_two_task_endpoint_not_the_data_role",
            "pairs": "original_left_minus_right_accuracy_fractions_no_new_metric_interval_or_hypothesis_vote",
            "replication": "three_original_seeds_per_family_gating_and_replay_share_sources_no_pooling_repeat_adds_no_replications",
            "history_scope": "six_complete_fixed_pilots_bound_by_original_confirmation_manifest_not_all_historical_tuning_campaigns",
        },
        "validation_scope": "pure_complete_stored_development_declarations_only",
        "fresh_confirmation_reader_authority": False,
        "new_training_scoring_or_final_access": False,
        "original_p612_acceptance_complete": False,
    }


def test_view_carries_original_numbers_and_limited_roles_without_source_material() -> None:
    ledger = _ledger()
    view = build_view(ledger)
    assert view["schema_id"] == "p612_historical_development_ledger_view_v1"
    assert set(view) == {
        "schema_id",
        "scope",
        "cells",
        "paired_differences",
        "costs",
        "coverage",
        "interpretation",
    }
    for key in ("cells", "paired_differences", "coverage", "interpretation"):
        assert view[key] == ledger[key]
    assert view["cells"][9]["scores"]["retention_ratio_a"] is None
    assert view["paired_differences"][13]["differences"]["a_after_b"] == -0.25
    assert view["scope"] == {
        "source_branch_sha256": {
            key: sha256(
                json.dumps(ledger[key], separators=(",", ":"), sort_keys=True).encode()
            ).hexdigest()
            for key in ("cells", "paired_differences", "coverage", "interpretation")
        },
        "source_schema_id": ledger["schema_id"],
        "validation_scope": ledger["validation_scope"],
        "fresh_confirmation_reader_authority": False,
        "new_training_scoring_or_final_access": False,
        "original_p612_acceptance_complete": False,
        "historical_only": True,
        "independent_confirmation": False,
        "repeat_adds_replications": False,
        "intervals_reported": False,
    }
    public = repr(view)
    for token in (PRIVATE, "23456789", "command", "artifacts/runs/", "source_sha256", "pid"):
        assert token not in public

    inputs = ledger["original_inputs"]
    bundles = inputs["development_bundles"] + inputs["preflight_bundles"]
    rows = view["costs"]
    assert len(rows) == 20
    for i, (bundle, row) in enumerate(zip(bundles, rows, strict=True)):
        assert row["family"] == bundle["family"]
        assert row["stage"] == ("development" if i < 12 else "preflight")
        assert row["attempt"] == ("repeat" if i % 2 else "original")
        assert row["files"] == bundle["files"]
        assert row["elapsed_seconds"] == (0.75 if i % 2 else 0.25)
        if i < 4:
            assert row["worker_peak_rss_bytes"] is None and "process_rss" not in row
        else:
            assert row["worker_peak_rss_bytes"] == (128 if i % 2 else 64)
            assert row["process_rss"]["peak_bytes"] == row["worker_peak_rss_bytes"]
            assert row["max_process_rss_bytes"] == 256 * 1024**2
            assert "pid" not in row["process_rss"]
    assert rows[0]["work"]["planned_wake_updates"] == 216
    assert rows[3]["work"]["planned_optimizer_updates"] == 684
    assert rows[4]["work"]["outer_evaluations"] == 81
    assert rows[7]["work"]["maximum_executed_optimizer_updates"] == 1014
    assert rows[8]["work"]["guard_examples"] == 5184
    assert rows[11]["work"]["persistent_labeled_array_bytes_per_seed_before_copies"] == 960
    assert rows[12]["work"]["guarded_sleep_attempts"] == 15
    assert rows[18]["work"]["persistent_labeled_array_bytes_per_seed"] == 960
    assert all("outer_evaluations" not in row["work"] for row in rows[12:])


@pytest.mark.parametrize(
    "path,value",
    [
        ("schema_id", "different"),
        ("fresh_confirmation_reader_authority", 0),
        ("new_training_scoring_or_final_access", True),
        ("original_p612_acceptance_complete", True),
        ("validation_scope", "new"),
        ("coverage.distinct_source_seeds", 18),
        ("coverage.projected_pairs", 0),
        ("interpretation.replication", "pooled"),
        ("original_inputs.validation_facts.current_before_and_after_byte_source_bindings", 1),
        ("original_inputs.schema_id", None),
        ("original_inputs.original_scope.manifest.families.1.name", "gating"),
        ("cells.0.result_pointer", None),
        ("paired_differences.2.origin", "original_stored_contrast"),
        ("original_inputs.development_bundles.1.directory", "unexpected"),
        ("original_inputs.development_bundles.3.parts.audit.request_sha256", "b" * 64),
        ("original_inputs.preflight_bundles.2.files.result.byte_count", True),
        ("original_inputs.preflight_bundles.5.parts.audit.result_sha256", "a" * 64),
        ("original_inputs.development_bundles.9.parts.audit.process_rss.peak_bytes", 1),
        (
            "original_inputs.development_bundles.11.parts.audit.reference_file_sha256.audit",
            "c" * 64,
        ),
        ("original_inputs.preflight_bundles.7.parts.audit.work.rolled_back_events", 1),
    ],
)
def test_view_refuses_a_changed_scope_row_or_cost_before_returning(path: str, value: Any) -> None:
    ledger = _ledger()
    owner: Any = ledger
    *parts, key = path.split(".")
    for part in parts:
        owner = owner[int(part)] if isinstance(owner, list) else owner[part]
    owner[key] = value
    with pytest.raises(ValueError):
        build_view(ledger)


@pytest.mark.parametrize("field", ["cells", "paired_differences", "preflight_bundles"])
def test_view_refuses_omitted_rows_or_attempts(field: str) -> None:
    ledger = _ledger()
    owner = ledger["original_inputs"] if field == "preflight_bundles" else ledger
    owner[field].pop()
    with pytest.raises(ValueError):
        build_view(ledger)
