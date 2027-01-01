"""Admit only the complete repeated P6.12a findings for a historical crosswalk."""

from __future__ import annotations

from hashlib import sha256
import json
from typing import Any

from src.app.historical_factor_work import _canonical, _decode
from src.app.historical_finding_statements import validate_statements

_Row = dict[str, Any]

# docs/p612-confirmation-findings.md and docs/p611-confirmation-report.md.
PINS = {
    f"p612-confirmation-findings{suffix}-pure/findings.result.json": (
        9_069_422,
        "89de3237ac7deb6ca443d3e2f9a19038331f322ab3659763e785b4dabdecad95",
    )
    for suffix in ("", "-repeat")
}
REPORT_ID = {
    "sha256": "363ed97dba808281d13224526b4b36614ae452188cade256992b530b6ab03088",
    "byte_count": 7_537_678,
}
DECLARATIONS: _Row = {
    "schema_id": "p612_complete_primary_confirmation_findings_v1",
    "analysis_contract_sha256": "5e33ef28862bcdf9d92fe14dd6cf6b71672a2336ffd760a1214ef04666b594b1",
    "comparison_sign": "left_minus_right",
    "primary_statement_count": 116,
    "score_role": "independent_confirmation_final_test",
    "replication": {
        "unit": "source_seed_within_declared_family",
        "planned_seeds_per_vector": 10,
        "distinct_source_seeds": 50,
        "deterministic_repeat_adds_replications": False,
        "families_pooled": False,
    },
    "coverage": {
        "original_report": {
            "cells": 560,
            "arm_vectors": 336,
            "paired_vectors": 290,
            "metric_vectors": 626,
            "seed_observations": 6260,
            "primary_contrast_statements": 116,
            "null_seed_observations": 2,
            "negative_seed_observations": 935,
            "interval_status_counts": {
                "estimated": 535,
                "zero_observed_variance": 35,
                "descriptive_only": 54,
                "incomplete_observations": 2,
            },
            "available_simultaneous_primary_intervals": 105,
            "successful_cells": 560,
            "failed_cells": 0,
        },
        "statement_classifications": {
            "unresolved_zero_included": 105,
            "interval_ineligible": 11,
            "directional_left_favorable": 0,
            "directional_left_unfavorable": 0,
        },
    },
    "interpretation_rules": {
        "intervals": "original_student_t_df9_bonferroni_116_model_based",
        "zero_inclusion": "unresolved_not_equivalence_or_broad_rejection",
        "ineligible": "original_status_and_observations_retained_no_interval_fabrication",
        "secondary": "descriptive_not_replacement_for_primary_simultaneous_family",
        "negative_values": "raw_signed_values_not_all_regressions_preferred_direction_matters",
        "hypotheses": "unresolved_primary_evidence_and_pending_tradeoff_synthesis_no_vote",
    },
    "pending_acceptance": [
        "P6.12b development/tuning/activity/cost/failure synthesis and complete IO publication/readback"
    ],
    "validation_scope": "pure_complete_declared_report_and_primary_interpretation_only_not_current_source_or_io_proof",
    "original_p612_acceptance_complete": False,
    "fresh_official_reader_authority": False,
    "new_training_scoring_or_final_source_access": False,
}

# These exact historical seals come from continual_confirmation_findings.
# Pending decisions describe this appendix at production time only.
HYPOTHESES = (
    ("H1", "Plasticity control", "chemical gating retention/adaptation tradeoff"),
    (
        "H2",
        "Structural adaptation",
        "accuracy/capacity or compute tradeoff against fixed and scheduled growth",
    ),
    ("H3", "Consolidation", "replay/homeostasis contribution beyond added exposure and updates"),
    ("H4", "Scheduling", "adaptive versus periodic sleep tradeoff at the declared budget"),
)
REMAINING_UNCERTAINTY = {
    "H1": "Read both A endpoints: weaker A-after-A can reduce signed forgetting without improving retention. Integrate complete treatment/activity and cost evidence.",
    "H2": "Integrate actual initial/A/B and transient capacities, growth controls and costs; a primary sign alone does not establish a capacity/compute tradeoff.",
    "H3": "Integrate matched baseline replay identities, applied/rejected exposure and homeostasis activity; additional updates are not an independent consolidation benefit.",
    "H4": "Integrate actual adaptive/periodic attempts, commits, inactivity and work. An inactive policy does not establish a beneficial scheduling mechanism.",
}
CONCLUSIONS = [
    {
        "hypothesis_id": identifier,
        "title": title,
        "question": question,
        "status": "unresolved",
        "decision_scope": "primary_confirmation_evidence_tradeoff_synthesis_pending",
        "interpretation": "not_equivalence_or_broad_rejection; no automatic vote or isolated mechanism inference from full-system comparisons",
        "remaining_uncertainty": REMAINING_UNCERTAINTY[identifier],
    }
    for identifier, title, question in HYPOTHESES
]


def _same(left: object, right: object) -> None:
    if _canonical(left) != _canonical(right):
        raise ValueError("historical findings declaration differs")


def _check_report(findings: _Row) -> None:
    report = findings["original_report"]
    pretty = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")
    _same({"byte_count": len(pretty), "sha256": sha256(pretty).hexdigest()}, REPORT_ID)
    _same(findings["report_identity"], REPORT_ID)
    _same(findings["coverage"]["original_report"], report["coverage"])
    _same(findings["replication"], report["replication"])
    _same(findings["analysis_contract_sha256"], report["analysis"]["contract_sha256"])
    _same(findings["score_role"], report["analysis"]["evaluation_role"])
    for name in ("comparison_sign", "primary_statement_count"):
        _same(findings[name], report["analysis_contract"][name])


def _project(findings: _Row) -> _Row:
    payload = {"report_identity", "original_report", "primary_statements", "hypothesis_conclusions"}
    _same({k: v for k, v in findings.items() if k not in payload}, DECLARATIONS)
    _check_report(findings)
    statements = findings["primary_statements"]
    conclusions = findings["hypothesis_conclusions"]
    if type(statements) is not list or len(statements) != findings["primary_statement_count"]:
        raise ValueError("missing primary statements")
    context = {"statement_ids", "context_classification_counts"}
    if type(conclusions) is not list or len(conclusions) != len(CONCLUSIONS):
        raise ValueError("missing historical decisions")
    for row, expected in zip(conclusions, CONCLUSIONS, strict=True):
        if not context.issubset(row):
            raise ValueError("missing decision context")
        _same({k: v for k, v in row.items() if k not in context}, expected)
    # Check each internal pointer and overlapping membership before dropping
    # pointers and the embedded report from the public view.
    validate_statements(findings)
    return {
        "primary_statements": [
            {k: v for k, v in row.items() if k != "source_pointer"} for row in statements
        ],
        "hypothesis_conclusions": conclusions,
    }


def build_view(bodies: dict[str, bytes]) -> _Row:
    """Check both original byte pins before decoding their common content once."""
    if type(bodies) is not dict or bodies.keys() != PINS.keys():
        raise ValueError("expected both historical findings files")
    for name, (size, digest) in PINS.items():
        raw = bodies[name]
        if type(raw) is not bytes or len(raw) != size or sha256(raw).hexdigest() != digest:
            raise ValueError("historical findings byte pin differs")
    first, second = bodies.values()
    if first != second:
        raise ValueError("historical findings repeat differs")
    try:
        return _project(_decode(first))
    except (ValueError, LookupError, TypeError, AttributeError, RecursionError, OverflowError):
        raise ValueError("invalid historical findings") from None
