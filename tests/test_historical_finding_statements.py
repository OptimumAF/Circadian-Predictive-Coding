"""Inert crosswalk declarations. No reader, score or interval producer is needed."""

from copy import deepcopy
from typing import Any

import pytest

import src.app.historical_finding_statements as rows

Record = dict[str, Any]
PRIMARY = ("final_mean_task_accuracy", "signed_forgetting_a")
SECONDARY = ("a_after_a", "a_after_b", "b_after_b")
SEEDS = list(range(101, 111))
ONE = ("H1",)
TWO = ("H2",)
THREE = ("H3",)
FOUR = ("H4",)
ALL = ("H1", "H2", "H3", "H4")
UNRESOLVED = "unresolved_zero_included"
INELIGIBLE = "interval_ineligible"
SINGLE = "declared_family_contrast_only"
SYSTEM = "full_system_or_control_context_not_isolated_mechanism"

# Stored declarations, including different endpoint statuses in the same pair.
Pair = tuple[str, str, tuple[str, ...], tuple[str, ...]]


def _ordinary(count: int, context: tuple[str, ...]) -> list[Pair]:
    return [(f"toy_{i}", "base", context, ()) for i in range(count)]


PAIRS: dict[str, list[Pair]] = {
    "gating": _ordinary(1, ONE),
    "replay": [("backprop_on", "backprop_off", THREE, PRIMARY[:1]), *_ordinary(2, THREE)],
    "sleep": [
        ("structure_only", "neutral_sham", TWO, ()),
        ("homeostasis_only", "neutral_sham", THREE, PRIMARY),
        ("gating_reset", "neutral_sham", ("H1", "H3"), ()),
    ],
    "schedule": [
        ("backprop_periodic", "backprop_no_sleep", FOUR, PRIMARY[1:]),
        ("backprop_adaptive", "backprop_no_sleep", FOUR, PRIMARY),
        ("backprop_adaptive", "backprop_periodic", FOUR, PRIMARY[1:]),
        ("pc_adaptive", "pc_no_sleep", FOUR, PRIMARY),
        ("neutral_adaptive", "neutral_no_sleep", FOUR, PRIMARY),
        *_ordinary(4, FOUR),
    ],
    "combined": _ordinary(22, ALL),
    "parent": _ordinary(20, TWO),
}


def _counts(included: int, unavailable: int) -> Record:
    return {
        UNRESOLVED: included,
        INELIGIBLE: unavailable,
        "directional_left_favorable": 0,
        "directional_left_unfavorable": 0,
    }


def _metric(name: str, constant: bool) -> Record:
    # Literal tokens to check preservation. They are never used for inference.
    interval = {"lower": -0.25, "upper": 0.0, "confidence_level": 0.95}
    return {
        "metric": name,
        "primary_endpoint": name in PRIMARY,
        "preferred_direction": "lower" if name == "signed_forgetting_a" else "higher",
        "units": "accuracy_fraction",
        "summary": {
            "observations": [
                {"seed": seed, "value": 0.0 if constant or seed < 106 else -0.25, "reason": None}
                for seed in SEEDS
            ],
            "planned_seed_count": 10,
            "observed_seed_count": 10,
            "observed_mean": 0.0 if constant else -0.125,
            "observed_sample_standard_deviation": 0.0 if constant else 0.125,
            "observed_minimum": 0.0 if constant else -0.25,
            "observed_maximum": 0.0,
            "mean": 0.0 if constant else -0.125,
            "standard_error": 0.0 if constant else 0.05,
            "marginal_interval": None if constant else {**interval, "statement_count": 1},
            "simultaneous_interval": (
                None if constant or name in SECONDARY else {**interval, "statement_count": 116}
            ),
            "interval_status": "zero_observed_variance" if constant else "estimated",
        },
    }


def _findings() -> Record:
    contract = []
    analysis = []
    statements = []
    members: dict[str, list[str]] = {key: [] for key in ALL}
    for index, (family, pairs) in enumerate(PAIRS.items()):
        declarations = [[left, right] for left, right, _, _ in pairs]
        contract.append({"name": family, "contrasts": declarations, "seeds": SEEDS.copy()})
        contrasts = []
        for position, (left, right, context, inactive) in enumerate(pairs):
            metrics = [_metric(name, name in inactive) for name in SECONDARY + PRIMARY]
            contrasts.append({"left": left, "right": right, "metrics": metrics})
            for slot in (3, 4):
                metric = metrics[slot]
                name = metric["metric"]
                key = f"{family}/{left}/{right}/{name}"
                for label in context:
                    members[label].append(key)
                pointer = f"/analysis/families/{index}/contrasts/{position}/metrics/{slot}"
                statements.append(
                    {
                        "statement_id": key,
                        "family": family,
                        "left": left,
                        "right": right,
                        "metric": name,
                        "preferred_direction": metric["preferred_direction"],
                        "units": "accuracy_fraction",
                        "summary": deepcopy(metric["summary"]),
                        "classification": INELIGIBLE if name in inactive else UNRESOLVED,
                        "hypothesis_context": list(context),
                        "attribution_scope": SYSTEM if family == "combined" else SINGLE,
                        "secondary_endpoint_summaries": deepcopy(metrics[:3]),
                        "source_pointer": pointer,
                    }
                )
        analysis.append({"name": family, "contrasts": contrasts})
    return {
        "original_report": {
            "analysis_contract": {"families": contract, "primary_metrics": list(PRIMARY)},
            "analysis": {"families": analysis},
        },
        "primary_statement_count": 116,
        "primary_statements": statements,
        "coverage": {"statement_classifications": _counts(105, 11)},
        "hypothesis_conclusions": [
            {
                "hypothesis_id": name,
                "statement_ids": members[name],
                "context_classification_counts": totals,
            }
            for name, totals in zip(
                ALL, [_counts(48, 0), _counts(86, 0), _counts(51, 3), _counts(54, 8)], strict=True
            )
        ],
    }


def test_overlapping_declarations_with_both_directions_and_unavailable_intervals() -> None:
    findings = _findings()
    rows.validate_statements(findings)
    statements = findings["primary_statements"]
    assert statements[2]["classification"] == INELIGIBLE
    assert statements[3]["classification"] == UNRESOLVED
    assert statements[12]["hypothesis_context"] == ["H1", "H3"]
    assert statements[32]["hypothesis_context"] == list(ALL)


@pytest.mark.parametrize(
    "fault",
    [
        "lost_tail",
        "duplicate",
        "reordered_pair",
        "contract_swap",
        "cross_link",
        "primary_alias",
        "secondary_sibling",
        "secondary_order",
        "extra_key",
        "classification",
        "marginal_fallback",
        "combined_scope",
        "overlap",
        "context_order",
        "context_count",
        "count_alias",
        "hypothesis_order",
    ],
)
def test_refuse_inconsistent_declarations(fault: str) -> None:
    findings = _findings()
    statements = findings["primary_statements"]
    contexts = findings["hypothesis_conclusions"]
    report = findings["original_report"]
    first = statements[0]
    match fault:
        case "lost_tail":
            statements.pop()
        case "duplicate":
            statements[-1] = deepcopy(statements[-2])
        case "reordered_pair":
            statements[0], statements[1] = statements[1], statements[0]
        case "contract_swap":
            report["analysis_contract"]["families"][0]["contrasts"][0].reverse()
        case "cross_link":
            first["source_pointer"] = statements[1]["source_pointer"]
        case "primary_alias":
            first["summary"]["observations"][0]["value"] = False
        case "secondary_sibling":
            statements[1]["secondary_endpoint_summaries"][1]["summary"]["mean"] = 0.25
        case "secondary_order":
            first["secondary_endpoint_summaries"].reverse()
        case "extra_key":
            first["summary"]["pid"] = 1
            report["analysis"]["families"][0]["contrasts"][0]["metrics"][3]["summary"]["pid"] = 1
        case "classification":
            statements[2]["classification"] = UNRESOLVED
            statements[3]["classification"] = INELIGIBLE
        case "marginal_fallback":
            first["summary"]["simultaneous_interval"] = None
            source = report["analysis"]["families"][0]["contrasts"][0]["metrics"][3]
            source["summary"]["simultaneous_interval"] = None
        case "combined_scope":
            statements[32]["attribution_scope"] = SINGLE
        case "overlap":
            statements[12]["hypothesis_context"].remove("H3")
        case "context_order":
            ids = contexts[1]["statement_ids"]
            ids[0], ids[1] = ids[1], ids[0]
        case "context_count":
            contexts[2]["context_classification_counts"] = _counts(50, 4)
        case "count_alias":
            findings["coverage"]["statement_classifications"]["directional_left_favorable"] = False
        case "hypothesis_order":
            contexts[2], contexts[3] = contexts[3], contexts[2]
        case _:
            pytest.fail(f"unknown fault {fault}")
    with pytest.raises(ValueError):
        rows.validate_statements(findings)
