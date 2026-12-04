"""Fixed task-mix comparison through the existing candidate app; no model loader."""

from dataclasses import asdict
import json
from math import isfinite
from typing import Any

from src.app.clm_replay_candidate import run_clm_replay_candidate
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, default=asdict)


def require_source_match(actual, reference):
    """Compare original paid source facts; consent is a new explicit input only."""
    differences = []

    def compare(a, b):
        if type(a) is float and type(b) is float:
            if not isfinite(a) or not isfinite(b) or abs(a - b) > 2e-6:
                raise ValueError("saved native source numeric reference differs")
            differences.append(abs(a - b))
        elif type(a) is dict and type(b) is dict and a.keys() == b.keys():
            for key in a:
                compare(a[key], b[key])
        elif type(a) is list and type(b) is list and len(a) == len(b):
            for x, y in zip(a, b, strict=True):
                compare(x, y)
        elif type(a) is not type(b) or a != b:
            raise ValueError("saved native source metadata/receipt/work reference differs")

    keys = ("rows", "stream", "raw_readouts", "frozen_A_probabilities", "learner_work")
    for key in keys:
        compare(actual[key], reference[key])
    for key in ("identity", "control_probabilities"):
        if key in reference:
            compare(actual[key], reference[key])
    if "torch_version" in reference:
        # Public TorchVersion is a str subclass; JSON saves its exact string text.
        # Only this metadata field normalizes representation; counts stay strict.
        version = actual["torch_version"]
        if not isinstance(version, str):
            raise ValueError("saved native source version reference differs")
        compare(str(version), reference["torch_version"])
    return max(differences, default=0.0)


def run_pair(
    source, history, plan, readout, report, *, source_report, reference, comparison, **options
):
    """Consume one ordinary CLI candidate call, then fixed equal-dose control."""
    if comparison or plan != (0, 1, 0, 1, 0, 1) or len(history) != 2:
        raise ValueError("one fresh fixed comparison required")
    error = require_source_match(source_report, reference)
    comparison.update(complete=False, source_max_abs_error=error, arms={"replay": report})
    source_pin = encoded({k: v for k, v in source_report.items() if k != "paired_replay_candidate"})
    original_save = options["save"]

    def require_source_report():
        if (
            encoded({k: v for k, v in source_report.items() if k != "paired_replay_candidate"})
            != source_pin
        ):
            raise ValueError("completed source report changed during comparison")

    def save():
        require_source_report()
        before = source_report["raw_readouts"][-1]["probabilities"]
        for arm in comparison["arms"].values():
            reads = arm.get("readouts", [])
            if reads:
                observed = reads[0]["probabilities"]
                if any(
                    abs(x - y) > 2e-6
                    for a, b in zip(before, observed, strict=True)
                    for x, y in zip(a, b, strict=True)
                ):
                    raise ValueError("fresh candidate before readout differs from shared source")
        original_save()
        require_source_report()

    try:
        run_clm_replay_candidate(
            source, history, plan, readout, report, **{**options, "save": save}
        )
        first_pin = encoded(report)
        control: dict[str, Any] = {}
        comparison["arms"]["return_only"] = control

        def save_control():
            if encoded(report) != first_pin:
                raise ValueError("completed replay arm changed during return-only control")
            save()

        run_clm_replay_candidate(
            source,
            history,
            (1, 1, 1, 1, 1, 1),
            readout,
            control,
            **{
                **options,
                "save": save_control,
                "budget": ToyBudgetSession(ToyExecutionBudget(max_training_updates=6), lambda: 0.0),
                "replay_budget": ToyBudgetSession(
                    ToyExecutionBudget(max_replay_examples=18), lambda: 0.0
                ),
            },
        )
        comparison["complete"] = True
        save_control()
    except Exception as failure:
        comparison.update(complete=False, error=f"{type(failure).__name__}: {failure}"[:512])
        original_save()
        raise
    return comparison


def score_pair(comparison):
    """Existing cached temporal metrics only after both fixed doses completed."""
    from scripts.run_clm_temporal_sequence import _score_cached
    from scripts.run_temporal_decision_reference import _metric_difference
    from src.core.temporal_decision_sequence import temporal_examples

    if comparison.get("complete") is not True or set(comparison["arms"]) != {
        "replay",
        "return_only",
    }:
        raise ValueError("complete fixed paired comparison required before scoring")
    scores: dict[str, Any] = {}
    examples = temporal_examples("after_return", "outer_selection")
    for arm in comparison["arms"].values():
        if (
            arm.get("complete") is not True
            or arm["update_budget_commits"] != 6
            or arm["replay_budget_rows"] != 18
            or len(arm["readouts"]) != 2
        ):
            raise ValueError("both fixed paid candidate doses required before scoring")
    for name, arm in comparison["arms"].items():
        scores[name] = {}
        for raw in arm["readouts"]:
            evaluation, count = _score_cached(raw["probabilities"], examples)
            scores[name][raw["phase"]] = evaluation
            if count != 8:
                raise ValueError("complete four-case cached readout required")
    return dict(
        arms=scores,
        replay_minus_return_only=_metric_difference(
            scores["replay"]["after"]["metrics"], scores["return_only"]["after"]["metrics"]
        ),
        cached_typed_decodes=32,
    )
