"""Reconstruct only trusted fixed sensor records for this local C assay.

Inputs: selected JSON lists from one accepted local trajectory artifact. Outputs:
an independent native template and owned snapshots at frozen0/4/8/12 points.
This is not an external checkpoint format, authority system or general codec.
No training, prediction, diagnostics, IO or final-evaluation data is accepted.
"""

from copy import deepcopy
from dataclasses import asdict
import json
from math import isfinite
from typing import Any

import numpy as np
from src.adapters.sensor_learners import build_sensor_learner
from src.core.coupled_energy import CoupledParameters
from src.core.coupled_predictive_coding import CoupledSnapshot, CoupledWakeState
from src.core.matched_backprop import MatchedBackpropSnapshot

METHODS = ("bp", "pc", "neutral_cpc", "gated_cpc")
POINTS = (0, 4, 8, 12)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(record, fields):
    require(type(record) is dict and set(record) == set(fields), "unexpected saved sensor fields")


def plain(state):
    return json.loads(
        json.dumps(asdict(state), default=lambda array: array.tolist(), allow_nan=False)
    )


def select_inputs(document: dict[str, Any]) -> dict[str, Any]:
    """Strip every final readout/score/forecast before native assay admission."""
    require(
        type(document) is dict and document.get("status") == "complete",
        "source trajectory incomplete",
    )
    cases = document.get("cases")
    if type(cases) is not list or len(cases) != 7:
        raise ValueError("expected original seven cases")
    require(
        all(type(c) is dict and type(c.get("key")) is str for c in cases), "invalid case records"
    )
    by_key = {case["key"]: case for case in cases}
    require(
        set(by_key) == set((*METHODS, "scheduled", "periodic", "incident")),
        "duplicate or missing source cases",
    )
    selected = []
    for method in METHODS:
        case = by_key[method]
        updates = case.get("updates")
        require(
            type(updates) is list and len(updates) == 12, "ordinary source requires twelve updates"
        )
        require(
            all(type(u) is dict and type(u.get("rows")) is int and u["rows"] == 4 for u in updates),
            "ordinary source row counts differ",
        )
        require(type(case.get("initial_parameters")) is dict, "missing captured initial parameters")
        selected.append(
            dict(
                method=method,
                initial_parameters=deepcopy(case["initial_parameters"]),
                snapshots=[
                    dict(updates=n, full_state=deepcopy(updates[n - 1].get("full_state")))
                    for n in POINTS[1:]
                ],
            )
        )
    require(
        all(r["initial_parameters"] == selected[0]["initial_parameters"] for r in selected),
        "initial laws differ",
    )
    return dict(protocol="saved_sensor_inversion_probes_v1", methods=selected)


def array(value, shape):
    """Validate this fixed small shape before float coercion or allocation."""

    def visit(node, dimensions):
        if not dimensions:
            require(type(node) in (int, float) and isfinite(node), "invalid saved numeric value")
            return
        require(type(node) is list and len(node) == dimensions[0], "invalid saved array shape")
        for child in node:
            visit(child, dimensions[1:])

    visit(value, shape)
    return np.array(value, dtype=np.float64, copy=True)


def parameters(record):
    exact(record, ("hidden_weights", "hidden_biases", "output_weight", "output_bias"))
    for name in ("hidden_weights", "hidden_biases"):
        require(type(record[name]) is list and len(record[name]) == 1, "expected one hidden layer")
    return CoupledParameters(
        (array(record["hidden_weights"][0], (16, 8)),),
        (array(record["hidden_biases"][0], (1, 8)),),
        array(record["output_weight"], (8, 1)),
        array(record["output_bias"], (1, 1)),
    )


def snapshot(record, method, updates):
    fields = (
        ("format_version", "parameters")
        if method == "bp"
        else ("format_version", "parameters", "precisions", "wake_state")
    )
    exact(record, fields)
    require(
        type(record["format_version"]) is int and record["format_version"] == 1,
        "invalid snapshot version",
    )
    native_parameters = parameters(record["parameters"])
    if method == "bp":
        return MatchedBackpropSnapshot(1, native_parameters)
    require(
        type(record["precisions"]) is list
        and len(record["precisions"]) == 1
        and type(record["precisions"][0]) in (int, float)
        and record["precisions"][0] == 1.0,
        "unexpected precision",
    )
    wake = record["wake_state"]
    if method == "pc":
        require(wake is None, "ordinary PC cannot contain adaptive wake state")
    else:
        exact(
            wake,
            (
                "chemical_decay",
                "chemical_buildup_rate",
                "plasticity_sensitivity",
                "min_plasticity",
                "chemical_state",
                "plasticity_state",
                "wake_updates",
            ),
        )
        require(
            type(wake["wake_updates"]) is int and wake["wake_updates"] == updates,
            "wake count differs from recorded point",
        )
        policy = {
            name: wake[name]
            for name in (
                "chemical_decay",
                "chemical_buildup_rate",
                "plasticity_sensitivity",
                "min_plasticity",
            )
        }
        require(
            all(type(v) in (int, float) and isfinite(v) for v in policy.values()),
            "invalid wake policy",
        )
        wake = CoupledWakeState(
            **policy,
            chemical_state=array(wake["chemical_state"], (8,)),
            plasticity_state=array(wake["plasticity_state"], (8,)),
            wake_updates=updates,
        )
    return CoupledSnapshot(1, native_parameters, (1.0,), wake)


def restore_case(record: dict[str, Any]):
    """Use existing native restore validation; never mutate the initial template."""
    exact(record, ("method", "initial_parameters", "snapshots"))
    method = record["method"]
    require(type(method) is str and method in METHODS, "unsupported saved method")
    entries = record["snapshots"]
    require(type(entries) is list and len(entries) == 3, "expected three observed states")
    for expected, entry in zip(POINTS[1:], entries, strict=True):
        exact(entry, ("updates", "full_state"))
        require(
            type(entry["updates"]) is int and entry["updates"] == expected,
            "unexpected snapshot order/count",
        )
    template = build_sensor_learner(method, parameters(record["initial_parameters"]))
    zero = template.snapshot_state()
    require(plain(zero)["parameters"] == record["initial_parameters"], "initial law changed")
    if method in ("neutral_cpc", "gated_cpc"):
        wake = zero.wake_state
        require(
            wake is not None
            and wake.wake_updates == 0
            and np.all(wake.chemical_state == 0)
            and np.all(wake.plasticity_state == 1),
            "canonical zero auxiliary state differs",
        )
    states = [(0, zero)]
    for entry in entries:
        owned = template.fork()
        owned.restore_state(snapshot(entry["full_state"], method, entry["updates"]))
        restored = owned.snapshot_state()
        require(plain(restored) == entry["full_state"], "native snapshot roundtrip differs")
        states.append((entry["updates"], restored))
    require(plain(template.snapshot_state()) == plain(zero), "initial template changed")
    return template, tuple(states)
