"""Check historical row addresses with invented tied scores and inert bundle metadata."""

from copy import deepcopy
import json
from typing import Any

import pytest

from src.app.historical_development_pointers import bind_cells

Row = dict[str, Any]
_GEOMETRY = {"gating": 3, "replay": 8, "sleep": 9, "schedule": 11, "combined": 17, "parent": 8}
_PRIVATE = "DO_NOT_EXPOSE"


def _scores(name: str) -> Row:
    # A zero base leaves the ratio undefined. Every arm has the same scores,
    # so swapping two pointers cannot be detected by numeric equality alone.
    scores: Row = {
        "a_after_a": 0.0,
        "a_after_b": 0.25,
        "b_after_b": 0.75,
        "final_mean_task_accuracy": 0.5,
    }
    if name == "gating":
        scores["signed_forgetting"] = -0.25
    else:
        scores.update(signed_forgetting_a=-0.25, retention_ratio_a=None)
    return scores


def _invented() -> tuple[list[Row], dict[str, list[Row]]]:
    cells: list[Row] = []
    bindings: dict[str, list[Row]] = {}
    for group, (family, width) in enumerate(_GEOMETRY.items()):
        pilot = family in ("gating", "replay")
        arms = [f"method_{i}" for i in range(width)]
        start = 1 if pilot else 10 * group
        seeds = [start, start + 1, start + 2]
        saved: list[Row] = []
        for i, seed in enumerate(seeds):
            methods: list[Row] = []
            for slot, arm in enumerate(arms):
                if pilot:
                    pointer = f"/seed_results/{i}/methods/{slot}/development"
                    methods.append({"method": arm, "development": _scores(family)})
                else:
                    pointer = f"/scored_seeds/{i}/arms/{slot}"
                    methods.append({"name": arm, **_scores(family)})
                cells.append(
                    {
                        "family": family,
                        "seed": seed,
                        "arm": arm,
                        "scores": _scores(family),
                        "result_pointer": pointer,
                    }
                )
            saved.append({"seed": seed, "methods" if pilot else "arms": methods, "raw": _PRIVATE})
        result = {"seed_results" if pilot else "scored_seeds": saved}
        repeat = deepcopy(result)
        bindings[family] = []
        for i, seed in enumerate(seeds):
            prefix = (
                f"/seed_results/{i}/source_role" if pilot else f"/train_facts/seed_results/{i}/role"
            )
            bindings[family].append(
                {
                    "seed": seed,
                    "arms": arms,
                    "setting_pointer": (
                        f"/original_inputs/original_scope/manifest/families/{group}"
                        "/development_manifest_json"
                    ),
                    "original_bundle": 2 * group,
                    "repeat_bundle": 2 * group + 1,
                    "role_counts_pointer": prefix + "_counts",
                    "role_hashes_pointer": prefix + "_hashes",
                    "original_result": result,
                    "repeat_result": repeat,
                }
            )
    assert len(cells) == 168
    return cells, bindings


def test_all_cells_resolve_to_public_addresses_even_when_scores_tie():
    cells, bindings = _invented()
    by_key = {
        (family, row["seed"]): {
            key: row[key]
            for key in (
                "setting_pointer",
                "original_bundle",
                "repeat_bundle",
                "role_counts_pointer",
                "role_hashes_pointer",
            )
        }
        for family, group in bindings.items()
        for row in group
    }
    expected = [
        {
            "cell_index": i,
            **{k: cell[k] for k in ("family", "seed", "arm", "result_pointer")},
            **by_key[cell["family"], cell["seed"]],
        }
        for i, cell in enumerate(cells)
    ]
    actual = bind_cells(cells, bindings)
    assert actual == expected
    for row, wanted in zip(actual, expected, strict=True):
        assert all(type(row[key]) is type(value) for key, value in wanted.items())
    assert _PRIVATE not in json.dumps(actual)


@pytest.mark.parametrize(
    "fault",
    [
        "truncated",
        "swapped_pointer",
        "gating_score",
        "replay_alias",
        "stored_seed",
        "stored_order",
        "undefined",
        "setting",
        "role",
        "bundle",
        "cell_name",
    ],
)
def test_single_drift_refuses_the_complete_projection(fault):
    cells, bindings = _invented()
    last = bindings["parent"][-1]
    if fault == "truncated":
        cells.pop()
    elif fault == "swapped_pointer":
        cells[0]["result_pointer"] = cells[1]["result_pointer"]
    elif fault == "gating_score":
        seed = bindings["gating"][0]["repeat_result"]["seed_results"][0]
        seed["methods"][0]["development"]["signed_forgetting"] = -0.25000000000001
    elif fault == "replay_alias":
        seed = bindings["replay"][0]["original_result"]["seed_results"][0]
        seed["methods"][0]["development"]["a_after_a"] = False
    elif fault == "stored_seed":
        last["original_result"]["scored_seeds"][-1]["seed"] = last["seed"] - 1
    elif fault == "stored_order":
        last["repeat_result"]["scored_seeds"][-1]["arms"].reverse()
    elif fault == "undefined":
        last["repeat_result"]["scored_seeds"][-1]["arms"][-1]["retention_ratio_a"] = 0.0
    elif fault == "setting":
        last["setting_pointer"] = bindings["sleep"][0]["setting_pointer"]
    elif fault == "role":
        last["role_hashes_pointer"] = last["role_counts_pointer"]
    elif fault == "bundle":
        bindings["gating"][0]["original_bundle"] = False
    else:
        cells[-1]["arm"] = cells[-2]["arm"]
    with pytest.raises(ValueError) as refusal:
        bind_cells(cells, bindings)
    assert _PRIVATE not in str(refusal.value)
