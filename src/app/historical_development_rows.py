"""Check decoded P6.12 display rows in place, without opening source bundles."""

from math import isclose, isfinite
from typing import Any

_Row = dict[str, Any]
_COUNTS = {
    "gating": (3, 1),
    "replay": (8, 3),
    "sleep": (9, 3),
    "schedule": (11, 9),
    "combined": (17, 22),
    "parent": (8, 20),
}
_ENDPOINTS = ("a_after_a", "a_after_b", "b_after_b")
_MEAN = "final_mean_task_accuracy"
_RATIO = "retention_ratio_a"


def _require(ok: bool, section: str) -> None:
    if not ok:
        raise ValueError(f"historical development {section} differs")


def _check_scores(scores: _Row, fields: tuple[str, ...], gating: bool) -> None:
    expected = set(fields) if gating else {*fields, _RATIO}
    _require(type(scores) is dict and scores.keys() == expected, "score fields")
    for field in _ENDPOINTS:
        value = scores[field]
        _require(type(value) in (int, float) and 0 <= value <= 1, "accuracy fraction")
    aa, ab, bb = (scores[field] for field in _ENDPOINTS)
    for key, target in ((_MEAN, (ab + bb) / 2), (fields[-1], aa - ab)):
        value = scores[key]
        # Keep the pilot's original tolerance without rounding its saved values.
        if gating:
            _require(
                type(value) in (int, float) and isclose(value, target, rel_tol=0, abs_tol=1e-12),
                "gating metric",
            )
        else:
            _require(type(value) is type(target) and value == target, "derived metric")
    if not gating:
        ratio = scores[_RATIO]
        if aa == 0:
            _require(ratio is None, "undefined retention")
        else:
            _require(type(ratio) is float and isfinite(ratio) and ratio == ab / aa, "retention")


def _check_seed(family: _Row, index: int, seed: int, cells: list[_Row], pairs: list[_Row]) -> None:
    name = family["name"]
    projected = name in ("gating", "replay")
    fields = _ENDPOINTS + (
        _MEAN,
        "signed_forgetting" if name == "gating" else "signed_forgetting_a",
    )
    by_arm = {}
    for position, (cell, arm) in enumerate(zip(cells, family["arms"], strict=True)):
        pointer = (
            f"/seed_results/{index}/methods/{position}/development"
            if projected
            else f"/scored_seeds/{index}/arms/{position}"
        )
        _require(
            type(cell) is dict
            and cell.keys() == {"family", "seed", "arm", "scores", "result_pointer"}
            and cell["family"] == name
            and type(cell["seed"]) is int
            and cell["seed"] == seed
            and cell["arm"] == arm
            and cell["result_pointer"] == pointer,
            "ordered cell",
        )
        _check_scores(cell["scores"], fields, name == "gating")
        by_arm[arm] = cell["scores"]

    origin = (
        "projection_of_original_cells_and_prospective_pair"
        if projected
        else "original_stored_contrast"
    )
    for position, (pair, contrast) in enumerate(zip(pairs, family["contrasts"], strict=True)):
        left, right = contrast
        pair_pointer = None if projected else f"/scored_seeds/{index}/contrasts/{position}"
        _require(
            type(pair) is dict
            and pair.keys()
            == {"family", "seed", "left", "right", "origin", "result_pointer", "differences"}
            and pair["family"] == name
            and type(pair["seed"]) is int
            and pair["seed"] == seed
            and (pair["left"], pair["right"]) == (left, right)
            and pair["origin"] == origin
            and pair["result_pointer"] == pair_pointer,
            "ordered contrast",
        )
        saved = pair["differences"]
        _require(type(saved) is dict and saved.keys() == set(fields), "contrast fields")
        for field in fields:
            delta = by_arm[left][field] - by_arm[right][field]
            _require(type(saved[field]) is type(delta) and saved[field] == delta, "paired value")


def _check_manifest(family: _Row, name: str, width: int, count: int) -> None:
    _require(type(family) is dict and family["name"] == name, "family order")
    seeds, arms, contrasts = family["development_seeds"], family["arms"], family["contrasts"]
    _require(
        type(seeds) is list
        and len(seeds) == 3
        and all(type(seed) is int and seed > 0 for seed in seeds)
        and len(set(seeds)) == 3,
        "development seeds",
    )
    _require(
        type(arms) is list
        and len(arms) == width
        and all(type(arm) is str and arm.strip() == arm and arm for arm in arms)
        and len(set(arms)) == width,
        "declared arms",
    )
    _require(
        type(contrasts) is list
        and len(contrasts) == count
        and all(
            type(pair) is list
            and len(pair) == 2
            and pair[0] != pair[1]
            and all(side in arms for side in pair)
            for pair in contrasts
        )
        and len(set(map(tuple, contrasts))) == count,
        "declared contrasts",
    )


def validate_rows(cells: list[_Row], pairs: list[_Row], families: list[_Row]) -> None:
    """Require the complete ordered wire projection against its pinned manifest."""
    _require(type(cells) is list and len(cells) == 168, "cell count")
    _require(type(pairs) is list and len(pairs) == 174, "pair count")
    _require(type(families) is list and len(families) == len(_COUNTS), "family count")
    cell_start = pair_start = 0
    sources: set[int] = set()
    try:
        for family, (name, (width, count)) in zip(families, _COUNTS.items(), strict=True):
            _check_manifest(family, name, width, count)
            for index, seed in enumerate(family["development_seeds"]):
                sources.add(seed)
                _check_seed(
                    family,
                    index,
                    seed,
                    cells[cell_start : cell_start + width],
                    pairs[pair_start : pair_start + count],
                )
                cell_start += width
                pair_start += count
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("malformed historical development rows") from exc
    _require(families[0]["development_seeds"] == families[1]["development_seeds"], "shared sources")
    _require(len(sources) == 15, "distinct source seeds")
