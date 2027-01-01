"""Inert six-family ledger rows with fixed dimensions and invented values."""

from typing import Any

import pytest

from src.app.historical_development_rows import validate_rows

Row = dict[str, Any]
SHAPES = (
    ("gating", 3, 1),
    ("replay", 8, 3),
    ("sleep", 9, 3),
    ("schedule", 11, 9),
    ("combined", 17, 22),
    ("parent", 8, 20),
)
PROJECTED = "projection_of_original_cells_and_prospective_pair"
STORED = "original_stored_contrast"
FIELDS = ("a_after_a", "a_after_b", "b_after_b", "final_mean_task_accuracy")


def _scores(index: int, gating: bool) -> Row:
    # Three hand-specified patterns exercise null, above-one and fractional ratios.
    a, b, c, mean, forgetting, ratio = (
        (0.0, 0.5, 0.25, 0.375, -0.5, None),
        (0.25, 0.75, 0.75, 0.75, -0.5, 3.0),
        (0.75, 0.25, 0.75, 0.5, 0.5, 1.0 / 3.0),
    )[index % 3]
    scores: Row = dict(zip(FIELDS, (a, b, c, mean), strict=True))
    if gating:
        scores["signed_forgetting"] = forgetting
    else:
        scores.update(signed_forgetting_a=forgetting, retention_ratio_a=ratio)
    return scores


def _family(index: int, name: str, width: int, count: int) -> Row:
    # Two families share the same source labels but keep separate ledger rows.
    start = (1, 1, 4, 7, 10, 13)[index]
    arms = [f"{name}_{i}" for i in range(width)]
    pairs = [[left, right] for right in arms for left in arms if left != right]
    return dict(
        name=name,
        development_seeds=[start, start + 1, start + 2],
        arms=arms,
        contrasts=pairs[:count],
    )


def _grid() -> tuple[list[Row], list[Row], list[Row]]:
    families = [_family(i, *shape) for i, shape in enumerate(SHAPES)]
    cells: list[Row] = []
    pairs: list[Row] = []
    for family in families:
        name = family["name"]
        projected = name in ("gating", "replay")
        for i, seed in enumerate(family["development_seeds"]):
            by_arm: dict[str, Row] = {}
            for j, arm in enumerate(family["arms"]):
                scores = _scores(j, name == "gating")
                by_arm[arm] = scores
                pointer = (
                    f"/seed_results/{i}/methods/{j}/development"
                    if projected
                    else f"/scored_seeds/{i}/arms/{j}"
                )
                cells.append(
                    dict(
                        family=name,
                        seed=seed,
                        arm=arm,
                        scores=scores,
                        result_pointer=pointer,
                    )
                )
            for j, (left, right) in enumerate(family["contrasts"]):
                values = {
                    key: value - by_arm[right][key]
                    for key, value in by_arm[left].items()
                    if key != "retention_ratio_a"
                }
                pairs.append(
                    dict(
                        family=name,
                        seed=seed,
                        left=left,
                        right=right,
                        differences=values,
                        origin=PROJECTED if projected else STORED,
                        result_pointer=None if projected else f"/scored_seeds/{i}/contrasts/{j}",
                    )
                )
    assert (len(cells), len(pairs)) == (168, 174)
    return cells, pairs, families


def test_accept_complete_literal_grid_and_preserve_controls() -> None:
    cells, pairs, families = _grid()
    assert len({row["seed"] for row in cells}) == 15
    assert sum(pair["origin"] == PROJECTED for pair in pairs) == 12
    assert sum(pair["origin"] == STORED for pair in pairs) == 162
    validate_rows(cells, pairs, families)
    assert cells[9]["scores"]["retention_ratio_a"] is None
    assert cells[10]["scores"]["retention_ratio_a"] == 3.0
    assert "retention_ratio_a" not in cells[0]["scores"]
    assert pairs[0]["differences"]["signed_forgetting"] == 0.0
    assert pairs[12]["differences"]["final_mean_task_accuracy"] == 0.375
    assert pairs[13]["differences"]["a_after_b"] == -0.25
    assert pairs[-1]["result_pointer"] == "/scored_seeds/2/contrasts/19"
    assert pairs[0]["result_pointer"] is None


@pytest.mark.parametrize("drift", [5e-13, 2e-12])
def test_gating_tolerance_preserves_stored_digits_in_the_pair(drift: float) -> None:
    cells, pairs, families = _grid()
    # Only gating permits up to 1e-12 in a derived value. The pair still uses its saved value.
    fields = cells[0]["scores"]
    fields["signed_forgetting"] += drift
    difference = -0.5 - fields["signed_forgetting"]
    pairs[0]["differences"]["signed_forgetting"] = difference
    assert difference < 0
    if drift > 1e-12:
        with pytest.raises(ValueError):
            validate_rows(cells, pairs, families)
        return
    validate_rows(cells, pairs, families)
    assert pairs[0]["differences"]["signed_forgetting"] == difference


@pytest.mark.parametrize("target", ["cells", "pairs"])
@pytest.mark.parametrize("fault", ["missing", "extra", "reordered", "duplicate"])
def test_reject_loss_or_position_change(target: str, fault: str) -> None:
    cells, pairs, families = _grid()
    rows = cells if target == "cells" else pairs
    if fault == "missing":
        rows.pop()
    elif fault == "extra":
        rows.append(rows[0])
    elif fault == "reordered":
        rows[-2], rows[-1] = rows[-1], rows[-2]
    else:
        rows[-1] = rows[-2]
    with pytest.raises(ValueError):
        validate_rows(cells, pairs, families)


@pytest.mark.parametrize(
    ("table", "index", "field", "replacement"),
    [
        ("cell", 0, "seed", True),
        ("cell", -1, "arm", "parent_0"),
        ("cell", 0, "result_pointer", "/seed_results/1/methods/0/development"),
        ("cell", 0, "private_path", "hidden"),
        ("pair", 0, "origin", STORED),
        ("pair", 3, "result_pointer", "/scored_seeds/0/contrasts/0"),
        ("pair", 12, "result_pointer", None),
        ("pair", -1, "result_pointer", "/scored_seeds/2/contrasts/18"),
        ("pair", 12, "seed", 5),
        ("pair", 0, "right", "gating_1"),
    ],
)
def test_reject_identity_or_origin_substitution(
    table: str, index: int, field: str, replacement: object
) -> None:
    cells, pairs, families = _grid()
    rows = cells if table == "cell" else pairs
    rows[index][field] = replacement
    with pytest.raises(ValueError):
        validate_rows(cells, pairs, families)


@pytest.mark.parametrize(
    ("index", "field", "replacement"),
    [
        (0, "a_after_a", False),
        (0, "retention_ratio_a", None),
        (9, "retention_ratio_a", 0.0),
        (11, "signed_forgetting_a", -0.5),
        (33, "final_mean_task_accuracy", 0.375 + 1e-15),
        (-1, "a_after_a", 1.25),
    ],
)
def test_reject_metric_drift(index: int, field: str, replacement: object) -> None:
    cells, pairs, families = _grid()
    cells[index]["scores"][field] = replacement
    with pytest.raises(ValueError):
        validate_rows(cells, pairs, families)


@pytest.mark.parametrize(
    ("index", "field", "replacement"),
    [
        (0, "a_after_a", -0.25),
        (0, "signed_forgetting", 0),
        (3, "signed_forgetting_a", 1e-15),
        (12, "retention_ratio_a", None),
        (-1, "signed_forgetting_a", float("-inf")),
    ],
)
def test_reject_wrong_pair_sign_type_precision_or_extra_ratio(
    index: int, field: str, replacement: object
) -> None:
    cells, pairs, families = _grid()
    pairs[index]["differences"][field] = replacement
    with pytest.raises(ValueError):
        validate_rows(cells, pairs, families)


@pytest.mark.parametrize("fault", ["unshared", "collision", "same-side", "unknown"])
def test_reject_invalid_declarations_even_when_rows_follow_labels(fault: str) -> None:
    cells, pairs, families = _grid()
    if fault in ("unshared", "collision"):
        # Rename the first source consistently throughout this family, keeping counts.
        index, new_seed = (1, 16) if fault == "unshared" else (5, 4)
        family = families[index]
        old_seed = family["development_seeds"][0]
        family["development_seeds"][0] = new_seed
        for row in (*cells, *pairs):
            if row["family"] == family["name"] and row["seed"] == old_seed:
                row["seed"] = new_seed
    else:
        left = "gating_0" if fault == "same-side" else "unknown"
        families[0]["contrasts"][0][0] = left
        for pair in pairs[:3]:
            pair["left"] = left
            if fault == "same-side":
                pair["differences"] = dict.fromkeys(pair["differences"], 0.0)
    with pytest.raises(ValueError):
        validate_rows(cells, pairs, families)
