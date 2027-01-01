"""Wire-address controls using two tiny invented Markdown declarations."""

from hashlib import sha256

import pytest

from src.app import historical_outcome_lines as lines

# Literal fragments from the tracked table schema. No publication readers or renderers.
_COMPUTE = (
    "| Seed | Arm | Failure | Final mean accuracy | Signed A forgetting | A retention | "
    "Wake updates | Optimizer latent loops | Applied replay updates | Rejected executed replay | "
    "Executed updates | Applied replay presentations | Distinct applied replay IDs | "
    "Sleep attempts | Guard prediction calls |"
)
_STORAGE = (
    "| Seed | Arm | Failure | Final mean accuracy | Signed A forgetting | A retention | "
    "Initial parameters | After-A parameters | After-B parameters | "
    "Peak recorded/transient parameters | Initial owned array bytes / view | "
    "After-A owned array bytes / view | After-B owned array bytes / view | "
    "History points (all in JSON) |"
)
_NOTICE = (
    "Owned byte figures preserve nullable view status. Exact initial/A/B views, array "
    "fingerprints, roles, original checkpoint hashes and full histories remain in JSON."
)
_FAMILIES = {"toy": ((11, 17), ("first", "second")), "sample": ((21, 29), ("first", "third"))}
_MISSING = {("toy", 11, "first"), ("sample", 29, "third")}
_COMPUTE_COST = "24 | 48 | 0 | 0 | 24 | 0 | 0 | 0 | 0"
_STORAGE_COST = "33 | 33 | 33 | 33 | 0 (configured_empty) | 16 (retained) | 0 (disabled) | 24"
_COMPUTE_RULE = "| " + "--- | " * 14 + "--- |"
_STORAGE_RULE = "| " + "--- | " * 13 + "--- |"


def _documents(monkeypatch: pytest.MonkeyPatch) -> tuple[bytes, bytes]:
    monkeypatch.setattr(lines, "FAMILIES", _FAMILIES)
    monkeypatch.setattr(lines, "_UNDEFINED", _MISSING)
    sections = []
    for family, (seeds, arms) in _FAMILIES.items():
        cells = []
        for seed in seeds:
            for arm in arms:
                ratio = "null (zero_a_after_a)" if (family, seed, arm) in _MISSING else "1.5"
                cells.append(f"| {seed} | {arm} | None | 0.625 | -0.25 | {ratio} | ")
        sections.extend(
            [
                f"## {family}: every original outcome against compute",
                "",
                _COMPUTE,
                _COMPUTE_RULE,
                *(cell + _COMPUTE_COST + " |" for cell in cells),
                "",
                f"## {family}: every original outcome against memory and capacity",
                "",
                _NOTICE,
                "",
                _STORAGE,
                _STORAGE_RULE,
                *(cell + _STORAGE_COST + " |" for cell in cells),
                "",
            ]
        )
    tail = ("\n".join(sections) + "\n").encode("ascii")
    prelude = "# Toy projections — Σ\n\n".encode("utf-8")
    return prelude + tail, prelude + b"Invented extra source metadata.\n\n" + tail


def test_read_each_declared_line_at_its_own_utf8_byte_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pure, v2 = _documents(monkeypatch)
    rows = lines.locate(pure, v2)
    cells = [
        (family, seed, arm)
        for family, (seeds, arms) in _FAMILIES.items()
        for seed in seeds
        for arm in arms
    ]
    for index, ((family, seed, arm), row) in enumerate(zip(cells, rows, strict=True)):
        expected: dict[str, object] = {
            "cell_index": index,
            "family": family,
            "seed": seed,
            "arm": arm,
        }
        ratio = "null (zero_a_after_a)" if (family, seed, arm) in _MISSING else "1.5"
        for view, cost in (("compute", _COMPUTE_COST), ("storage", _STORAGE_COST)):
            wire = f"| {seed} | {arm} | None | 0.625 | -0.25 | {ratio} | {cost} |\n".encode()
            for suffix, document in (("pure", pure), ("v2", v2)):
                key = f"{view}_{suffix}_"
                offset = document.index(wire)
                expected[key + "offset"] = offset
                expected[key + "length"] = len(wire)
                expected[key + "line"] = document[:offset].count(b"\n") + 1
                expected[key + "sha256"] = sha256(wire).hexdigest()
        assert row == expected


@pytest.mark.parametrize(
    ("needle", "substitution"),
    [
        (b"## toy: every original outcome against compute\n", b""),
        (
            b"## sample: every original outcome against memory",
            b"## toy: every original outcome against memory",
        ),
        (b"Guard prediction calls |", b"Guard calls |"),
        (_COMPUTE_RULE.encode(), _STORAGE_RULE.encode()),
        (b"| 11 | second |", b"| 11 | first |"),
        (b"| 11 | first |", b"| 011 | first |"),
        (b"| 17 | first |", b"| 19 | first |"),
        (b"24 | 48 | 0 |", b"24 | 48 | True |"),
        (b"16 (retained)", b"16 (invented)"),
    ],
)
def test_matching_copies_cannot_excuse_drift_from_the_stored_declaration(
    monkeypatch: pytest.MonkeyPatch, needle: bytes, substitution: bytes
) -> None:
    pure, v2 = _documents(monkeypatch)
    assert needle in pure and needle in v2
    with pytest.raises(ValueError):
        lines.locate(pure.replace(needle, substitution), v2.replace(needle, substitution))


def test_same_arm_different_signed_value_in_one_compute_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pure, v2 = _documents(monkeypatch)
    common = b"| 11 | first | None | 0.625 | -0.25 |"
    assert pure.count(common) == 2
    with pytest.raises(ValueError):
        lines.locate(pure, v2.replace(common, common.replace(b"-0.25", b"0.25"), 1))


def test_forged_last_repeat_cannot_hide_behind_the_other_three_locations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pure, v2 = _documents(monkeypatch)
    last = b"null (zero_a_after_a) | 33 |"
    assert v2.count(last) == 2
    leading, _, trailing = v2.rpartition(last)
    with pytest.raises(ValueError):
        lines.locate(pure, leading + b"0.0 | 33 |" + trailing)
