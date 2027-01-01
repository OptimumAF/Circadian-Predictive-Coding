"""Invented line and byte declarations only, no document or filesystem access."""

from copy import deepcopy
from typing import Any

import pytest

from scripts.findings_tables import render_csv, render_index

_Row = dict[str, Any]
_DIGEST = "a" * 64
_OTHER = "09" * 32


def _section(title: str, first: int, last: int, offset: int, length: int) -> _Row:
    return {"title": title, "line": first, "end_line": last, "offset": offset, "length": length}


def _row(
    table: str,
    row: int,
    line: int,
    offset: int,
    length: int,
    family: str | None = None,
    seed: int | None = None,
    *,
    digest: str = _DIGEST,
) -> _Row:
    return {
        "table": table,
        "row": row,
        "line": line,
        "offset": offset,
        "length": length,
        "sha256": digest,
        "family": family,
        "seed": seed,
    }


def _rows() -> list[_Row]:
    # Descending seed labels expose sorting, and the shared label across
    # families checks that neither the seed nor a local row is a global key.
    rows = [
        _row("hypotheses", 0, 8, 175, 19),
        _row("hypotheses", 1, 9, 195, 8),
        _row("statements", 0, 14, 333, 7),
        _row("development_cells", 0, 20, 510, 25, "gating", 901),
        _row("development_cells", 1, 21, 536, 14, "gating", 901, digest=_OTHER),
        _row("development_cells", 2, 22, 551, 38, "gating", 829),
        _row("development_cells", 3, 23, 590, 32, "replay", 901),
        _row("development_pairs", 0, 27, 728, 40, "gating", 901),
        _row("confirmation_cells", 0, 32, 875, 15, "parent", 613),
        _row("decisions", 0, 46, 1190, 27, "parent", 613),
        _row("replay_offers", 0, 52, 1382, 39, "replay", 613),
    ]
    rows[0]["sections"] = [
        _section("Toy overview", 1, 4, 0, 100),
        _section("Scope A–B", 5, 10, 100, 150),
        _section("Claims", 11, 16, 250, 150),
        _section("Development", 17, 28, 400, 400),
        _section("Confirmation", 29, 35, 800, 230),
        _section("Accounting", 36, 42, 1030, 90),
        _section("Decisions", 43, 48, 1120, 140),
        _section("Offers", 49, 55, 1260, 200),
        _section("Failures", 56, 62, 1460, 95),
        _section("Limits", 63, 64, 1555, 61),
    ]
    return rows


def test_csv_keeps_only_six_address_fields_in_document_order() -> None:
    rows = _rows()
    before = deepcopy(rows)
    result = render_csv(rows)
    assert rows == before
    assert result == (
        "table,row,line,offset,length,sha256\n"
        f"hypotheses,0,8,175,19,{_DIGEST}\n"
        f"hypotheses,1,9,195,8,{_DIGEST}\n"
        f"statements,0,14,333,7,{_DIGEST}\n"
        f"development_cells,0,20,510,25,{_DIGEST}\n"
        f"development_cells,1,21,536,14,{_OTHER}\n"
        f"development_cells,2,22,551,38,{_DIGEST}\n"
        f"development_cells,3,23,590,32,{_DIGEST}\n"
        f"development_pairs,0,27,728,40,{_DIGEST}\n"
        f"confirmation_cells,0,32,875,15,{_DIGEST}\n"
        f"decisions,0,46,1190,27,{_DIGEST}\n"
        f"replay_offers,0,52,1382,39,{_DIGEST}\n"
    )


def test_index_addresses_sections_tables_and_each_family_seed_block() -> None:
    rows = _rows()
    before = deepcopy(rows)
    result = render_index(rows)
    assert rows == before
    assert result.endswith("\n") and not result.endswith("\n\n") and "\r" not in result
    assert len(result.encode("utf-8")) <= 64 * 1024
    assert _DIGEST not in result and _OTHER not in result
    lines = result.splitlines()
    assert [line for line in lines if line.startswith("### ")] == [
        "### Saved sections",
        "### Table ranges",
        "### Family and seed lookup",
    ]
    assert [line for line in lines if line.startswith("| ") and not line.startswith("| ---")] == [
        "| Section | Lines | Bytes |",
        "| Toy overview | 1–4 | 0–99 |",
        "| Scope A–B | 5–10 | 100–249 |",
        "| Claims | 11–16 | 250–399 |",
        "| Development | 17–28 | 400–799 |",
        "| Confirmation | 29–35 | 800–1029 |",
        "| Accounting | 36–42 | 1030–1119 |",
        "| Decisions | 43–48 | 1120–1259 |",
        "| Offers | 49–55 | 1260–1459 |",
        "| Failures | 56–62 | 1460–1554 |",
        "| Limits | 63–64 | 1555–1615 |",
        "| Table | Rows | Header line | Data lines | Data bytes |",
        "| `hypotheses` | 0–1 | 6 | 8–9 | 175–202 |",
        "| `statements` | 0–0 | 12 | 14–14 | 333–339 |",
        "| `development_cells` | 0–3 | 18 | 20–23 | 510–621 |",
        "| `development_pairs` | 0–0 | 25 | 27–27 | 728–767 |",
        "| `confirmation_cells` | 0–0 | 30 | 32–32 | 875–889 |",
        "| `decisions` | 0–0 | 44 | 46–46 | 1190–1216 |",
        "| `replay_offers` | 0–0 | 50 | 52–52 | 1382–1420 |",
        "| Table | Family | Seed | Rows | Lines | Bytes |",
        "| `development_cells` | `gating` | 901 | 0–1 | 20–21 | 510–549 |",
        "| `development_cells` | `gating` | 829 | 2–2 | 22–22 | 551–588 |",
        "| `development_cells` | `replay` | 901 | 3–3 | 23–23 | 590–621 |",
        "| `development_pairs` | `gating` | 901 | 0–0 | 27–27 | 728–767 |",
        "| `confirmation_cells` | `parent` | 613 | 0–0 | 32–32 | 875–889 |",
        "| `decisions` | `parent` | 613 | 0–0 | 46–46 | 1190–1216 |",
        "| `replay_offers` | `replay` | 613 | 0–0 | 52–52 | 1382–1420 |",
    ]


@pytest.mark.parametrize(
    ("index", "field", "bad"),
    [
        (0, "row", False),
        (1, "line", 10),
        (2, "offset", 201),
        (3, "length", 0),
        (4, "family", "group|leak"),
        (5, "sha256", "A" * 64),
        (6, "row", 1),
        (10, "body", "private input"),
    ],
)
def test_both_public_formats_reject_corrupt_or_nonpublic_addresses(
    index: int, field: str, bad: object
) -> None:
    rows = _rows()
    rows[index][field] = bad
    with pytest.raises(ValueError):
        render_csv(rows)
    with pytest.raises(ValueError):
        render_index(rows)


@pytest.mark.parametrize(
    ("field", "bad"),
    [("title", "Limits\n| private |"), ("offset", 1554)],
)
def test_reject_unsafe_heading_or_overlapping_final_section(field: str, bad: object) -> None:
    rows = _rows()
    rows[0]["sections"][-1][field] = bad
    with pytest.raises(ValueError):
        render_index(rows)
