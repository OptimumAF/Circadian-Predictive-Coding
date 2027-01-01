"""Tiny public path declarations only. No register, files or saved report bodies."""

from copy import deepcopy
from typing import Any

import pytest

from scripts.derived_report_tables import render_csv, render_index

_Row = dict[str, Any]
_ZETA = "derived-zeta"
_ALPHA = "derived-alpha"
_FIRST = "artifacts/runs/toy-zeta/main.result.json"
_REPEAT = "artifacts/runs/toy-zeta-repeat/main.result.json"
_COPY = "artifacts/runs/toy-shadow/reference.json"
_ARM = "artifacts/runs/toy-alpha/y.json"
_TWIN = "artifacts/runs/toy-alpha-copy/y.json"
_DIGEST = "ab" * 32
_OTHER = "0123456789abcdef" * 4


def _row(
    path: str,
    size: int,
    digest: str,
    family: str,
    role: str,
    publication: str,
    matches: list[str],
    *,
    primary: bool = False,
    origin: str = "observation",
) -> _Row:
    # Input keys could arrive in sorted JSON order, independent of the CSV header.
    return {
        "bytes": size,
        "family": family,
        "matching_paths": matches,
        "origin_kind": origin,
        "path": path,
        "primary": primary,
        "publication": publication,
        "role": role,
        "sha256": digest,
    }


def _rows() -> list[_Row]:
    return [
        _row(_FIRST, 937, _DIGEST, _ZETA, "result", "accepted", [_REPEAT, _COPY], primary=True),
        _row(
            "artifacts/runs/toy-zeta/main.request.json",
            71,
            "b" * 64,
            _ZETA,
            "request",
            "accepted",
            [],
            origin="request",
        ),
        _row(
            "artifacts/runs/toy-log/broken.audit.json",
            73,
            "c" * 64,
            _ZETA,
            "audit",
            "failed",
            [],
            origin="audit",
        ),
        _row(_REPEAT, 937, _DIGEST, _ZETA, "result", "repeat", [_FIRST, _COPY], primary=True),
        _row(_ARM, 937, _OTHER, _ALPHA, "result", "accepted", [_TWIN], primary=True),
        _row(_COPY, 937, _DIGEST, _ALPHA, "support", "support", [_FIRST, _REPEAT]),
        _row(
            "artifacts/runs/toy-alpha/observer.jsonl",
            89,
            "d" * 64,
            _ALPHA,
            "journal",
            "timeout",
            [],
            origin="journal",
        ),
        _row(_TWIN, 937, _OTHER, _ALPHA, "result", "repeat", [_ARM], primary=True),
    ]


def test_csv_keeps_source_order_and_every_other_match_including_companions() -> None:
    rows = _rows()
    before = deepcopy(rows)
    result = render_csv(rows)
    assert rows == before
    assert len(result.encode("utf-8")) <= 128 * 1024
    assert result == (
        "row,path,bytes,sha256,family,origin_kind,role,publication,primary,matching_rows\n"
        f"0,{_FIRST},937,{_DIGEST},derived-zeta,observation,result,accepted,yes,3 5\n"
        f"1,artifacts/runs/toy-zeta/main.request.json,71,{'b' * 64},derived-zeta,request,"
        "request,accepted,no,\n"
        f"2,artifacts/runs/toy-log/broken.audit.json,73,{'c' * 64},derived-zeta,audit,"
        "audit,failed,no,\n"
        f"3,{_REPEAT},937,{_DIGEST},derived-zeta,observation,result,repeat,yes,0 5\n"
        f"4,{_ARM},937,{_OTHER},derived-alpha,observation,result,accepted,yes,7\n"
        f"5,{_COPY},937,{_DIGEST},derived-alpha,observation,support,support,no,0 3\n"
        f"6,artifacts/runs/toy-alpha/observer.jsonl,89,{'d' * 64},derived-alpha,journal,"
        "journal,timeout,no,\n"
        f"7,{_TWIN},937,{_OTHER},derived-alpha,observation,result,repeat,yes,4\n"
    )


def test_inventory_keeps_distinct_failures_and_omits_a_matching_copy_from_primary() -> None:
    rows = _rows()
    before = deepcopy(rows)
    result = render_index(rows)
    assert rows == before
    assert result.endswith("\n") and "\r" not in result and not result.endswith("\n\n")
    assert len(result.encode("utf-8")) <= 32 * 1024
    assert _COPY not in result and _FIRST not in result
    lines = result.splitlines()
    assert lines.index("### Family inventory") < lines.index("### Primary reports")
    assert [line for line in lines if line.startswith("| ") and not line.startswith("| ---")] == [
        "| Family | Paths | Primary | Other paths | With matches | Failed | Timeout |",
        "| `derived-zeta` | 4 | 0, 3 | 1, 2 | 2 | 1 | 0 |",
        "| `derived-alpha` | 4 | 4, 7 | 5, 6 | 3 | 0 | 1 |",
        "| Family | Accepted rows | Repeat rows | Bytes each | SHA-256 |",
        f"| `derived-zeta` | 0 | 3 | 937 | `{_DIGEST}` |",
        f"| `derived-alpha` | 4 | 7 | 937 | `{_OTHER}` |",
    ]


def test_distinct_hashes_of_equal_length_never_imply_repeat_agreement() -> None:
    rows = _rows()
    rows[4]["matching_paths"] = []
    rows[7]["matching_paths"] = []
    rows[7]["sha256"] = "f" * 64
    lines = render_index(rows).splitlines()
    primary = lines[lines.index("### Primary reports") :]
    assert [line for line in primary if line.startswith("| `derived-alpha`")] == [
        f"| `derived-alpha` | 4 | none | 937 | `{_OTHER}` |",
        f"| `derived-alpha` | none | 7 | 937 | `{'f' * 64}` |",
    ]


@pytest.mark.parametrize(
    ("position", "field", "replacement"),
    [
        (1, "path", "artifacts/runs/toy/../escape.json"),
        (2, "path", "artifacts/runs/toy-zeta/main.request.json"),
        (2, "family", "derived-zeta|extra"),
        (6, "origin_kind", "journal\n"),
        (1, "bytes", True),
        (2, "sha256", "C" * 64),
        (5, "primary", True),
        (5, "matching_paths", [_REPEAT, _FIRST]),
        (7, "private_path", "do_not_publish"),
    ],
)
def test_both_formats_refuse_untrusted_fields(
    position: int, field: str, replacement: object
) -> None:
    rows = _rows()
    rows[position][field] = replacement
    with pytest.raises(ValueError):
        render_csv(rows)
    with pytest.raises(ValueError):
        render_index(rows)
