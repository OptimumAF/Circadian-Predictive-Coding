"""Locate public P6.10b rows in two admitted LF-delimited byte strings without rerendering."""

from hashlib import sha256
import re
from typing import Any

from src.app.historical_matrix_rows import FAMILIES, _ZERO_BASE as _UNDEFINED

_Row = dict[str, Any]
_Cell = tuple[str, int, str]
# Literal wire contract from continual_confirmation_outcome_cost_rendering.py.
# Keep its original endpoint labels and table-specific column order.
_COMPUTE = (
    b": every original outcome against compute\n\n"
    b"| Seed | Arm | Failure | Final mean accuracy | Signed A forgetting | A retention | Wake updates | Optimizer latent loops | Applied replay updates | Rejected executed replay | Executed updates | Applied replay presentations | Distinct applied replay IDs | Sleep attempts | Guard prediction calls |\n"
    b"| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
)
_STORAGE = (
    b": every original outcome against memory and capacity\n\n"
    b"Owned byte figures preserve nullable view status. Exact initial/A/B views, array fingerprints, roles, original checkpoint hashes and full histories remain in JSON.\n\n"
    b"| Seed | Arm | Failure | Final mean accuracy | Signed A forgetting | A retention | Initial parameters | After-A parameters | After-B parameters | Peak recorded/transient parameters | Initial owned array bytes / view | After-A owned array bytes / view | After-B owned array bytes / view | History points (all in JSON) |\n"
    b"| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
)
_NUMBER = re.compile(rb"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:e[+-][0-9]+)?")
_COUNT = re.compile(rb"(?:0|[1-9][0-9]*)")
_VIEW = re.compile(rb"(?:0|[1-9][0-9]*) \((?:retained|configured_empty|disabled|not_applicable)\)")
_NULL = b"null (zero_a_after_a)"


def _values(raw: bytes, cell: _Cell, view: str) -> list[bytes]:
    if not raw.startswith(b"| ") or not raw.endswith(b" |\n"):
        raise ValueError("historical line frame differs")
    fields = raw[2:-3].split(b" | ")
    _, seed, arm = cell
    if (
        len(fields) != (15 if view == "compute" else 14)
        or fields[:3] != [str(seed).encode(), arm.encode(), b"None"]
        or not _NUMBER.fullmatch(fields[3])
        or not _NUMBER.fullmatch(fields[4])
    ):
        raise ValueError("historical outcome columns or cell order differ")
    ratio = fields[5]
    if cell in _UNDEFINED:
        if ratio != _NULL:
            raise ValueError("original undefined retention reason differs")
    elif not _NUMBER.fullmatch(ratio):
        raise ValueError("malformed saved retention ratio")
    for index, value in enumerate(fields[6:], start=6):
        pattern = _VIEW if view == "storage" and 10 <= index <= 12 else _COUNT
        if not pattern.fullmatch(value):
            raise ValueError("malformed original cost or capacity field")
    return fields[:6]


class _Document:
    """Walk only physical LF rows; a Unicode prelude can shift bytes and lines independently."""

    def __init__(self, raw: bytes) -> None:
        if (
            type(raw) is not bytes
            or b"\r" in raw
            or raw.startswith(b"\xef\xbb\xbf")
            or b"\0" in raw
        ):
            raise ValueError("expected original LF Markdown")
        first = next(iter(FAMILIES))
        self.raw = raw
        self.offset = raw.find(b"## " + first.encode() + _COMPUTE)
        if (
            self.offset < 3
            or raw[self.offset - 2 : self.offset] != b"\n\n"
            or raw.count(b": every original outcome against ") != 2 * len(FAMILIES)
            or raw.count(b"| Seed | Arm | Failure |") != 2 * len(FAMILIES)
        ):
            raise ValueError("missing or ambiguous original outcome tables")
        raw[: self.offset].decode("utf-8", errors="strict")
        self.line = raw.count(b"\n", 0, self.offset) + 1

    def take(self, marker: bytes) -> None:
        if not self.raw.startswith(marker, self.offset):
            raise ValueError("historical outcome heading, header or separator differs")
        self.offset += len(marker)
        self.line += marker.count(b"\n")

    def read(self, row: _Row, prefix: str) -> bytes:
        end = self.raw.find(b"\n", self.offset)
        if end < 0:
            raise ValueError("unterminated historical outcome row")
        # Why this: include the exact original LF so the next line starts at offset + length.
        wire = self.raw[self.offset : end + 1]
        row[prefix + "offset"] = self.offset
        row[prefix + "length"] = len(wire)
        row[prefix + "sha256"] = sha256(wire).hexdigest()
        row[prefix + "line"] = self.line
        self.offset = end + 1
        self.line += 1
        return wire


def locate(pure: bytes, v2: bytes) -> list[_Row]:
    """Bind both copies of both outcome tables in the original family, seed and arm order."""
    original, extended = _Document(pure), _Document(v2)
    rows: list[_Row] = []
    for family, (seeds, arms) in FAMILIES.items():
        cells = [(family, seed, arm) for seed in seeds for arm in arms]
        first = len(rows)
        common = []
        for view, header in (("compute", _COMPUTE), ("storage", _STORAGE)):
            for document in (original, extended):
                document.take(b"## " + family.encode() + header)
            for index, cell in enumerate(cells, start=first):
                if view == "compute":
                    rows.append(dict(cell_index=index, family=family, seed=cell[1], arm=cell[2]))
                left = original.read(rows[index], view + "_pure_")
                right = extended.read(rows[index], view + "_v2_")
                if left != right:
                    raise ValueError("original and extended outcome bytes differ")
                fields = _values(left, cell, view)
                if view == "compute":
                    common.append(fields)
                elif common[index - first] != fields:
                    raise ValueError("recorded outcomes disagree between tables")
            original.take(b"\n")
            extended.take(b"\n")
    if original.offset != len(pure) or extended.offset != len(v2):
        raise ValueError("unexpected material after the original outcome tables")
    return rows
