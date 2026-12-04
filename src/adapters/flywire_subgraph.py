"""Admit the published FlyWire v783 steering subgraph from local inputs."""

from collections.abc import Callable
import csv
from dataclasses import dataclass
from hashlib import file_digest
from importlib import import_module
from io import BufferedReader, TextIOWrapper
from math import isfinite
from pathlib import Path
from typing import Any

VERSION = "783"
ANNOTATION_REVISION = "8587524c1748ce5ef2080822a2fc890fc03bf597"
ANNOTATION_SHA256 = "9a4f8b2f843196074431ebd7cd883536afa1be86c8a4ce90970441e8be81d1be"
CONNECTIVITY_MD5 = "f48f972d262323a102aed49af1396b8a"
CONNECTIVITY_SHA256 = "24f960ae3e7d4f8cd30db3b62e99fb5179cc3d1e76d8c155bfb441e9737d3faf"
CONNECTIVITY_BYTES = 852_022_274
ANNOTATION_BYTES = 31_718_505
ARROW_VERSION = "24.0.0"
MAX_UNITS = 40
DESCENDING = {
    720575940644438551: "DNa01R",
    720575940627787609: "DNa01L",
    720575940604737708: "DNa02R",
    720575940629327659: "DNa02L",
}
CHANNELS = ("gaba_avg", "ach_avg", "glut_avg", "oct_avg", "ser_avg", "da_avg")
FIELDS = ("pre_pt_root_id", "post_pt_root_id", "neuropil", "syn_count", *CHANNELS)


@dataclass(frozen=True)
class RegionCount:
    source: int
    destination: int
    neuropil: str
    synapses: int
    predicted_probabilities: tuple[float | None, ...]


def _root_id(value: str) -> int:
    if not value.isascii() or not value.isdecimal() or len(value) > 19:
        raise ValueError("invalid FlyWire annotation root ID")
    parsed = int(value)
    if not 1 <= parsed < 2**63:
        raise ValueError("FlyWire annotation root ID is out of range")
    return parsed


def _verified_pin(file: BufferedReader, byte_count: int, digest: str, algorithm: str) -> None:
    file.seek(0, 2)
    if file.tell() != byte_count:
        raise ValueError("FlyWire input byte count does not match the release")
    file.seek(0)
    if file_digest(file, algorithm).hexdigest() != digest:
        raise ValueError("FlyWire input digest does not match the release")
    file.seek(0)


def load_units(path: Path) -> dict[int, str]:
    with path.open("rb") as raw:
        _verified_pin(raw, ANNOTATION_BYTES, ANNOTATION_SHA256, "sha256")
        with TextIOWrapper(raw, encoding="utf-8", newline="") as file:
            rows = csv.DictReader(file, delimiter="\t", strict=True)
            if rows.fieldnames is None or not {"root_id", "cell_type"}.issubset(rows.fieldnames):
                raise ValueError("missing FlyWire annotation root or cell type column")
            selected: dict[int, str] = {}
            for row in rows:
                root = _root_id(row["root_id"])
                cell_type = row["cell_type"]
                if root in DESCENDING or cell_type == "PFL3":
                    if root in selected:
                        raise ValueError("duplicate selected FlyWire annotation")
                    selected[root] = DESCENDING.get(root, cell_type)
                    if len(selected) > MAX_UNITS:
                        raise ValueError("selected FlyWire circuit exceeds its unit limit")
    if not DESCENDING.keys() <= selected.keys() or "PFL3" not in selected.values():
        raise ValueError("incomplete FlyWire steering roster")
    return dict(sorted(selected.items()))


def _region_count(row: dict[str, Any]) -> RegionCount:
    source, destination, neuropil, synapses = (row[name] for name in FIELDS[:4])
    channels = tuple(row[name] for name in CHANNELS)
    if (
        type(source) is not int
        or type(destination) is not int
        or type(neuropil) is not str
        or not neuropil
        or len(neuropil) > 32
        or type(synapses) is not int
        or not 1 <= synapses < 2**31
        or any(
            p is not None and (type(p) is not float or not isfinite(p) or not 0 <= p <= 1)
            for p in channels
        )
    ):
        raise ValueError("invalid regional count or predicted neurotransmitter probability")
    return RegionCount(source, destination, neuropil, synapses, channels)


def load_connections(
    path: Path,
    units: dict[int, str],
    work: dict[str, int],
    source_receipt: dict[str, Any],
    check_budget: Callable[[], None],
) -> tuple[RegionCount, ...]:
    try:
        arrow = import_module("pyarrow")
        compute = import_module("pyarrow.compute")
    except ImportError as error:
        raise ValueError("the FlyWire import requires optional PyArrow 24.0.0") from error
    if arrow.__version__ != ARROW_VERSION:
        raise ValueError("the FlyWire import requires exact PyArrow 24.0.0")
    source_receipt["arrow_version"] = arrow.__version__
    observed: dict[tuple[int, int, str], RegionCount] = {}
    with path.open("rb") as raw:
        _verified_pin(raw, CONNECTIVITY_BYTES, CONNECTIVITY_SHA256, "sha256")
        source_receipt["connectivity_sha256"] = CONNECTIVITY_SHA256
        check_budget()
        with arrow.PythonFile(raw, mode="r") as handle:
            reader = arrow.ipc.open_file(
                handle, options=arrow.ipc.IpcReadOptions(use_threads=False)
            )
            if not set(FIELDS).issubset(reader.schema.names):
                raise ValueError("unexpected FlyWire connection schema")
            for index in range(reader.num_record_batches):
                work["batch_attempts"] += 1
                batch = reader.get_batch(index)
                work["batches_returned"] += 1
                work["rows_scanned"] += batch.num_rows
                pre = batch.column("pre_pt_root_id")
                post = batch.column("post_pt_root_id")
                selected = arrow.array(list(units), type=pre.type)
                target = arrow.array(list(units), type=post.type)
                mask = compute.and_(
                    compute.is_in(pre, value_set=selected), compute.is_in(post, value_set=target)
                )
                rows = batch.filter(mask).select(list(FIELDS)).to_pylist()
                for values in rows:
                    row = _region_count(values)
                    key = (row.source, row.destination, row.neuropil)
                    if key in observed:
                        raise ValueError("duplicate FlyWire pair and neuropil")
                    observed[key] = row
                    work["selected_region_rows"] += 1
                check_budget()
    return tuple(observed[key] for key in sorted(observed))
