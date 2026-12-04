"""Read the author-pinned Witvliet Dataset7 chemical-synapse subgraph."""

import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path

REVISION = "0646af9d25896ae660f97d462eab2d67282f5625"
SOURCE_PATH = "tables/synapse_list.csv"
SOURCE_URL = f"https://raw.githubusercontent.com/dwitvliet/nature2021/{REVISION}/{SOURCE_PATH}"
SOURCE_SHA256 = "36c431f25e72cd82946239a2eb555c1ed4494a2036092105bd37eb161ecf9340"
SOURCE_DOI = "10.1038/s41586-021-03778-8"
DATASET = "Dataset7"
SCHEMA = "witvliet_adult_chemical_subgraph_v1"
MAX_SOURCE_BYTES = 2 * 1024**2
UNITS = ("AVAL", "AVAR", "AVBL", "AVBR", "AVDL", "AVDR", "AVEL", "AVER", "PVCL", "PVCR")
FIELDS = ["dataset", "pre", "post", "syn_id", "sections", "size", "post_is_branch"]


@dataclass(frozen=True)
class ChemicalEdge:
    source: str
    destination: str
    synapse_ids: tuple[int, ...]


@dataclass(frozen=True)
class ChemicalSubgraph:
    edges: tuple[ChemicalEdge, ...]
    unreported_pairs: tuple[tuple[str, str], ...]
    source_bytes: int


def load_subgraph(source: Path) -> ChemicalSubgraph:
    """Verify the exact source bytes and extract the induced chemical graph."""
    with source.open("rb") as stream:
        raw = stream.read(MAX_SOURCE_BYTES + 1)
    if len(raw) > MAX_SOURCE_BYTES:
        raise ValueError("synapse source exceeds two MiB")
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("synapse source does not match the pinned SHA-256")

    with StringIO(raw.decode("utf-8"), newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, None) != FIELDS:
            raise ValueError("unexpected synapse table columns")
        pair_order = tuple((pre, post) for pre in UNITS for post in UNITS)
        observed: dict[tuple[str, str], set[int]] = {pair: set() for pair in pair_order}
        for row in rows:
            if len(row) != len(FIELDS) or not all(row[:4]):
                raise ValueError(f"invalid synapse record at line {rows.line_num}")
            stage, pre, post, synapse_id, *_ = row
            pair = (pre, post)
            if stage != DATASET or pair not in observed:
                continue
            if not synapse_id.isascii() or not synapse_id.isdecimal() or len(synapse_id) > 12:
                raise ValueError(f"invalid synapse ID at line {rows.line_num}")
            number = int(synapse_id)
            if number < 1 or number in observed[pair]:
                raise ValueError(f"invalid or duplicate synapse record at line {rows.line_num}")
            observed[pair].add(number)

    edges = tuple(
        ChemicalEdge(pre, post, tuple(sorted(observed[pre, post])))
        for pre, post in pair_order
        if observed[pre, post]
    )
    if not edges:
        raise ValueError("pinned dataset has no reported edges in the selected subgraph")
    unreported = tuple(pair for pair in pair_order if not observed[pair])
    return ChemicalSubgraph(edges, unreported, len(raw))
