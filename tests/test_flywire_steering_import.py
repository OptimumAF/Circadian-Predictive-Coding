from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts import run_flywire_steering_import as demo
from src.adapters import flywire_subgraph as fly


def _annotations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, int]:
    pfl3 = 720575940600000001
    rows = [f"{root}\t{label}" for root, label in fly.DESCENDING.items()]
    rows.extend((f"{pfl3}\tPFL3", "720575940600000002\tPFL2"))
    raw = ("root_id\tcell_type\n" + "\n".join(rows) + "\n").encode()
    path = tmp_path / "neurons.tsv"
    path.write_bytes(raw)
    monkeypatch.setattr(fly, "ANNOTATION_BYTES", len(raw))
    monkeypatch.setattr(fly, "ANNOTATION_SHA256", sha256(raw).hexdigest())
    return path, pfl3


def test_annotation_membership_and_exact_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, pfl3 = _annotations(tmp_path, monkeypatch)
    units = fly.load_units(path)
    assert units == {**fly.DESCENDING, pfl3: "PFL3"}
    assert all(type(root) is int and root > 2**53 for root in units)
    raw = path.read_bytes()
    path.write_bytes(raw.replace(b"PFL3", b"PFL4"))
    with pytest.raises(ValueError, match="digest"):
        fly.load_units(path)


def test_counts_and_predictions_remain_distinct() -> None:
    values = dict(zip(fly.FIELDS, (demo.IMPULSE, 9, "LAL_R", 4, 0.2, None, 0.8, 0.0, 0.0, 0.0)))
    row = fly._region_count(values)
    assert (row.source, row.destination, row.neuropil, row.synapses) == (
        demo.IMPULSE,
        9,
        "LAL_R",
        4,
    )
    assert row.predicted_probabilities == (0.2, None, 0.8, 0.0, 0.0, 0.0)
    values["ach_avg"] = float("nan")
    with pytest.raises(ValueError, match="predicted neurotransmitter"):
        fly._region_count(values)


def test_numerical_check_accepts_a_fully_unreported_graph() -> None:
    result: dict = {}
    demo._simulate(fly.DESCENDING, Counter(), result)
    assert result["simulation"]["scale"] == 0.0
    assert result["simulation"]["maximum_absolute_error"] == 0.0
    assert result["simulation"]["arms"]["sparse"]["projections_returned"] == 16
    trace = result["simulation"]["arms"]["sparse"]["trace"]
    assert max(trace[0]) > 0 and all(value == 0 for value in trace[1])


def test_optional_arrow_stream_reuses_the_ordinary_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arrow = pytest.importorskip("pyarrow")
    if arrow.__version__ != fly.ARROW_VERSION:
        pytest.skip("fixture requires exact optional version of Arrow")
    annotations, pfl3 = _annotations(tmp_path, monkeypatch)
    path = tmp_path / "connection.feather"
    schema = arrow.schema(
        [
            (fly.FIELDS[0], arrow.int64()),
            (fly.FIELDS[1], arrow.int64()),
            ("neuropil", arrow.string()),
            ("syn_count", arrow.int32()),
        ]
        + [(key, arrow.float32()) for key in fly.CHANNELS]
    )
    with arrow.OSFile(str(path), "wb") as sink, arrow.ipc.new_file(sink, schema) as writer:
        for region, count in [("LAL_R", 4), ("PS", 7)]:
            selected = dict(
                zip(fly.FIELDS, (pfl3, demo.IMPULSE, region, count, 0.25, 0.75, 0.0, 0.0, 0.0, 0.0))
            )
            outside = {**selected, "post_pt_root_id": 720575940600000002}
            writer.write_batch(arrow.RecordBatch.from_pylist([selected, outside], schema=schema))

    data = path.read_bytes()
    monkeypatch.setattr(fly, "CONNECTIVITY_BYTES", len(data))
    monkeypatch.setattr(fly, "CONNECTIVITY_SHA256", sha256(data).hexdigest())
    output = tmp_path / "report.json"
    args = ["--annotations", str(annotations), "--connections", str(path), "--output", str(output)]
    assert demo.main(args) == 0
    original = output.read_bytes()
    result = json.loads(original)
    assert result["status"] == "complete"
    assert result["work"] == dict(
        batch_attempts=2, batches_returned=2, rows_scanned=4, selected_region_rows=2
    )
    assert result["aggregate_counts"] == [dict(source=pfl3, destination=demo.IMPULSE, synapses=11)]
    assert result["reported_regions"][0]["predicted_probabilities"][:2] == [0.25, 0.75]
    assert result["reported_regions"][0]["transmitter_evidence"] == "predicted"
    assert [demo.IMPULSE, pfl3] in result["unreported_pairs"]
    assert [pfl3, demo.IMPULSE] not in result["unreported_pairs"]
    assert all(not row["trainable"] for row in result["reported_regions"])
    assert result["simulation"]["maximum_absolute_error"] == 0.0
    with pytest.raises(SystemExit, match="2"):
        demo.main(args)
    assert output.read_bytes() == original
