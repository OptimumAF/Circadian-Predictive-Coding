from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts import run_worm_chemical_import as demo
from src.adapters import worm_chemical_connectome as worm


HEADER = "dataset,pre,post,syn_id,sections,size,post_is_branch\n"
ROWS = (
    "Dataset7,AVBL,AVAR,30,1,3,no\n"
    "Dataset7,AVBL,AVAR,7,2,4,no\n"
    "Dataset7,AVBL,AVBL,7,2,4,yes\n"
    "Dataset7,AVBL,OUTSIDE,5,1,3,no\n"
    "Dataset8,AVAR,AVBL,9,3,4,no\n"
)


def _local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, table: str) -> Path:
    source = tmp_path / "counts.csv"
    raw = table.encode()
    source.write_bytes(raw)
    monkeypatch.setattr(worm, "SOURCE_SHA256", sha256(raw).hexdigest())
    return source


def test_preserves_direction_membership_polyads_counts_and_unknowns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _local(tmp_path, monkeypatch, HEADER + ROWS)
    graph = worm.load_subgraph(path)
    assert graph.source_bytes == path.stat().st_size
    assert graph.edges == (
        worm.ChemicalEdge("AVBL", "AVAR", (7, 30)),
        worm.ChemicalEdge("AVBL", "AVBL", (7,)),
    )
    assert len(graph.unreported_pairs) == 98
    assert ("AVAR", "AVBL") in graph.unreported_pairs
    assert ("AVBL", "AVAR") not in graph.unreported_pairs
    assert ("PVCR", "PVCR") in graph.unreported_pairs


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ("bad\n" + ROWS, "columns"),
        (HEADER + ROWS + "Dataset7,AVBL,AVAR,7,2,4,yes\n", "duplicate"),
        (HEADER + "Dataset7,AVBL,AVAR,0,2,4,yes\n", "invalid"),
        (HEADER + "Dataset7,AVBL,AVAR,7,2,4\n", "record"),
        (HEADER + "Dataset8,AVBL,AVAR,7,2,4,no\n", "no reported"),
    ],
)
def test_refuses_invalid_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        worm.load_subgraph(_local(tmp_path, monkeypatch, data))


def test_ordinary_command_has_fixed_protocol_and_exclusive_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert demo.main(["--describe"]) == 0
    contract = json.loads(capsys.readouterr().out)
    assert contract["schema"] == "witvliet_adult_chemical_subgraph_v1"
    assert contract["source"]["dataset"] == "Dataset7"
    assert contract["ticks"] == 12
    source = _local(tmp_path, monkeypatch, HEADER + ROWS)
    output = tmp_path / "result.json"
    args = ["--source", str(source), "--output", str(output)]
    assert demo.main(args) == 0
    retained = output.read_bytes()
    result = json.loads(retained)
    assert result["status"] == "complete"
    assert result["unreported_pair_evidence"] == "unknown"
    assert [edge["count"] for edge in result["reported_edges"]] == [2, 1]
    assert all(edge["evidence"] == "reported_observation" for edge in result["reported_edges"])
    assert all(edge["trainable"] is False for edge in result["reported_edges"])
    comparison = result["numerical_comparison"]
    assert comparison["multiplier"] == 0.25
    assert comparison["maximum_absolute_error"] <= 1e-12
    assert comparison["arms"]["sparse"]["projections_returned"] == 22
    assert comparison["arms"]["dense"]["projections_attempted"] == 22

    with pytest.raises(SystemExit, match="2"):
        demo.main(args)
    assert output.read_bytes() == retained

    source.write_bytes(source.read_bytes() + b"\n")
    bad_output = tmp_path / "rejected.json"
    assert demo.main([*args[:-1], str(bad_output)]) == 1
    rejection = json.loads(bad_output.read_bytes())
    assert rejection["status"] == "incomplete"
    assert "pinned SHA-256" in rejection["reason"]
    assert "numerical_comparison" not in rejection
