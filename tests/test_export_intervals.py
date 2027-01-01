"""Check the paired interval CLI with invented twins, a filtered view and inert page ports."""

from importlib import import_module
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_export_p63_sleep_preflight import identity


INPUTS = tuple(
    f"p611-confirmation-report{suffix}/confirmation-report.result.json"
    for suffix in ("", "-repeat")
)
BODY = b'{"invented":1,"role":"private-canary","sample_id":"private-canary"}'
DRIFT = BODY.replace(b":1", b":2")


def compact(obj):
    return (json.dumps(obj, separators=(",", ":")) + "\n").encode()


@pytest.fixture
def cli():
    return import_module("scripts.export_intervals")


@pytest.fixture
def lane(tmp_path, cli, monkeypatch):
    runs, out = tmp_path / "runs", tmp_path / "export"
    assert set(cli.PINS) == set(INPUTS)
    assert set(cli.PINS.values()) == {
        (7_537_678, "363ed97dba808281d13224526b4b36614ae452188cade256992b530b6ab03088")
    }
    assert cli.OUTPUT_LIMIT == 32 * 1024**2
    for name in INPUTS:
        path = runs / name
        path.parent.mkdir(parents=True)
        path.write_bytes(BODY)
    pins = {name: identity(BODY) for name in INPUTS}
    monkeypatch.setattr(cli, "PINS", dict.fromkeys(INPUTS, (len(BODY), identity(BODY)["sha256"])))

    # Invented statuses exercise number and null preservation across the CLI boundary.
    families = [{"synthetic": [{"marginal": [-0.1234567890123456, 0.2], "simultaneous": None}]}]
    view = {
        "pins": pins,
        "scope": {
            "analysis_identity": identity(b"synthetic-analysis"),
            "cost_vector_identity": identity(b"synthetic-link"),
            "families_sha256": identity(compact(families).rstrip())["sha256"],
            "endpoints_sha256": identity(b"[]")["sha256"],
        },
        "families": families,
        "coverage": {"invented": True},
        "replication": {"synthetic": True},
        "analysis_contract": {"test_only": True},
    }
    pages = tuple(f"family {n}" for n in range(1, 7))
    vectors = [page.encode() for page in pages]
    pdf = b"stub"
    stubs = SimpleNamespace(
        build_view=Mock(return_value=view),
        draw_pages=Mock(return_value=pages),
        _encode_pages=Mock(return_value=(pdf, vectors)),
        _version=Mock(return_value="synthetic"),
    )
    for name, stub in vars(stubs).items():
        monkeypatch.setattr(cli, name, stub)
    files = {"intervals.json": compact(view), "intervals.pdf": pdf}
    files.update({f"{n:02}.svg": body for n, body in enumerate(vectors, 1)})
    manifest = {
        "schema": "p611-intervals-export-v1",
        "inputs": pins,
        "outputs": {name: identity(data) for name, data in files.items()},
        "page_count": 6,
        "python": sys.version.split()[0],
        "reportlab": "synthetic",
    }
    total = sum(map(len, files.values())) + len(compact(manifest))
    return SimpleNamespace(
        runs=runs, out=out, view=view, pages=pages, files=files, manifest=manifest, total=total
    )


def test_cli_keeps_projected_precision_and_nulls_alongside_six_ordered_family_pages(
    lane, cli, monkeypatch
):
    monkeypatch.setattr(cli, "OUTPUT_LIMIT", lane.total)
    monkeypatch.setattr(
        sys,
        "argv",
        ["export_intervals", "--runs-dir", str(lane.runs), "--output-dir", str(lane.out)],
    )
    assert cli.main() == 0
    cli.build_view.assert_called_once_with(dict.fromkeys(INPUTS, BODY))
    cli.draw_pages.assert_called_once_with(lane.view)
    cli._encode_pages.assert_called_once_with(lane.pages, page_count=6, limit=lane.total)
    saved = {path.name: path.read_bytes() for path in lane.out.iterdir()}
    assert all(b"private-canary" not in data for data in saved.values())
    assert sum(map(len, saved.values())) == lane.total
    assert json.loads(saved.pop("manifest.json")) == lane.manifest
    assert saved == lane.files


def test_the_receipt_counts_toward_the_output_ceiling(lane, cli, monkeypatch):
    monkeypatch.setattr(cli, "OUTPUT_LIMIT", lane.total - 1)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.out)
    cli._encode_pages.assert_called_once_with(lane.pages, page_count=6, limit=lane.total - 1)
    assert not lane.out.exists()


@pytest.mark.parametrize("source", INPUTS)
def test_reject_same_size_substitution_on_either_role_before_projection(lane, cli, source):
    (lane.runs / source).write_bytes(DRIFT)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.out)
    cli.build_view.assert_not_called()
    cli._version.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("source", INPUTS)
def test_recheck_both_copies_after_eight_closed_outputs(lane, cli, monkeypatch, source):
    write = cli._write
    pending = set(lane.files)

    def after_write(path, data):
        pending.remove(path.name)
        write(path, data)
        if not pending:
            (lane.runs / source).write_bytes(DRIFT)

    monkeypatch.setattr(cli, "_write", after_write)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.out)
    assert not pending and (lane.runs / source).read_bytes() == DRIFT
    assert {path.name for path in lane.out.iterdir()} == set(lane.files)


def test_a_separately_pinned_nonidentical_repeat_cannot_authorize_a_pair(lane, cli):
    repeat = INPUTS[1]
    (lane.runs / repeat).write_bytes(DRIFT)
    cli.PINS[repeat] = (len(DRIFT), identity(DRIFT)["sha256"])
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.out)
    cli.build_view.assert_not_called()
    assert not lane.out.exists()


def test_projected_receipt_must_identify_the_repeat_before_graphics(lane, cli):
    del lane.view["pins"][INPUTS[1]]
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.out)
    cli.build_view.assert_called_once_with(dict.fromkeys(INPUTS, BODY))
    cli._version.assert_not_called()
    cli.draw_pages.assert_not_called()
    assert not lane.out.exists()


@pytest.mark.parametrize("count", [5, 7])
def test_refuse_a_missing_or_surplus_family_sheet(lane, cli, count):
    cli._encode_pages.return_value = (b"stub", [b"stub"] * count)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.out)
    cli._encode_pages.assert_called_once_with(lane.pages, page_count=6, limit=cli.OUTPUT_LIMIT)
    assert not lane.out.exists()


def test_cli_refusal_keeps_private_record_details_out_of_terminal_output(
    lane, cli, monkeypatch, capsys
):
    cli.build_view.side_effect = ValueError("private-canary")
    monkeypatch.setattr(
        sys,
        "argv",
        ["export_intervals", "--runs-dir", str(lane.runs), "--output-dir", str(lane.out)],
    )
    with pytest.raises(SystemExit) as end:
        cli.main()
    captured = capsys.readouterr()
    assert end.value.code == 2 and captured.err and not captured.out
    assert "private-canary" not in captured.err and str(lane.runs) not in captured.err
    cli.build_view.assert_called_once_with(dict.fromkeys(INPUTS, BODY))
    cli.draw_pages.assert_not_called()
    assert not lane.out.exists()


def test_declared_size_above_the_confirmation_report_ceiling_is_refused_before_open(
    lane, cli, monkeypatch
):
    # Change just the declared size. The physical bodies stay tiny.
    monkeypatch.setattr(cli, "PINS", dict.fromkeys(INPUTS, (7_537_679, identity(BODY)["sha256"])))
    read = Mock(side_effect=AssertionError("oversized register reached the physical reader"))
    monkeypatch.setattr(cli, "_read_once", read)
    with pytest.raises(ValueError):
        cli.export(lane.runs, lane.out)
    read.assert_not_called()
    cli.build_view.assert_not_called()
    assert not lane.out.exists()
