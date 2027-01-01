"""CLI admission and completion over two tiny invented files and inert projection ports."""

from hashlib import sha256
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


INPUTS = tuple(
    f"p612-confirmation-findings{suffix}-pure/findings.result.json" for suffix in ("", "-repeat")
)
BODY = b'{"invented":1,"private":"body-canary"}'
DRIFT = BODY.replace(b":1", b":2")
TABLE = "| pair | summary |\n|---|---|\n| synthetic | unavailable |\n"


def pin(raw):
    return (len(raw), sha256(raw).hexdigest())


@pytest.fixture
def cli():
    return import_module("scripts.confirmation_crosswalk")


@pytest.fixture
def lane(tmp_path, monkeypatch, cli):
    assert set(cli.PINS) == set(INPUTS)
    assert set(cli.PINS.values()) == {
        (9_069_422, "89de3237ac7deb6ca443d3e2f9a19038331f322ab3659763e785b4dabdecad95")
    }
    runs = tmp_path / "runs"
    paths = {name: runs / name for name in INPUTS}
    for path in paths.values():
        path.parent.mkdir(parents=True)
        path.write_bytes(BODY)
    view = {"primary_statements": [{"invented": 1}], "hypothesis_conclusions": []}
    monkeypatch.setattr(cli, "PINS", dict.fromkeys(INPUTS, pin(BODY)))
    monkeypatch.setattr(cli, "build_view", Mock(return_value=view))
    monkeypatch.setattr(cli, "render", Mock(return_value=TABLE))
    return SimpleNamespace(runs=runs, paths=paths, view=view, argv=["--runs-dir", str(runs)])


def test_both_physical_copies_bracket_the_only_projection_and_table(lane, cli, monkeypatch, capsys):
    read = cli._read_once
    events = []

    def trace(path, sizes, consume):
        assert sizes == (len(BODY),)
        events.append(path)
        read(path, sizes, consume)

    def project(bodies):
        assert bodies == dict.fromkeys(INPUTS, BODY)
        events.append("projection")
        return lane.view

    def table(view):
        assert view is lane.view
        events.append("table")
        return TABLE

    monkeypatch.setattr(cli, "_read_once", trace)
    cli.build_view.side_effect = project
    cli.render.side_effect = table
    assert cli.main(lane.argv) == 0
    pair = list(lane.paths.values())
    assert events == [*pair, "projection", "table", *pair]
    captured = capsys.readouterr()
    assert captured.out == TABLE and captured.err == ""
    assert {path for path in lane.runs.parent.rglob("*") if path.is_file()} == set(pair)


@pytest.mark.parametrize("name", INPUTS)
@pytest.mark.parametrize("phase", ["admission", "completion"])
def test_same_size_change_in_either_role_keeps_stdout_empty(lane, cli, capsys, name, phase):
    assert DRIFT != BODY and len(DRIFT) == len(BODY)
    target = lane.paths[name]
    if phase == "admission":
        target.write_bytes(DRIFT)
    else:

        def drift(view):
            assert view is lane.view
            target.write_bytes(DRIFT)
            return TABLE

        cli.render.side_effect = drift

    with pytest.raises(SystemExit) as refused:
        cli.main(lane.argv)
    captured = capsys.readouterr()
    assert refused.value.code == 2 and captured.out == "" and captured.err
    assert "body-canary" not in captured.err and str(lane.runs) not in captured.err
    if phase == "admission":
        cli.build_view.assert_not_called()
        cli.render.assert_not_called()
    else:
        cli.build_view.assert_called_once_with(dict.fromkeys(INPUTS, BODY))
        cli.render.assert_called_once_with(lane.view)


@pytest.mark.parametrize("name", INPUTS)
def test_one_copy_alone_cannot_supply_the_other_role(lane, cli, name):
    path = lane.paths[name]
    path.rename(path.with_suffix(".absent"))
    with pytest.raises((ValueError, OSError)):
        cli.export(lane.runs)
    cli.build_view.assert_not_called()


@pytest.mark.parametrize(
    "fault", ["missing", "redirected", "distinct", "boolean", "ceiling", "digest"]
)
def test_the_pair_register_is_closed_before_any_physical_body_read(lane, cli, monkeypatch, fault):
    plan = cli.PINS
    repeat = INPUTS[1]
    if fault == "missing":
        del plan[repeat]
    elif fault == "redirected":
        plan["../unlisted"] = plan.pop(repeat)
    elif fault == "distinct":
        plan[repeat] = pin(DRIFT)
    else:
        count, digest = pin(BODY)
        if fault == "boolean":
            count = True
        elif fault == "ceiling":
            count = 9_069_423
        else:
            digest = "f" * 63
        monkeypatch.setattr(cli, "PINS", dict.fromkeys(INPUTS, (count, digest)))
    read = Mock(side_effect=AssertionError("plan admitted a read"))
    monkeypatch.setattr(cli, "_read_once", read)
    with pytest.raises(ValueError):
        cli.export(lane.runs)
    read.assert_not_called()
    cli.build_view.assert_not_called()


def test_a_matching_digest_cannot_hide_a_short_callback_stream(lane, cli, monkeypatch):
    short = BODY[:-1]
    monkeypatch.setattr(cli, "PINS", dict.fromkeys(INPUTS, (len(BODY), sha256(short).hexdigest())))

    def underdeliver(path, sizes, consume):
        assert sizes == (len(BODY),)
        consume(short)

    monkeypatch.setattr(cli, "_read_once", underdeliver)
    with pytest.raises(ValueError):
        cli.export(lane.runs)
    cli.build_view.assert_not_called()


def test_chunk_boundaries_are_independent_between_twins_and_passes(lane, cli, monkeypatch):
    cuts = iter((1, 9, 17, len(BODY) - 1))

    def partition(path, sizes, consume):
        mid = next(cuts)
        consume(BODY[:mid])
        consume(BODY[mid:])

    monkeypatch.setattr(cli, "_read_once", partition)
    assert cli.export(lane.runs) == TABLE
    assert next(cuts, None) is None
    cli.build_view.assert_called_once_with(dict.fromkeys(INPUTS, BODY))
    cli.render.assert_called_once_with(lane.view)


def test_a_projection_refusal_cannot_print_body_or_path_information(lane, cli, capsys):
    cli.build_view.side_effect = ValueError(f"body-canary {lane.runs}")
    with pytest.raises(SystemExit) as refused:
        cli.main(lane.argv)
    captured = capsys.readouterr()
    assert refused.value.code == 2 and captured.out == "" and captured.err
    assert "body-canary" not in captured.err and str(lane.runs) not in captured.err
    cli.build_view.assert_called_once_with(dict.fromkeys(INPUTS, BODY))
    cli.render.assert_not_called()
