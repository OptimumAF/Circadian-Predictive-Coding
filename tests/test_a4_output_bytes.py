"""A4 file controls using invented reports and in-memory destinations only."""

from argparse import Namespace
from functools import partial
from pathlib import Path
from unittest.mock import Mock, mock_open

import pytest

from scripts import minigrid_a4_adaptation as app


@pytest.fixture(params=["ordinary", "reference"])
def writer(request, monkeypatch):
    assert app._A4_RESULT_MAX_BYTES == 8 * 1024**2
    monkeypatch.setattr(app, "_A4_RESULT_MAX_BYTES", 96)
    destination = Mock(spec=Path)
    destination.exists.return_value = False
    destination.open = mock_open()
    run = Mock()
    parser = Mock()
    parser.error.side_effect = AssertionError
    if request.param == "reference":
        monkeypatch.setattr(app, "run_adaptation", None)
        monkeypatch.setattr(app, "run_fresh_adaptation", run)
        monkeypatch.setattr(app, "ReferencePolicy", Mock())
        args = Namespace(
            example_affine_a4=True,
            context_linear_reference="periodic",
            ready_feedback=True,
            describe=False,
            output=destination,
        )
        return partial(app.handle_reference_cli, args, parser), run, destination

    monkeypatch.setattr(app, "run_fresh_adaptation", None)
    monkeypatch.setattr(app, "run_adaptation", run)
    args = Namespace(
        context_linear_a4_adaptation=True,
        source=Path("invented"),
        describe=False,
        output=destination,
    )
    return partial(app.handle_cli, args, parser), run, destination


def check_delivery(destination, capsys, expected):
    # Default Windows text translation would add a CR per LF after the byte check.
    destination.open.assert_called_once_with("x", encoding="utf8", newline="\n")
    destination.open.return_value.write.assert_called_once_with(expected)
    assert capsys.readouterr().out == expected


def test_exact_cap_includes_one_final_lf(writer, capsys):
    invoke, run, destination = writer
    run.return_value = {"status": "complete", "note": "x" * 55}
    expected = '{\n  "status": "complete",\n  "note": "' + "x" * 55 + '"\n}\n'
    assert len(expected.encode("utf8")) == 96
    invoke()
    run.assert_called_once()
    check_delivery(destination, capsys, expected)


@pytest.mark.parametrize("reason", ["one-byte-over", "nonfinite"])
def test_reject_before_open_or_print(writer, capsys, reason):
    invoke, run, destination = writer
    note = "x" * 56 if reason == "one-byte-over" else float("nan")
    run.return_value = {"status": "complete", "note": note}
    with pytest.raises(ValueError):
        invoke()
    run.assert_called_once()
    destination.open.assert_not_called()
    assert capsys.readouterr().out == ""


def test_existing_output_refused_before_work(writer, capsys):
    invoke, run, destination = writer
    destination.exists.return_value = True
    with pytest.raises(FileExistsError):
        invoke()
    run.assert_not_called()
    destination.open.assert_not_called()
    assert capsys.readouterr().out == ""


def test_raced_output_refused_without_retry(writer, capsys):
    invoke, run, destination = writer
    run.return_value = {"status": "complete"}
    destination.open.side_effect = FileExistsError
    with pytest.raises(FileExistsError):
        invoke()
    run.assert_called_once()
    destination.open.assert_called_once_with("x", encoding="utf8", newline="\n")
    destination.open.return_value.write.assert_not_called()
    assert capsys.readouterr().out == ""


def test_incomplete_output_is_preserved_before_exit(writer, capsys):
    invoke, run, destination = writer
    run.return_value = {"status": "incomplete"}
    with pytest.raises(SystemExit) as failure:
        invoke()
    assert failure.value.code == 2
    run.assert_called_once()
    check_delivery(destination, capsys, '{\n  "status": "incomplete"\n}\n')
