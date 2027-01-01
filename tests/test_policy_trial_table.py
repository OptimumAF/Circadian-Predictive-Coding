"""Exercise the saved-order Markdown projection with tiny invented records and no file reads."""

from copy import deepcopy
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import stat
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


# Stored positions copied from the public b18 guide. No sorting of fixture metrics.
ACCURACY = (5, 3, 1, 2, 10, 14, 17, 6, 4, 9)
BALANCED = (3, 5, 10, 17, 6, 2, 16, 9, 15, 14)
WINNERS = {
    "best_accuracy": 5,
    "best_train_speed": 16,
    "best_inference_speed": 15,
    "best_balanced": 3,
}


@pytest.fixture
def cli():
    return import_module("scripts.policy_trial_table")


@pytest.fixture
def report():
    # Deliberate ties make any implicit reordering visible. No stored record enters this fixture.
    trials = [
        {
            "trial": number,
            "params": {} if number == 1 else {"flag": True, "index": number},
            "report": {
                "test_accuracy": 0.625,
                "balanced_score": 0.632145987654321,
                "train_seconds": float(f"{number}.125"),
                "train_samples_per_second": 75.5 if number == 16 else 50.25,
                "inference_samples_per_second": 83.5 if number == 15 else 70.75,
                "extra": {"signed": 0.0, "one": 1.0},
            },
        }
        for number in range(1, 19)
    ]

    def copy_of(number):
        return deepcopy(trials[number - 1])

    return {
        "dataset": {"synthetic": True},
        "trials": trials,
        "top10_by_accuracy": [copy_of(number) for number in ACCURACY],
        "top10_by_balanced_score": [copy_of(number) for number in BALANCED],
        **{role: copy_of(number) for role, number in WINNERS.items()},
    }


def packed(report):
    return json.dumps(report, separators=(",", ":")).encode()


def accept(cli, monkeypatch, raw):
    assert 0 < len(raw) <= 24 * 1024
    monkeypatch.setattr(cli, "SIZE", len(raw))
    monkeypatch.setattr(cli, "SHA256", sha256(raw).hexdigest())


def test_fixed_physical_register_excludes_a_normalized_copy(cli):
    assert (
        cli.FILE
        == Path(__file__).absolute().parents[1] / "benchmark_circadian_policy_sweep_results.json"
    )
    assert cli.SIZE == 53_335
    assert cli.SHA256 == "cb1b0a8ed0d766d2907e44ff2e45763dc5344eda0c4aa02668eeb922f10b2d2f"


def test_every_saved_position_and_winner_survives_ties_in_original_order(cli, report, monkeypatch):
    raw = packed(report)
    accept(cli, monkeypatch, raw)
    result = cli.render(raw)
    assert not result.endswith("\n")
    header, divider, *rows = result.splitlines()
    assert header == (
        "| Trial | Accuracy place | Balanced place | Test accuracy | Balanced score | "
        "Train (s) | Train/s | Infer/s | Winner |"
    )
    assert divider.count("|") == 10 and len(rows) == 18
    # Truth table in original trial order, including absence from either stored list.
    positions = (
        (3, None, "-"),
        (4, 6, "-"),
        (2, 1, "balanced"),
        (9, None, "-"),
        (1, 2, "accuracy"),
        (8, 5, "-"),
        (None, None, "-"),
        (None, None, "-"),
        (10, 8, "-"),
        (5, 3, "-"),
        (None, None, "-"),
        (None, None, "-"),
        (None, None, "-"),
        (6, 10, "-"),
        (None, 9, "inference"),
        (None, 7, "training"),
        (7, 4, "-"),
        (None, None, "-"),
    )
    for number, (row, (accuracy, balanced, winner)) in enumerate(
        zip(rows, positions, strict=True), 1
    ):
        assert row.split("|") == [
            "",
            " 1 `{}` " if number == 1 else f" {number} ",
            f" {accuracy or 'outside ten'} ",
            f" {balanced or 'outside ten'} ",
            " 0.625 ",
            " 0.632145987654321 ",
            f" {number}.125 ",
            " 75.5 " if number == 16 else " 50.25 ",
            " 83.5 " if number == 15 else " 70.75 ",
            f" {winner} ",
            "",
        ]


def test_command_reads_one_body_and_adds_one_line_break(cli, monkeypatch, capsys):
    # Simulate all filesystem ports, including the pre/post path surveys.
    body = b"opaque"
    info = SimpleNamespace(
        st_dev=1,
        st_ino=2,
        st_nlink=1,
        st_mode=stat.S_IFREG,
        st_size=len(body),
        st_mtime_ns=3,
        st_ctime_ns=4,
    )
    inspect = Mock(return_value=([(1, 1)], info))
    port = SimpleNamespace(
        O_RDONLY=0,
        open=Mock(return_value=17),
        fstat=Mock(return_value=info),
        read=Mock(return_value=body),
        close=Mock(),
    )
    render = Mock(return_value="| fixture |")
    monkeypatch.setattr(cli, "FILE", Path("invented-slot"))
    monkeypatch.setattr(cli, "SIZE", len(body))
    monkeypatch.setattr(cli, "_inspect", inspect)
    monkeypatch.setattr(cli, "os", port)
    monkeypatch.setattr(cli, "render", render)
    cli.main()
    assert inspect.call_count == port.fstat.call_count == 2
    port.open.assert_called_once_with(cli.FILE, 0)
    port.read.assert_called_once_with(17, len(body))
    port.close.assert_called_once_with(17)
    render.assert_called_once_with(body)
    captured = capsys.readouterr()
    assert captured.out == "| fixture |\n" and captured.err == ""


@pytest.mark.parametrize("drift", ["length", "same length"])
def test_both_physical_guards_run_before_parsing(cli, report, monkeypatch, drift):
    raw = packed(report) + b"\r\n"
    accept(cli, monkeypatch, raw)
    changed = raw[:-2] + (b"\n" if drift == "length" else b" \n")
    assert changed != raw
    decoder = Mock(wraps=json)
    monkeypatch.setattr(cli, "json", decoder)
    with pytest.raises(ValueError):
        cli.render(changed)
    decoder.loads.assert_not_called()


@pytest.mark.parametrize("token", [b"NaN", b"1e999", b'true,"flag":true'])
def test_even_resealed_extra_fields_must_be_unique_and_finite(cli, report, monkeypatch, token):
    raw = packed(report).replace(b'"flag":true', b'"flag":' + token, 1)
    assert raw != packed(report)
    accept(cli, monkeypatch, raw)
    with pytest.raises(ValueError):
        cli.render(raw)


@pytest.mark.parametrize(
    "fault",
    [
        "wrong root key",
        "missing trial",
        "swapped trials",
        "boolean trial",
        "filled default",
        "boolean accuracy",
        "reversed tie",
        "balanced cutoff",
        "false winner",
        "boolean becomes integer",
        "float becomes integer",
        "negative zero",
    ],
)
def test_resealing_cannot_authorize_structure_or_typed_copy_drift(cli, report, monkeypatch, fault):
    rows = report["trials"]
    if fault == "wrong root key":
        report["unrecorded"] = False
    elif fault == "missing trial":
        rows.pop()
    elif fault == "swapped trials":
        rows[0], rows[1] = rows[1], rows[0]
    elif fault == "boolean trial":
        rows[0]["trial"] = True
    elif fault == "filled default":
        rows[0]["params"] = {"invented": True}
        report["top10_by_accuracy"][2]["params"] = deepcopy(rows[0]["params"])
    elif fault == "boolean accuracy":
        rows[17]["report"]["test_accuracy"] = False
    elif fault == "reversed tie":
        copies = report["top10_by_accuracy"]
        copies[0], copies[1] = copies[1], copies[0]
    elif fault == "balanced cutoff":
        report["top10_by_balanced_score"][-1] = deepcopy(rows[17])
    elif fault == "false winner":
        report["best_accuracy"] = deepcopy(rows[2])
    elif fault == "boolean becomes integer":
        report["best_inference_speed"]["params"]["flag"] = 1
    elif fault == "float becomes integer":
        report["best_train_speed"]["report"]["extra"]["one"] = 1
    else:
        report["best_balanced"]["report"]["extra"]["signed"] = -0.0
    raw = packed(report)
    accept(cli, monkeypatch, raw)
    with pytest.raises(ValueError):
        cli.render(raw)
