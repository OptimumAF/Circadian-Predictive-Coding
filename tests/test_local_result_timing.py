"""Scripted artifact intervals over literal reports and exclusive text output."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from itertools import count
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.infra.local_result_json import write_local_json_payload, write_local_result_json
from src.infra.local_result_timing import ResultWrite, ResultWriteTiming, WriteInterval


@dataclass
class Report:
    name: str
    values: Any


def test_scripted_intervals_preserve_payload_bytes_and_separate_conversion(tmp_path):
    report = Report("μ", {"array": np.array([0.5, 0.75]), "count": np.int64(2)})
    timing = ResultWriteTiming(count(0, 3).__next__)
    write_local_result_json(report, tmp_path / "default.json")
    write_local_result_json(report, tmp_path / "observed.json", timing=timing)
    first = timing.writes
    write_local_json_payload(asdict(report), tmp_path / "payload.json", timing=timing)

    expected = {"name": "μ", "values": {"array": [0.5, 0.75], "count": 2}}
    encoded = (json.dumps(expected, indent=2) + "\n").replace("\n", os.linesep).encode()
    for name in ("default", "observed", "payload"):
        assert (tmp_path / f"{name}.json").read_bytes() == encoded
    nested = (WriteInterval("encode", 3, False), WriteInterval("file", 3, False))
    assert first == (
        ResultWrite(
            WriteInterval("writer", 21, False), (WriteInterval("convert", 3, False), *nested)
        ),
    )
    assert timing.writes == (*first, ResultWrite(WriteInterval("writer", 15, False), nested))


def test_existing_path_refusal_records_attempted_file_interval_and_keeps_original(tmp_path):
    target = tmp_path / "occupied.json"
    target.write_bytes(b"already complete")
    timing = ResultWriteTiming(count().__next__)
    with pytest.raises(FileExistsError):
        write_local_json_payload({"new": True}, target, timing=timing)
    assert target.read_bytes() == b"already complete"
    (write,) = timing.writes
    assert write.writer == WriteInterval("writer", 5, True)
    assert write.stages == (WriteInterval("encode", 1, False), WriteInterval("file", 1, True))


@pytest.mark.parametrize(
    ("value", "error", "stage"),
    [
        ({"wrong": "role"}, TypeError, "convert"),
        (Report("x", object()), TypeError, "encode"),
        (Report("x", float("nan")), ValueError, "encode"),
        (Report("x", np.array([float("inf")])), ValueError, "encode"),
    ],
)
def test_conversion_and_encoding_errors_stop_before_open(tmp_path, value, error, stage):
    timing = ResultWriteTiming(count().__next__)
    with pytest.raises(error):
        write_local_result_json(value, tmp_path / "bad.json", timing=timing)
    assert list(tmp_path.iterdir()) == []
    (write,) = timing.writes
    assert write.writer.raised
    assert write.stages[-1] == WriteInterval(stage, 1, True)
    assert [s.stage for s in write.stages] == (
        ["convert"] if stage == "convert" else ["convert", "encode"]
    )


@pytest.mark.parametrize("fault", ["open", "write", "close"])
def test_file_stage_includes_open_write_and_close_even_on_error(monkeypatch, fault):
    calls = []
    original = OSError("scripted publication fault")

    def visit(name):
        calls.append(name)
        if name == fault:
            raise original

    def write(content):
        assert content == "{}\n"
        visit("write")

    @contextmanager
    def open_file(path, mode, *, encoding):
        assert mode == "x" and encoding == "utf-8"
        visit("open")
        try:
            yield SimpleNamespace(write=write)
        finally:
            visit("close")

    def tick():
        calls.append("clock")
        return len(calls)

    timing = ResultWriteTiming(tick)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", open_file)
        with pytest.raises(OSError) as caught:
            write_local_json_payload({}, "synthetic.json", timing=timing)

    assert caught.value is original
    operations = ["open"] if fault == "open" else ["open", "write", "close"]
    assert calls == ["clock"] * 4 + operations + ["clock"] * 2
    (record,) = timing.writes
    assert record.stages[-1] == WriteInterval("file", 1 + len(operations), True)
    assert record.writer.raised


@pytest.mark.parametrize("bad", [-1, 3.1, False, None, "8", 7])
def test_bad_nested_tick_preserves_other_intervals_and_write(tmp_path, bad):
    clock = iter([5, 6, 8, 10, bad, 14])
    timing = ResultWriteTiming(clock.__next__)
    target = tmp_path / "fresh.json"
    write_local_json_payload({}, target, timing=timing)
    assert json.loads(target.read_bytes()) == {}
    (record,) = timing.writes
    assert record.writer == WriteInterval("writer", 9, False)
    assert record.stages == (WriteInterval("encode", 2, False), WriteInterval("file", None, False))


def test_clock_failure_cannot_hide_an_error_or_turn_a_completed_write_into_a_retry(tmp_path):
    def fault():
        raise RuntimeError("observer clock unavailable")

    timing = ResultWriteTiming(fault)
    target = tmp_path / "once.json"
    write_local_json_payload({"index": 0}, target, timing=timing)
    original = target.read_bytes()
    with pytest.raises(FileExistsError):
        write_local_json_payload({"index": 1}, target, timing=timing)
    assert target.read_bytes() == original and json.loads(original) == {"index": 0}
    success, failure = timing.writes
    assert success.writer == WriteInterval("writer", None, False)
    assert failure.writer == WriteInterval("writer", None, True)
    assert success.stages[-1] == WriteInterval("file", None, False)
    assert failure.stages[-1] == WriteInterval("file", None, True)


def test_unavailable_final_tick_keeps_successful_zero_cost_stages(tmp_path):
    timing = ResultWriteTiming(iter([0, 0, 0, 0, 0]).__next__)
    target = tmp_path / "complete.json"
    write_local_json_payload([], target, timing=timing)
    (receipt,) = timing.writes
    assert receipt.writer == WriteInterval("writer", None, False)
    assert receipt.stages == (WriteInterval("encode", 0, False), WriteInterval("file", 0, False))
    assert json.loads(target.read_bytes()) == []


def test_observation_preserves_original_conversion_error_identity(tmp_path):
    original = LookupError("fixture conversion error")

    class Unavailable:
        def __deepcopy__(self, memo):
            raise original

    timing = ResultWriteTiming(iter([1, 3]).__next__)
    with pytest.raises(LookupError) as failure:
        write_local_result_json(Report("x", Unavailable()), tmp_path / "bad.json", timing=timing)
    assert failure.value is original
    (receipt,) = timing.writes
    assert receipt.writer == WriteInterval("writer", None, True)
    assert receipt.stages == (WriteInterval("convert", None, True),)
    assert list(tmp_path.iterdir()) == []


def test_ordinary_calls_do_not_start_an_observer(monkeypatch, tmp_path):
    def unexpected(*args):
        pytest.fail("default writer read an observation clock")

    monkeypatch.setattr(ResultWriteTiming, "observe", unexpected)
    write_local_json_payload({}, tmp_path / "payload.json")
    write_local_result_json(Report("x", 0), tmp_path / "result.json")
    assert len(list(tmp_path.iterdir())) == 2
