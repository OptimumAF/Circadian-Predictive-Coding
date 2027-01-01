"""Only a five-unit literal ring and scripted timers. Never run either study tier."""

from itertools import count
import json

import numpy as np
import pytest

from scripts import run_partition_restart as demo
from scripted_process_memory import scripted_rss_sampler


@pytest.fixture
def tiny(monkeypatch):
    for key in demo.THREADS:
        monkeypatch.setenv(key, "1")
    monkeypatch.setattr(demo, "TIERS", ((5, 20, 11),))
    monkeypatch.setattr(demo, "PAIRS", 1)
    monkeypatch.setattr(demo, "STEPS", 5)
    monkeypatch.setattr(demo, "SPLIT", 3)
    monkeypatch.setattr(demo, "ProcessRssSampler", scripted_rss_sampler)
    monkeypatch.setattr(demo, "perf_counter_ns", count(0, 10).__next__)

    def vectors(width):
        assert width == 5
        initial = np.array([0.1, 0.0, -0.2, 0.2, -0.1])
        drives = np.zeros((8, 5))
        drives[:, 2] = [0.02, -0.01, 0.03, -0.04, 0.05, -0.06, 0.07, -0.08]
        return initial, drives

    monkeypatch.setattr(demo, "_vectors", vectors)


def failed():
    data, complete = demo._run()
    assert not complete and len(data) <= demo.LIMIT
    report = json.loads(data)
    assert report["status"] == "incomplete" and "timings" not in report
    return report


def test_fixed_ceiling_without_generation():
    assert demo.TIERS == ((300, 1200, 81), (3000, 12000, 81))
    assert (demo.STEPS, demo.SPLIT, demo.PAIRS, demo.OWNERS) == (100, 53, 3, 3)
    assert demo.OFFSETS == (0, 1, 7, 19)
    assert demo.WEIGHTS == (0.40, -0.15, 0.08, 0.05)
    assert (demo.WALL_NS, demo.RSS, demo.LIMIT) == (30 * 10**9, 256 * 1024**2, 256 * 1024)


def test_exact_controls_and_exclusive_receipt(tiny, tmp_path, monkeypatch):
    path = tmp_path / "bounded.json"
    assert demo.main(["--output", str(path)]) == 0
    data = path.read_bytes()
    report = json.loads(data)
    assert len(data) <= demo.LIMIT and report["status"] == "complete"
    (tier,) = report["tiers"]
    assert (tier["edges"], tier["crossings"]) == (20, 11)
    assert tier["input_bytes"] == [160, 160, 160, 40, 320]
    (pair,) = tier["pairs"]
    assert pair["states_verified"] == 6
    assert pair["serial_projections"] == 5 and pair["owner_projections"] == 15
    assert (
        pair["source_graph_bytes"]
        == pair["serial_graph_bytes"]
        == pair["target_graph_bytes"]
        == 480
    )
    assert pair["source_crossings"] == pair["target_crossings"] == 11
    assert (pair["trace_bytes"], pair["row_bytes"]) == (200, 40)
    assert (pair["logical_bytes"], pair["frame_bytes"]) == (148, 158)
    expected = dict(
        serial_setup=1,
        serial_tick=5,
        source_setup=1,
        before_tick=3,
        source_checkpoint=1,
        capture_encode=1,
        target_setup=1,
        target_checkpoint=1,
        restore=1,
        after_tick=2,
    )
    assert list(pair["phases"]) == list(expected)
    for name, n in expected.items():
        assert pair["phases"][name] == dict(attempted=n, returned=n, ns=[10] * n)
    assert report["timings"] == [
        [
            dict(
                serial_steps_per_second=1e8,
                partition_steps_per_second=1e8,
                cold_restart_ns=30,
                save_ns=20,
            )
        ]
    ]
    monkeypatch.setattr(demo, "_run", lambda: pytest.fail("existing path launched work"))
    with pytest.raises(SystemExit):
        demo.main(["--output", str(path)])
    assert path.read_bytes() == data


@pytest.mark.parametrize("key", demo.THREADS)
def test_no_setup_on_missing_thread_limit(tiny, monkeypatch, key):
    monkeypatch.delenv(key)
    result = failed()
    assert result["tiers"] == [] and result["reason"] == "thread preflight"


@pytest.mark.parametrize("counts", [(19, 11), (20, 12)])
def test_independent_edge_and_cut_counts(tiny, monkeypatch, counts):
    monkeypatch.setattr(demo, "TIERS", ((5, *counts),))
    result = failed()
    assert result["reason"] == "unexpected graph totals"
    assert result["tiers"][0]["pairs"] == []


@pytest.mark.parametrize("fault", ["body", "tick", "state", "drive"])
def test_no_continuation_after_bad_restart(tiny, monkeypatch, fault):
    real = demo.restore_partition

    def restore(target, data, **kw):
        if fault == "body":
            data = data[:-1] + bytes([data[-1] ^ 1])
        real(target, data, **kw)
        if fault == "tick":
            target._tick = 0
        if fault == "state":
            target._state[0] = np.nextafter(target._state[0], 1.0)
        if fault == "drive":
            target._drives = np.roll(target._drives, 1, axis=0)

    monkeypatch.setattr(demo, "restore_partition", restore)
    report = failed()
    (pair,) = report["tiers"][0]["pairs"]
    cost = pair["phases"]["restore"]
    assert cost == dict(attempted=1, returned=int(fault != "body"), ns=[10])
    assert pair["owner_projections"] == (12 if fault == "drive" else 9)
    if fault == "drive":
        assert pair["phases"]["after_tick"]["returned"] == 1
        assert pair["mismatch"]["tick"] == 4
    else:
        assert "after_tick" not in pair["phases"]
    if fault == "state":
        assert pair["mismatch"]["tick"] == 3


def test_failed_tick_is_charged_without_retry(tiny, monkeypatch, tmp_path):
    def stop(self):
        raise RuntimeError("not report content")

    monkeypatch.setattr(demo.PartitionedRecurrence, "advance", stop)
    path = tmp_path / "interrupted.json"
    assert demo.main(["--output", str(path)]) == 1
    data = path.read_bytes()
    assert b"not report content" not in data
    report = json.loads(data)
    assert report["status"] == "incomplete" and "timings" not in report
    (pair,) = report["tiers"][0]["pairs"]
    assert pair["phases"]["before_tick"] == dict(attempted=1, returned=0, ns=[10])
    assert pair["serial_projections"] == 5 and pair["owner_projections"] == 0
    assert "source_checkpoint" not in pair["phases"]
    assert pair["unconfirmed_owner_projection_upper_bound"] == 3


@pytest.mark.parametrize("fault", ["rss", "time"])
def test_late_limit_keeps_the_charge(tiny, monkeypatch, fault):
    capture = demo.encode_partition

    def exceed(runner):
        result = capture(runner)
        monkeypatch.setattr(demo, "RSS" if fault == "rss" else "WALL_NS", 1)
        return result

    monkeypatch.setattr(demo, "encode_partition", exceed)
    report = failed()
    assert report["phase"] == "capture_encode"
    (pair,) = report["tiers"][0]["pairs"]
    assert pair["phases"]["capture_encode"]["returned"] == 1
    assert pair["frame_bytes"] == 158
    assert "target_setup" not in pair["phases"]


def test_final_guard_and_report_bound_suppress_timings(tiny, monkeypatch):
    encode = demo._json

    def oversize(report):
        return encode(report) + (b" " * demo.LIMIT if "timings" in report else b"")

    monkeypatch.setattr(demo, "_json", oversize)
    result = failed()
    assert result["reason"] == "final output limit"
    assert result["tiers"][0]["pairs"][0]["states_verified"] == 6


def test_missing_rss_refuses_before_inputs(tiny, monkeypatch):
    real = demo.ProcessRssSampler

    def unavailable(**kw):
        sampler = real(**kw)
        sampler.read_rss_bytes = lambda: None
        return sampler

    monkeypatch.setattr(demo, "ProcessRssSampler", unavailable)
    report = failed()
    assert report["tiers"] == []
    assert report["reason"] == "RSS unavailable"


def test_final_sample_counts_after_all_ticks(tiny, monkeypatch):
    real = demo.ProcessRssSampler
    encode = demo._json
    final = False

    def sampler(**kwargs):
        result = real(**kwargs)
        result.read_rss_bytes = lambda: demo.RSS + 1 if final else 1024
        return result

    def finish(report):
        nonlocal final
        final = True
        return encode(report)

    monkeypatch.setattr(demo, "ProcessRssSampler", sampler)
    monkeypatch.setattr(demo, "_json", finish)
    report = failed()
    assert report["rss"]["peak_bytes"] == demo.RSS + 1
    assert report["phase"] == "finalize" and report["reason"] == "RSS limit"


def test_signed_zero_is_a_mismatch():
    pair: demo.Row = dict(states_verified=0)
    with pytest.raises(RuntimeError, match="state differs"):
        demo._compare(pair, 1, np.array([-0.0]), np.array([0.0]))
    assert pair["states_verified"] == 0
    assert pair["mismatch"]["index"] == 0
