"""Tiny integration cases with a controlled RSS reader, no full soak."""

import json
import sys

import pytest

from scripts import measure_consolidation_refusals as study
from src.shared.process_memory import ProcessRssSampler


@pytest.mark.parametrize("growth", [0, study.GROWTH_LIMIT + 1])
def test_refusals_do_not_consume_more_history_and_memory_stop_precedes_recovery(
    monkeypatch, tmp_path, growth
):
    monkeypatch.setattr(study, "ATTEMPTS", 4)
    monkeypatch.setattr(study, "BLOCKS", 2)
    monkeypatch.setattr(study, "BLOCK_SIZE", 3)
    rss = 50000

    def memory():
        return ProcessRssSampler(read_rss_bytes=lambda: rss)

    original = study.ActorShadowRuntime.consolidate

    def observed(self, event_id, operation):
        nonlocal rss
        if event_id == "extra-1":
            rss += growth
        return original(self, event_id, operation)

    monkeypatch.setattr(study, "ProcessRssSampler", memory)
    monkeypatch.setattr(study.ActorShadowRuntime, "consolidate", observed)
    output = tmp_path / "receipt.json"
    monkeypatch.setattr(sys, "argv", ["measure", "--output", str(output)])
    assert study.main() == int(bool(growth))
    saved = output.read_bytes()
    report = json.loads(saved)
    assert report["process_rss"]["peak_bytes"] == 50000 + growth
    assert (report["proposals"], report["failures"], report["commits"]) == (4, 3, 1)
    assert report["reads"] == report["reads_attempted"]
    assert report["initial_revision"] == 4
    if growth:
        assert report["status"] == "incomplete" and "RSS growth" in report["reason"]
        assert report["updates"] == 0 and report["reads"] == 7
        assert report["boundary_rss_bytes"] == [50000, 50000 + growth]
        assert "wake_receipts" not in report
    else:
        assert report["status"] == "complete"
        assert report["updates"] == report["wake_receipts"] == 1
        assert report["last_refusal_revision"] == 10
        assert report["boundary_rss_bytes"] == [50000] * 3
        assert report["duplicates"] == report["exhausted"] == 3
        assert report["refusals_attempted"] == 6 and report["reads"] == 11
    with pytest.raises(FileExistsError):
        study.main()
    assert output.read_bytes() == saved


@pytest.mark.parametrize("fault", [None, "counter", "rss", "reader"])
def test_concurrent_receipt_requires_intact_progress_before_recovery(monkeypatch, tmp_path, fault):
    monkeypatch.setattr(study, "ATTEMPTS", 4)
    rss = 50000
    monkeypatch.setattr(
        study, "ProcessRssSampler", lambda: ProcessRssSampler(read_rss_bytes=lambda: rss)
    )

    def scripted(serve, refuse, checkpoint, report, *, max_calls):
        nonlocal rss
        assert max_calls == 20_000_000
        report["pressure"] = {"reads": 0, "refusals": 0, "reader_stopped": False}
        window = report["pressure"]
        for index in range(6):
            refuse(index)
            window["refusals"] += 1
            if index % 2:
                serve()
                window["reads"] += 1
                if fault == "rss":
                    rss += study.GROWTH_LIMIT + 1
                checkpoint(index + 1)
        window["reader_stopped"] = fault != "reader"
        if fault == "counter":
            window["reads"] += 1

    monkeypatch.setattr(study, "pressure", scripted)
    path = tmp_path / "concurrent.json"
    monkeypatch.setattr(sys, "argv", ["measure", "--concurrent", "--output", str(path)])
    assert study.main() == int(fault is not None)
    receipt = json.loads(path.read_bytes())
    assert receipt["budget"]["max_wall_seconds"] == 90
    assert "blocks" not in receipt and "block_size" not in receipt
    assert receipt["proposals"] == 4
    assert receipt["reads"] == receipt["reads_attempted"]
    if fault:
        assert receipt["status"] == "incomplete" and receipt["updates"] == 0
        assert "wake_receipts" not in receipt
        assert ("RSS growth" if fault == "rss" else "accounting mismatch") in receipt["reason"]
        assert receipt["refusals_attempted"] == (2 if fault == "rss" else 6)
    else:
        assert receipt["status"] == "complete"
        assert receipt["wake_receipts"] == receipt["updates"] == 1
        assert receipt["reads"] == 8 and receipt["last_refusal_revision"] == 10
        assert receipt["duplicates"] == receipt["exhausted"] == 3
        assert receipt["boundary_rss_bytes"] == [50000] * 4
