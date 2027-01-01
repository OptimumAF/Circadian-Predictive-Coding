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
