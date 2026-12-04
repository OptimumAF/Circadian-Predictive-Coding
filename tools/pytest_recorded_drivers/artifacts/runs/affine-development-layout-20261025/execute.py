"""One readonly168 case and one finite new-result-only stdlib reader."""

import json
from pathlib import Path
import os
import subprocess
import sys
from time import monotonic
from typing import Any
import xml.etree.ElementTree as ET

stage = Path(__file__).resolve().parent
root = stage.parents[2]
sys.path.insert(0, str(root))
from src.shared.process_memory import ProcessRssSampler


def summarize(report):
    games = report.get("games") or {}
    rows = games.get("episodes", [])
    result: dict[str, Any] = dict(
        complete=False,
        status=report.get("status"),
        reason=report.get("reason"),
        observed_cues=[row["cue"] for row in rows],
        outcomes=[
            dict(
                cue=row["cue"],
                status=row["status"],
                success=row.get("success"),
                steps=(row.get("environment") or {}).get("environment_steps"),
                returned=row.get("return"),
                terminated=(row.get("environment") or {}).get("terminated"),
                truncated=(row.get("environment") or {}).get("truncated"),
                closed=(row.get("environment") or {}).get("closed"),
            )
            for row in rows
        ],
        source=report.get("source"),
        budget=report.get("budget"),
        work=games.get("work"),
        state_unchanged=games.get("state_unchanged"),
    )
    if report.get("status") == "complete":
        assert games["status"] == "complete" and games["state_unchanged"] is True
        assert [(r["context"], r["cue"], r["source_role"]) for r in rows] == [
            ("A", "blue", "probe_test"),
            ("A", "red", "probe_test"),
        ]
        for row in rows:
            e = row["environment"]
            assert (
                row["status"] == "complete"
                and row["state_unchanged"] is True
                and e["closed"] is True
            )
            assert e["layout"] == dict(
                context="A", rotation=0, branch_row=4, swap_keys=False, wall_color="grey"
            )
            assert e["role"] == "probe_test" and e["seed"] == 17 and e["max_steps"] == 16
            assert not e["failure_work_may_be_unobserved"]
            assert row["success"] == bool(
                e["terminated"] and not e["truncated"] and e["total_return"] > 0
            )
        assert (
            report["budget"]["updates_completed"]
            == report["budget"]["replay_examples_completed"]
            == 0
        )
        result.update(
            complete=True,
            successes=sum(r["success"] for r in rows),
            steps=[r["environment"]["environment_steps"] for r in rows],
            interpretation="two fixed development observations; no general reliability/CPC/matched-compute/release claim",
        )
    return result


def main():
    for name in ("windows-2", "linux-1"):
        data = json.loads((stage / (name + ".json")).read_text())
        assert data["status"] == 0
        suites = list(ET.parse(stage / (name + ".xml")).getroot().iter("testsuite"))
        assert all(
            int(s.get(k, "0")) == 0 for s in suites for k in ("failures", "errors", "skipped")
        )
    checks = json.loads((stage / "statics-final3.json").read_text())["checks"]
    assert len(checks) == 4 and all(c["exit_code"] == 0 for c in checks)
    assert "SELF-REVIEW: GO" in (stage / "REVIEW.md").read_text()
    for name in ("actual.json", "case-work.json", "execution.json", "result-summary.json"):
        assert not (stage / name).exists(), "168 attempt already entered: " + name
    receipt: dict[str, Any] = dict(
        complete=False, scientific_attempt_spent=True, reader_spent=False
    )
    with (stage / "execution.json").open("x") as out:
        json.dump(receipt, out)
    started = monotonic()
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
    )
    command = [sys.executable, "-B", str(stage / "case.py")]
    receipt["command"] = command
    with ProcessRssSampler(interval_seconds=0.02) as memory:
        try:
            with (stage / "actual.log").open("x") as log:
                child = subprocess.Popen(
                    command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT
                )
                receipt["pid"] = child.pid
                try:
                    code = child.wait(timeout=165)
                except subprocess.TimeoutExpired:
                    receipt["timeout"] = True
                    if os.name == "nt":
                        # Windows venv launchers can own the actual interpreter
                        # as a child. Stop our complete process tree, not just
                        # its redirector; never target an unrelated process.
                        subprocess.run(
                            ["taskkill", "/PID", str(child.pid), "/T", "/F"],
                            timeout=5,
                            check=False,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.STDOUT,
                        )
                    else:
                        child.kill()
                    code = child.wait(timeout=5)
            receipt["returncode"] = code
            receipt["reader_spent"] = True
            read_started = monotonic()
            paths = [stage / "actual.json", stage / "case-work.json"]
            sizes = [p.stat().st_size if p.exists() else 0 for p in paths]
            assert sum(sizes) <= 4 * 1024**2
            result, work = [
                json.loads(p.read_text()) if size else None
                for p, size in zip(paths, sizes, strict=True)
            ]
            summary: dict[str, Any] = (
                summarize(result)
                if result is not None
                else dict(complete=False, reason="no result returned")
            )
            summary["observed_costs"] = work
            summary["reader_seconds"] = monotonic() - read_started
            assert summary["reader_seconds"] < 5
            if summary["complete"]:
                assert result is not None and work is not None
                assert code == 0 and work["complete"] is True
                assert (
                    result["source"]["source_sha256"]
                    == "f9d8ff7b14b562e73318f28d4d61898970b222c0ca0edb676b0cb2c35fdf89db"
                )
                assert result["source"]["source_bytes"] == 1809281
                assert result["source"]["training_authority_restored"] is False
                assert result["source"]["catalogue"]["committed_rows"] == dict(
                    arrivals=90, replay=162, native=252
                )
                assert work["counts"]["source_payload_reads"] == 1
                assert work["counts"]["forbidden"] == 0
                assert (
                    work["counts"]["wrappers_restored"] is True
                    and not work["counts"]["quota_stopped"]
                )
                assert work["counts"]["environments"] == work["counts"]["closes"] == 2
                assert work["counts"]["steps"] == work["counts"]["step_returns"]
                assert work["sampled_peak_rss_bytes"] < 512 * 1024**2
            with (stage / "result-summary.json").open("x") as out:
                json.dump(summary, out, indent=2, allow_nan=False)
            receipt["complete"] = summary["complete"]
        except Exception as error:
            receipt["error"] = f"{type(error).__name__}: {error}"[:512]
        finally:
            receipt["seconds"] = monotonic() - started
            receipt["parent_peak_rss_bytes"] = memory.peak_bytes
            receipt["stage_bytes"] = sum(p.stat().st_size for p in stage.iterdir() if p.is_file())
            (stage / "execution.json").write_text(json.dumps(receipt, indent=2) + "\n")
    assert (
        receipt["seconds"] < 180
        and memory.peak_bytes is not None
        and memory.peak_bytes < 256 * 1024**2
    )
    assert (
        receipt["stage_bytes"] < 16 * 1024**2 and (stage / "actual.log").stat().st_size < 256 * 1024
    )
    print(json.dumps(receipt))
    return 0 if receipt["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
