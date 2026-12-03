"""One #167 host admission/CLI case and one reserved stdlib result reader."""

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from time import monotonic
import xml.etree.ElementTree as ET
from typing import Any

stage = Path(__file__).resolve().parent
root = stage.parents[2]
sys.path.insert(0, str(root))
from src.shared.process_memory import ProcessRssSampler


def require_prerequisites():
    # Reuse166's finite software source binding, not a new inventory framework.
    pins = json.loads(
        (
            root / "artifacts/runs/clm-linear-context-workflow-20261025/source-and-storage.json"
        ).read_text()
    )
    for row in pins["source"]:
        assert hashlib.sha256((root / row["path"]).read_bytes()).hexdigest() == row["sha256"], row[
            "path"
        ]
    for name in ("windows-1", "linux-1"):
        evidence = json.loads((stage / (name + ".json")).read_text())
        assert evidence["status"] == 0
        suites = list(ET.parse(stage / (name + ".xml")).getroot().iter("testsuite"))
        assert sum(int(s.get("tests", "0")) for s in suites) >= 7
        assert all(
            int(s.get(k, "0")) == 0 for s in suites for k in ("failures", "errors", "skipped")
        )
    checks = json.loads((stage / "statics-final.json").read_text())["checks"]
    assert len(checks) == 4 and all(c["exit_code"] == 0 for c in checks)
    assert "SELF-REVIEW: GO" in (stage / "REVIEW.md").read_text()
    for name in ("actual.json", "case-work.json", "execution.json", "result-summary.json"):
        assert not (stage / name).exists(), "167 allowance already used: " + name


def read_result(code):
    """One bounded read of newly produced scalar reports, never model weights."""
    started = monotonic()
    sizes = {
        name: (stage / name).stat().st_size if (stage / name).exists() else 0
        for name in ("actual.json", "case-work.json")
    }
    assert sizes["actual.json"] <= 4 * 1024**2 and sizes["case-work.json"] <= 128 * 1024
    assert sum(sizes.values()) <= 8 * 1024**2
    values = {
        name: json.loads((stage / name).read_text()) if size else None
        for name, size in sizes.items()
    }
    actual, work = values["actual.json"], values["case-work.json"]
    summary: dict[str, Any] = dict(native_complete=False, case_exit_code=code, input_bytes=sizes)
    if actual is not None:
        rows = actual.get("episodes", [])
        training = actual.get("training", [])
        summary.update(
            actual_complete=actual.get("complete"),
            error=actual.get("error"),
            training=training,
            observed_episodes=[
                {k: row[k] for k in ("phase", "policy_version", "concept", "scenario")}
                | dict(
                    success=row["episode"]["success"],
                    complete=row["episode"]["complete"],
                    stopped_reason=row["episode"]["stopped_reason"],
                    steps=len(row["episode"]["steps"]),
                    stale_recovery=row["episode"]["error_recovery_demonstrated"],
                )
                for row in rows
            ],
            encoder_work=actual.get("encoder_work"),
            learner_work=actual.get("learner_work"),
            budget=actual.get("budget"),
            elapsed_seconds=actual.get("elapsed_seconds"),
            sampled_process_rss=actual.get("sampled_process_rss"),
        )
    if work is not None:
        summary.update(observer=work)
    if (
        code == 0
        and actual is not None
        and work is not None
        and actual.get("complete") is True
        and work.get("complete") is True
    ):
        expected_tasks = (
            ("v1", "invoice"),
            ("v1", "password"),
            ("v2", "invoice"),
            ("v2", "parcel"),
        )
        expected = [
            (phase, v, c, "ordinary")
            for phase in ("after_A", "after_B", "after_return")
            for v, c in expected_tasks
        ]
        expected += [
            ("after_return", "v1", "password", "stale_once"),
            ("after_return", "v2", "parcel", "revoke_commit"),
        ]
        assert [
            (r["phase"], r["policy_version"], r["concept"], r["scenario"]) for r in rows
        ] == expected
        assert all(
            r["episode"]["complete"] is True
            and not r["episode"]["unreturned_prediction_work_unknown"]
            and not r["episode"]["unvalidated_return_work_unknown"]
            for r in rows
        )
        assert actual["budget"] == dict(updates_completed=3, max_training_updates=3, logical_tick=5)
        assert len(training) == work["counts"]["fits"] == work["counts"]["fit_returns"] == 3
        assert work["counts"]["fit_rows"] == 36 and work["counts"]["loads"] == 1
        assert (
            work["wrappers_restored"]
            and not work["quota_stopped"]
            and not work["unreturned_work_unknown"]
        )
        assert actual["pending_episode"] is actual["pending_update"] is None
        for i, row in enumerate(training):
            r = row["receipt"]
            assert r["observed_at"] == 2 * i and r["arrived_at"] == r["applied_at"] == 2 * i + 1
            assert row["repeated_rows"] == (12 if i == 2 else 0)
            assert math.isfinite(r["diagnostic"]["value"])
        results = {
            phase: [
                r["episode"]["success"]
                for r in rows
                if r["phase"] == phase and r["scenario"] == "ordinary"
            ]
            for phase in ("after_A", "after_B", "after_return")
        }
        a, b, returned = results.values()
        recovery = any(a[i] and not b[i] and returned[i] for i in range(2))
        assert actual["summary"]["ordinary_successes"] == results
        assert actual["summary"]["learning_recovery_demonstrated"] == recovery
        summary.update(
            native_complete=True,
            ordinary_successes=results,
            new_v2_success_gain=sum(b[2:]) - sum(a[2:]),
            old_v1_success_change=sum(b[:2]) - sum(a[:2]),
            learning_recovery_demonstrated=recovery,
            interpretation="known TRAIN/development tasks; no fresh-task generalization, matched compute, CPC or release claim",
        )
    summary["reader_seconds"] = monotonic() - started
    assert summary["reader_seconds"] < 5
    with (stage / "result-summary.json").open("x", encoding="utf8") as out:
        json.dump(summary, out, indent=2, allow_nan=False)
    return summary["native_complete"]


def main():
    require_prerequisites()
    receipt: dict[str, Any] = dict(
        complete=False, scientific_attempt_spent=True, reader_spent=False
    )
    with (stage / "execution.json").open("x") as out:
        json.dump(receipt, out)
    started = monotonic()

    def persist():
        receipt["seconds"] = monotonic() - started
        (stage / "execution.json").write_text(json.dumps(receipt, indent=2) + "\n")

    runtime = "/home/avery/.cache/circadian/open-jev-native-smoke-20261022/env/bin/python"
    probe = """import json,os,pathlib
d=dict(l.split(':',1) for l in pathlib.Path('/proc/meminfo').read_text().splitlines())
others=[]
for p in pathlib.Path('/proc').iterdir():
 if not p.name.isdigit() or int(p.name)==os.getpid():continue
 try:
  if 'python' not in (p/'exe').resolve().name.lower():continue
  row=[l for l in (p/'status').read_text().splitlines() if l.startswith('VmRSS:')]
  others.append(dict(pid=int(p.name),rss_bytes=int(row[0].split()[1])*1024 if row else 0))
 except (OSError,ValueError):pass
print(json.dumps(dict(available_bytes=int(d['MemAvailable'].split()[0])*1024,other_python=others)))
"""
    with ProcessRssSampler(interval_seconds=0.05) as memory:
        try:
            windows = subprocess.check_output(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory",
                ],
                timeout=15,
            )
            linux = json.loads(
                subprocess.check_output(
                    ["wsl", "-d", "Ubuntu", "--", runtime, "-B", "-c", probe], timeout=15
                )
            )
            receipt["admission"] = dict(
                windows_available_bytes=int(windows.strip()) * 1024, linux=linux
            )
            persist()
            assert receipt["admission"]["windows_available_bytes"] >= 24 * 1024**3, (
                "Windows24GiB admission failed"
            )
            assert linux["available_bytes"] >= 24 * 1024**3, "Linux24GiB admission failed"
            assert not any(p["rss_bytes"] > 256 * 1024**2 for p in linux["other_python"]), (
                "other Linux Python exceeds256MiB"
            )
            cache = "/mnt/c/Users/Avery/.cache/circadian/clm-frozen-encoder-20261022"
            child_seconds = max(1, int(min(560, 580 - (monotonic() - started))))
            command = [
                "wsl",
                "-d",
                "Ubuntu",
                "--",
                "env",
                "PYTHONPATH=/mnt/c/Users/Avery/Documents/ChatGPT/Circadian",
                "PYTHONDONTWRITEBYTECODE=1",
                "OMP_NUM_THREADS=1",
                "MKL_NUM_THREADS=1",
                "OPENBLAS_NUM_THREADS=1",
                "NUMEXPR_NUM_THREADS=1",
                "HF_HUB_OFFLINE=1",
                "TRANSFORMERS_OFFLINE=1",
                "TOKENIZERS_PARALLELISM=false",
                "HF_HUB_DISABLE_PROGRESS_BARS=1",
                "CUDA_VISIBLE_DEVICES=",
                "timeout",
                "--signal=TERM",
                "--kill-after=5s",
                f"{child_seconds}s",
                runtime,
                "-B",
                "artifacts/runs/clm-linear-context-native-20261025/case.py",
                cache + "/encoder",
                cache + "/CLM_v0.1-8B.pt",
            ]
            receipt["command"] = command
            persist()
            with (stage / "actual.log").open("xb") as log:
                result = subprocess.run(
                    command,
                    cwd=root,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=child_seconds + 12,
                )
            receipt["returncode"] = result.returncode
            receipt["reader_spent"] = True
            persist()
            receipt["complete"] = read_result(result.returncode)
        except Exception as error:
            receipt["error"] = f"{type(error).__name__}: {error}"[:512]
        finally:
            receipt["stage_bytes"] = sum(p.stat().st_size for p in stage.iterdir() if p.is_file())
            receipt["parent_peak_rss_bytes"] = memory.peak_bytes
            persist()
    assert monotonic() - started < 600
    assert memory.peak_bytes is not None and memory.peak_bytes < 256 * 1024**2
    assert receipt["stage_bytes"] < 16 * 1024**2
    if (stage / "actual.log").exists():
        assert (stage / "actual.log").stat().st_size < 1024**2
    print(json.dumps(receipt))
    return 0 if receipt["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
