"""One saved-only fixed endpoint readout; no model, game or control refit."""

import ctypes
import gzip
import json
from pathlib import Path
import time
from typing import Any

from case_checks import CONTEXTS, require_saved, validate_case

stage = Path(__file__).resolve().parent
(stage / "analysis.attempted").open("x").close()
started = time.monotonic()
work = json.loads((stage / "work.json").read_bytes())
result: dict[str, Any] = dict(
    complete=False,
    error=work["error"],
    source_curves=[],
    probe_curves=[],
    games=[],
    qualification="fixed known-task endpoint competence only; no native before/acquisition/recovery/reliability/generalization/efficiency/CPC/release claim",
)
if (stage / "captured.json.gz").exists():
    r = json.loads(gzip.decompress((stage / "captured.json.gz").read_bytes()))
    if work["exit"] == 0 and work["qualified"] and work["budget_ok"]:
        require_saved(stage, work["saved_evidence_pins"])
        validate_case(
            r, work["counts"], work["returned"], work["information"], work["closed_owners"]
        )
        result["complete"] = True
    t = r.get("training") or {}
    for point in t.get("endpoints", []):
        scores = {}
        for c in CONTEXTS:
            pair = [point["scores"].get(f"minigrid-source-{c}-{q}") for q in ("blue", "red")]
            if all(s is not None for s in pair):
                scores[c] = dict(
                    correct=sum(
                        sum(a == b for a, b in zip(s["actions"], s["expected"])) for s in pair
                    ),
                    ce=sum(s["ce"] for s in pair) / 2,
                )
        result["source_curves"].append(
            dict(updates=point["updates"], rows=point["state"]["training_examples"], scores=scores)
        )
    p = r.get("private_probe") or {}
    old = {row["updates"]: row for row in p.get("old_task_readouts", [])}
    for point in (p.get("probe") or {}).get("checkpoints", []):
        row = dict(
            updates=point["updates"],
            F=dict(
                correct=sum(
                    sum(d["correct"] for d in point["decision_diagnostics"][c]["decisions"])
                    for c in ("F-blue", "F-red")
                ),
                ce=sum(point["scores"][c]["ce"] for c in ("F-blue", "F-red")) / 2,
            ),
            old={},
        )
        for c in CONTEXTS:
            previous = old.get(point["updates"], {}).get("contexts", {})
            pair = [previous.get(f"minigrid-source-{c}-{q}") for q in ("blue", "red")]
            if all(s is not None for s in pair):
                row["old"][c] = dict(
                    correct=sum(s["correct"] for s in pair), ce=sum(s["ce"] for s in pair) / 2
                )
        result["probe_curves"].append(row)
    for phase in r.get("games") or []:
        for row in phase.get("episodes", []):
            e = row.get("environment") or {}
            result["games"].append(
                dict(
                    context=row.get("context"),
                    cue=row.get("cue"),
                    role=row.get("source_role"),
                    status=row.get("status"),
                    success=row.get("success"),
                    reward=row.get("return"),
                    steps=e.get("environment_steps"),
                    terminated=e.get("terminated"),
                    truncated=e.get("truncated"),
                    closed=e.get("closed"),
                )
            )
    result["source_budget"], result["probe_budget"], result["readout_budget"] = (
        t.get("budget"),
        p.get("budget"),
        r.get("readout_budget"),
    )
    result["source_catalogue"] = t.get("catalogue")
    result["probe_input_array_bytes"] = p.get("retained_input_array_bytes")
result["seconds"] = time.monotonic() - started
from ctypes import wintypes


class Memory(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
        (n, ctypes.c_size_t) for n in ("peak", "working", "a", "b", "c", "d", "e", "f")
    ]


memory = Memory()
memory.cb = ctypes.sizeof(memory)
kernel = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
kernel.GetCurrentProcess.restype = wintypes.HANDLE
query = getattr(ctypes, "WinDLL")("psapi", use_last_error=True).GetProcessMemoryInfo
query.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD)
assert query(kernel.GetCurrentProcess(), ctypes.byref(memory), ctypes.sizeof(memory))
result["peak_bytes"] = int(memory.peak)
result["seconds"] = time.monotonic() - started
assert result["seconds"] <= 30 and result["peak_bytes"] <= 128 * 1024**2
(stage / "analysis.json").open("x").write(json.dumps(result, indent=2))
print(
    json.dumps(
        {
            k: v
            for k, v in result.items()
            if k not in ("source_budget", "probe_budget", "readout_budget", "source_catalogue")
        }
    )
)
