"""Matched gate replays and offline sensitivity to the uncollected key (#666)."""

from hashlib import sha256

from scripts.run_minigrid_key_balance import Row
from src.adapters.minigrid_exit_gate import CycledRecall, Frames, GatedRecall, cycle_keys
from src.adapters.minigrid_return_gru import Episode
from src.shared.torch_runtime import require_torch

HEADS = {"learned": GatedRecall, "cycled": CycledRecall}
MODES = {"learned": ("intact",), "cycled": ("intact", "early", "swapped", "forget")}
# Full #663 learned-policy digests, alternating then repeated, seed order.
CONTROL = "e4f199b12fd53585a4b5086b02bb221d5b38aebe1c9d674712c256a8255e9951"


def verify_control(report: Row) -> None:
    """Bind the comparison to the previous learned policy before opening a probe."""
    hashes = "".join(
        report["fits"][f"{split}_learned"][seed]["weights"]
        for split in report["protocol"]["partitions"]
        for seed in report["protocol"]["seeds"]["model"]
    )
    digest = sha256(hashes.encode("ascii")).hexdigest()
    report["control_digest"] = digest
    if digest != CONTROL:
        raise ValueError("learned control differs from #663")


def audit_keys(trace: Episode, row: Row, model: GatedRecall) -> None:
    """Score the first view of the final straight in narrow replays after close.

    Both narrow families have two forward actions before the decision. Hold
    every other feature fixed, including the previous local scene. These are
    feature perturbations, not extra simulator observations or policy calls.
    """
    if not row["closed"]:
        raise ValueError("key diagnostics require a closed episode")
    if not row["reached"]:
        return
    index = len(row["headings"]) - 3
    if not 1 <= index < len(trace):
        raise ValueError("missing narrow approach")
    frames = Frames()
    frames(trace[index - 1][0])
    features = frames(trace[index][0])
    torch = require_torch()
    with torch.no_grad():
        x = torch.tensor([features], device="cpu", dtype=torch.float32)
        scores = []
        for shift in range(3):
            logits = model.gate(cycle_keys(x, shift)[0])
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite key diagnostic")
            scores.append(logits.flatten().tolist())
    row["key_audit"] = dict(frame=index, keys=features[0][14:17], scores=scores)
