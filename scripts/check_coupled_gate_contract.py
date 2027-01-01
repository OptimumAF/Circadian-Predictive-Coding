"""Check the fixed #685 gate comparison using integer work and symbolic batch labels.

Read reviewed sources and declared configuration only. A successful fixture
describes that plan and cannot attest a historical execution.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from scripts import run_coupled_dense_work as pilot
from scripts.check_coupled_work_feasibility import fixed_work

# Bind this manual source review to the runner after #762 and its three core
# files. Reconcile changes before updating these pins. Never rewrite #685.
REVIEW = "47221127a93f6711e38182b03510eeea07fa2034"
SOURCE = {
    "scripts/run_coupled_dense_work.py": "1d4e8c88d837c7a0323f4d5b7e3c905661e14db2b3ea6c68e1eabaeb616531ad",
    "src/core/coupled_circadian_predictive_coding.py": "f7ea97ed5f29591e362623dfe82c652ae47f33fb993a9078d6afd8b859030dea",
    "src/core/coupled_predictive_coding.py": "ed930283b39bbb4b97e5d410d41d01c5d60d9e09bf5a0d5d0c8adfb40f912c11",
    "src/core/coupled_energy.py": "83a30d52cdf6fe086fc6b1da6f499cc19cba07ca70e5b0573e2eef18da23e97d",
}
ARMS = ("neutral_cpc", "gated_cpc")
SEEDS = (101, 103, 107)
CONTEXTS = "AAAAAABBBBBBAAAAAA"


def check_sources(root: Path) -> None:
    """Refuse drift in the reviewed checkout, including a shortcut around chemistry."""
    for name, expected in SOURCE.items():
        content = (root / name).read_text(encoding="utf-8")
        if sha256(content.encode()).hexdigest() != expected:
            raise ValueError(f"gate comparison requires source review of {name}")


@dataclass(frozen=True)
class Wake:
    """Tokens stand for ordered batches including targets. No sample values are used."""

    context: str
    batch_token: str
    role: str = "train"
    policy: str = "fixed"
    latent_steps: int = 4
    committed: bool = True
    chemistry_updates: int = 1
    gate_applications: int = 1


@dataclass(frozen=True)
class Arm:
    seed: int
    method: str
    initial_token: str
    owner: str
    updates: tuple[Wake, ...]


def symbolic_arms() -> tuple[Arm, ...]:
    """Project the actual two schedules onto ordered identifiers, without building data."""
    result = []
    for seed in pilot.SEEDS:
        for method in ARMS:
            repeats = pilot.schedule(method)
            updates = tuple(
                Wake(context, f"batch-{i}", latent_steps=pilot.INFERENCE)
                for i, context in enumerate(CONTEXTS)
                for _ in range(repeats[i % pilot.PHASE])
            )
            result.append(Arm(seed, method, f"initial-{seed}", f"{seed}-{method}", updates))
    return tuple(result)


def check_pairing(arms: tuple[Arm, ...]) -> None:
    """Require the fixed successful sequence, including a fresh owner per arm and seed."""
    expected = [(seed, method) for seed in SEEDS for method in ARMS]
    if [(a.seed, a.method) for a in arms] != expected:
        raise ValueError("missing, duplicated or reordered seed/arm")
    if any(type(a.owner) is not str or not a.owner for a in arms):
        raise ValueError("expected nonempty owner tokens")
    if len({a.owner for a in arms}) != len(arms):
        raise ValueError("owners must be distinct")
    for index in range(0, len(arms), 2):
        neutral, active = arms[index : index + 2]
        if (
            neutral.initial_token != f"initial-{neutral.seed}"
            or neutral.initial_token != active.initial_token
        ):
            raise ValueError("initial parameter tokens differ")
    expected_wakes = tuple(Wake(context, f"batch-{i}") for i, context in enumerate(CONTEXTS))
    for arm in arms:
        # A count of one and a successful commit have different meanings even
        # though Python normally considers True and 1 equal.
        if arm.updates != expected_wakes or any(
            wake.committed is not True
            or type(wake.latent_steps) is not int
            or type(wake.chemistry_updates) is not int
            or type(wake.gate_applications) is not int
            for wake in arm.updates
        ):
            raise ValueError(f"unexpected batch, inference or wake work for {arm.method}")


def audit() -> dict[str, object]:
    check_sources(Path(__file__).resolve().parents[1])
    if pilot.ARMS != ("bp", "bp_work", "pc", *ARMS):
        raise ValueError("expected all five historical arms")
    # describe() touches configuration and integer ledgers only.
    info = pilot.describe()
    if (
        info["study"] != "P2.6a-685"
        or info["topology"] != (2, 12, 8, 1)
        or info["precisions"] != (1.0, 1.0)
        or (info["learning_rate"], info["inference_rate"], info["inference_steps"])
        != (0.03, 0.2, 4)
        or pilot.BATCH != 8
        or pilot.PHASE != 6
    ):
        raise ValueError("training configuration differs from the fixed gate comparison")
    common = dict(chemical_decay=0.995, chemical_buildup_rate=0.02, plasticity_sensitivity=0.7)
    if info["neutral"] != dict(common, min_plasticity=1.0) or info["gated"] != dict(
        common, min_plasticity=0.2
    ):
        raise ValueError("only the declared gate floor may differ")
    check_pairing(symbolic_arms())
    per_row = fixed_work(info["topology"], info["inference_steps"]).coupled_per_row
    for arm in ARMS:
        for phase in range(1, 4):
            updates = phase * pilot.PHASE
            rows = updates * pilot.BATCH
            ledger = pilot.work(arm, updates)
            expected = dict(
                updates=updates,
                rows=rows,
                evaluations=6 * updates,
                latent_steps=4 * updates,
                dense_macs=rows * per_row,
            )
            if expected != ledger:
                raise ValueError(f"{arm} phase {phase} work differs")
    first, last = pilot.HIDDEN
    wakes = len(CONTEXTS)
    return dict(
        scope="Source and symbolic schedule only. No historical execution attestation.",
        reviewed_revision=REVIEW,
        pair=ARMS,
        seeds=len(SEEDS),
        per_owner=dict(
            trainable_scalars=(2 + 1) * first + (first + 1) * last + last + 1,
            wake_vector_scalars=2 * last,
            wake_counters=1,
        ),
        per_arm_per_seed=dict(
            updates=wakes,
            row_uses=wakes * pilot.BATCH,
            dense_macs=wakes * pilot.BATCH * per_row,
            activity_inputs=wakes * pilot.BATCH * last,
            chemistry_lanes=wakes * last,
            exp_and_clip_lanes=wakes * last,
            gated_gradient_entries=wakes * (first + 2) * last,
        ),
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
