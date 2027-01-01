"""Fixed binary shift schedules and separate TRAIN / clean outcome factories.

The feature magnitudes allocate distinct rows to every stream and endpoint.
No model, controller, old study payload or random generator is accessed here.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np

from src.app.coupled_attribution import AttributionBatch


@dataclass(frozen=True)
class Scenario:
    name: str
    slot: int
    new_counts: tuple[int, ...]
    flips: tuple[int, ...]


FIT = (Scenario("clean", 0, (0,), (0,)), Scenario("mistakes", 1, (8,), (0,)))
TRAIN = Scenario("train", 2, (4,) * 16, (0,) * 16)
VALIDATION = Scenario("validation", 3, (2, 4, 6, 4) * 4, (0, 0, 0, 1) * 4)


def _cell(slot: int, returns: int, gradual: bool, flips: int) -> Scenario:
    # Smooth each boundary symmetrically to preserve the total task mixture.
    blocks = "AAAABBBBBBBBAAAA" if returns == 1 else "AABBBBAAAABBBBAA"
    counts = [8 if task == "B" else 0 for task in blocks]
    if gradual:
        for i in range(1, len(blocks)):
            if blocks[i] != blocks[i - 1]:
                counts[i - 1 : i + 1] = [2, 6] if blocks[i] == "B" else [6, 2]
    rate = "gradual" if gradual else "abrupt"
    return Scenario(f"return{returns}-{rate}-flip{flips}", slot, tuple(counts), (flips,) * 16)


CELLS = tuple(
    _cell(i, *settings)
    for i, settings in enumerate(product((1, 2), (False, True), (1, 2)), start=4)
)


def _examples(slot: int, offset: int, old: int, new: int) -> tuple[np.ndarray, np.ndarray]:
    # Why a permutation: disjoint row identities without giving later groups
    # systematically larger coordinates. 947 is odd and 12 * 160 < 2048.
    i = np.arange(old + new)
    rank = (947 * (160 * slot + offset + i) + 271) % 2048
    signal = (2 * (i % 2) - 1) * (0.55 + 0.4 * rank / 2048)
    nuisance = (2 * ((i // 2 + offset // 8) % 2) - 1) * 0.2
    features = np.column_stack((signal, nuisance))
    features[old:] = features[old:, ::-1].copy()
    return features, (i % 2).astype(np.float64)[:, None]


def packets(case: Scenario) -> tuple[AttributionBatch, ...]:
    batches = []
    noisy_packet = 0
    for i, (new, flips) in enumerate(zip(case.new_counts, case.flips, strict=True)):
        x, y = _examples(case.slot, 8 * i, 8 - new, new)
        for j in range(flips):
            index = (3 * (noisy_packet + j)) % 8
            y[index] = 1 - y[index]
        noisy_packet += int(flips > 0)
        ids = tuple(f"{case.name}-train-{i}-{k}" for k in range(8))
        batches.append(AttributionBatch("train", case.name, ids, x, y))
    return tuple(batches)


def endpoints(case: Scenario) -> tuple[np.ndarray, np.ndarray]:
    """Clean A then B labels. The caller owns the readout boundary."""
    return _examples(case.slot, 128, 16, 16)
