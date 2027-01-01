"""Prepare ordered development-role pairs from a plan and two injected providers.

The source and role are opaque to this layer. The caller validates the fixed
manifest, supplies the original splitter and owns all later release decisions.
"""

from typing import Callable, Protocol, TypeVar

_Source = TypeVar("_Source")
_Role = TypeVar("_Role")
_SourceIn = TypeVar("_SourceIn", contravariant=True)
_RoleOut = TypeVar("_RoleOut", covariant=True)


class PhaseSplitPlan(Protocol):
    """Read only the four shared split settings, in the declared seed order."""

    @property
    def seeds(self) -> tuple[int, ...]: ...

    @property
    def inner_guard_fraction(self) -> float: ...

    @property
    def outer_selection_fraction(self) -> float: ...

    @property
    def final_count(self) -> int: ...


class DevelopmentSplit(Protocol[_SourceIn, _RoleOut]):
    """Partition one arrived handle and return its unreleased role object."""

    def __call__(
        self,
        source: _SourceIn,
        /,
        *,
        phase: str,
        seed: int,
        split_seed: int,
        inner_guard_fraction: float,
        outer_selection_fraction: float,
        expected_final_count: int,
    ) -> _RoleOut: ...


def prepare_phase_pairs(
    plan: PhaseSplitPlan,
    source_factory: Callable[[int, str], _Source],
    splitter: DevelopmentSplit[_Source, _Role],
) -> dict[int, dict[str, _Role]]:
    """Request A then B for each seed. Propagate the first provider error."""
    pairs: dict[int, dict[str, _Role]] = {}
    for seed in plan.seeds:
        pairs[seed] = {}
        for phase in ("a", "b"):
            # Why: split each arrival immediately so refusal prevents later requests.
            source = source_factory(seed, phase)
            pairs[seed][phase] = splitter(
                source,
                phase=phase,
                seed=seed,
                split_seed=seed * 10 + (1 if phase == "a" else 2),
                inner_guard_fraction=plan.inner_guard_fraction,
                outer_selection_fraction=plan.outer_selection_fraction,
                expected_final_count=plan.final_count,
            )
    return pairs
