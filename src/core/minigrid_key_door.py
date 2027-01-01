"""Declared MiniGrid layouts and a public-observation-only demonstration teacher.

Inputs are explicit bounded layouts or full normalized148-coordinate observations.
Outputs are validated configurations or one native action. No environment object,
private target, learner, RNG, role release, orchestration or IO belongs here.
"""

from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

MISSION = "remember the cue, take its key, unlock the neutral door and reach the goal"


class _Spacing(NamedTuple):
    start_row: int
    branch_row: int
    swap_keys: bool
    wall_color: str
    role: str
    narrow: bool = False
    exit_column: int = 3
    geometry: str = "open"
    exit_row: int = 1
    rotation: int = 0
    switch_side: int = 0
    corner_row: int = 3
    lateral_steps: int = 0
    return_cost: int = 0
    decoy_side: int = 0
    crossing_decoy: bool = False


# Keep the native corridor and its data role tied to the same fixed declaration.
_SPACING_ROOMS = MappingProxyType(
    {
        "short_train": _Spacing(6, 4, False, "grey", "train"),
        "long_train": _Spacing(6, 2, False, "grey", "train"),
        "middle_probe": _Spacing(6, 3, True, "yellow", "probe_test"),
        "far_probe": _Spacing(7, 2, False, "yellow", "probe_test"),
        "far_swapped_probe": _Spacing(7, 2, True, "yellow", "probe_test"),
    }
)
_COLOR_PROBES = MappingProxyType(
    {
        "six_probe": _Spacing(8, 2, False, "yellow", "probe_test"),
        "six_swapped_probe": _Spacing(8, 2, True, "yellow", "probe_test"),
    }
)
# Each condition has both key orders. Keep the earlier probe sets unchanged.
_TRANSFER_PROBES = MappingProxyType(
    {
        f"{name}{'_swapped' if swapped else ''}_probe": _Spacing(
            delay + branch, branch, swapped, "yellow", "probe_test", narrow, exit_column
        )
        for name, delay, branch, narrow, exit_column in (
            ("seven", 7, 2, False, 3),
            ("nine", 9, 2, False, 3),
            ("alcove_five", 5, 5, True, 3),
            ("alcove_seven", 7, 5, True, 3),
            ("center_exit", 5, 3, False, 3),
            ("left_exit", 5, 3, False, 2),
            ("right_exit", 5, 3, False, 4),
        )
        for swapped in (False, True)
    }
)


def _exit_rooms(
    role: str, wall_color: str, approaches: tuple[tuple[int, int, int], ...]
) -> dict[str, _Spacing]:
    """Declare both exit directions and key orders for each fixed geometry."""
    return {
        f"exit_{delay}_{branch}_{offset}_{side}{'_swap' if swapped else ''}_{role}": _Spacing(
            delay + branch, branch, swapped, wall_color, role, exit_column=3 + direction * offset
        )
        for delay, branch, offset in approaches
        for side, direction in (("left", -1), ("right", 1))
        for swapped in (False, True)
    }


_EXIT_TRAIN = MappingProxyType(_exit_rooms("train", "grey", ((2, 3, 1), (4, 4, 1))))
_EXIT_PROBES = MappingProxyType(
    _exit_rooms("probe_test", "yellow", ((6, 3, 1), (3, 3, 2), (5, 3, 2)))
)


def _geometry_rooms(
    geometry: str, role: str, approach: int, branch: int, offset: int
) -> dict[str, _Spacing]:
    """Pair identical wall shapes with both exit directions and key orders."""
    return {
        f"{geometry}_{side}{'_swap' if swapped else ''}_{role}": _Spacing(
            approach + branch,
            branch,
            swapped,
            "grey" if role == "train" else "yellow",
            role,
            exit_column=3 + direction * offset,
            geometry=geometry,
        )
        for side, direction in (("left", -1), ("right", 1))
        for swapped in (False, True)
    }


_GEOMETRY_TRAIN = MappingProxyType(_geometry_rooms("cap", "train", 3, 4, 1))
_GEOMETRY_PROBES = MappingProxyType(
    {
        **_geometry_rooms("tee", "probe_test", 4, 3, 1),
        **_geometry_rooms("flare", "probe_test", 3, 5, 2),
        **_geometry_rooms("wing", "probe_test", 5, 4, 1),
    }
)


def _bend_rooms(geometry: str, role: str, start: int, branch: int) -> dict[str, _Spacing]:
    """Vary the locked door independently of the elbow, key order and approach."""
    return {
        f"{geometry}_{side}_{row}{'_swap' if swapped else ''}": _Spacing(
            start,
            branch,
            swapped,
            "grey" if role == "train" else "yellow",
            role,
            exit_column=column,
            geometry=geometry,
            exit_row=row,
        )
        for side, column in (("left", 1), ("right", 7))
        for row in (2, 4)
        for swapped in (False, True)
    }


_BEND_TRAIN = MappingProxyType(_bend_rooms("bend_train", "train", 6, 5))
_BEND_PROBES = MappingProxyType(
    {
        **_bend_rooms("bend_long", "probe_test", 7, 5),
        **_bend_rooms("bend_deep", "probe_test", 7, 6),
    }
)


def _switch_rooms(geometry: str, role: str, start: int, branch: int) -> dict[str, _Spacing]:
    """Hold the two forced turns fixed while varying the door at the last junction."""
    return {
        f"{geometry}_{side}_{offset}{'_swap' if swapped else ''}": _Spacing(
            start,
            branch,
            swapped,
            "grey" if role == "train" else "yellow",
            role,
            exit_column=4 + direction * offset,
            geometry=geometry,
            switch_side=direction,
        )
        for side, direction in (("left", -1), ("right", 1))
        for offset in (2, 0)
        for swapped in (False, True)
    }


_SWITCH_TRAIN = MappingProxyType(_switch_rooms("switch_train", "train", 6, 5))
_SWITCH_PROBES = MappingProxyType(
    {
        **_switch_rooms("switch_long", "probe_test", 7, 5),
        **_switch_rooms("switch_deep", "probe_test", 7, 6),
    }
)


def _length_rooms() -> dict[str, _Spacing]:
    """Vary the approach, stem and northbound return independently of both exit options."""
    rooms: dict[str, _Spacing] = {}
    for family, make_rooms in (("bend", _bend_rooms), ("switch", _switch_rooms)):
        lengths: tuple[tuple[int, int, int], ...] = ((4, 2, 2), (10, 2, 2), (1, 4, 2), (10, 4, 2))
        if family == "switch":
            lengths += ((1, 2, 3), (1, 2, 4))
        for delay, stem, north in lengths:
            corner = 1 + north
            branch = corner + stem
            name = f"{family}_d{delay}_s{stem}"
            if family == "switch":
                name += f"_r{north}"
            group = make_rooms(name, "probe_test", branch + delay, branch)
            for context, room in group.items():
                rooms[context] = room._replace(corner_row=corner)
    return rooms


_LENGTH_PROBES = MappingProxyType(_length_rooms())


def _lateral_rooms(family: str, steps: int, delays: tuple[int, ...]) -> dict[str, _Spacing]:
    """Pair a wider crossing with both doors and key orders at each cue delay."""
    rooms: dict[str, _Spacing] = {}
    make_rooms = _switch_rooms if family == "switch" else _bend_rooms
    for delay in delays:
        name = f"{family}_w{steps}_d{delay}"
        group = make_rooms(name, "probe_test", 5 + delay, 5)
        for context, room in group.items():
            side = room.switch_side or (-1 if room.exit_column < 4 else 1)
            # The return lane ends between the two switchback exits.
            offset = steps - 1 if room.switch_side and room.exit_column == 4 else steps + 1
            rooms[context] = room._replace(exit_column=7 + side * offset, lateral_steps=steps)
    return rooms


_LATERAL_PROBES = MappingProxyType(
    {
        **_lateral_rooms("bend", 3, (1, 6)),
        **_lateral_rooms("bend", 5, (1, 6)),
        **_lateral_rooms("switch", 2, (1, 6)),
        **_lateral_rooms("switch", 5, (1, 6)),
    }
)
_EARLY_PROBES = MappingProxyType(_lateral_rooms("switch", 2, (2, 3, 4, 5)))


def _delay_rooms(dimensions: tuple[tuple[int, int, int], ...]) -> dict[str, _Spacing]:
    """Pair mirrored exits and key orders for each return length, cue delay and tile cost."""
    rooms: dict[str, _Spacing] = {}
    for north, delay, cost in dimensions:
        corner = 1 + north
        branch = corner + 2
        name = f"switch_r{north}_d{delay}_f{cost}"
        group = _switch_rooms(name, "probe_test", branch + delay, branch)
        for context, room in group.items():
            rooms[context] = room._replace(corner_row=corner, return_cost=cost)
    return rooms


# Keep the previous immediate and delayed camera conditions in their original order.
_DELAY_PROBES = MappingProxyType(
    _delay_rooms(
        tuple(
            (north, delay, cost)
            for north in (6, 8)
            for delay in (1, 3)
            for cost in ((0, 1, 4, 6) if north == 6 else (0,))
        )
    )
)
# The seven-cell camera first sees the door after one, four or six forward moves.
_FORWARD_PROBES = MappingProxyType(_delay_rooms(((7, 2, 0), (7, 2, 6), (10, 4, 0), (12, 2, 0))))


def _combined_rooms() -> dict[str, _Spacing]:
    """Cross each long return and cue delay with the same three pre-key walls."""
    rooms: dict[str, _Spacing] = {}
    for north in (7, 9):
        corner = 1 + north
        branch = corner + 2
        for delay in (3, 4):
            for decoy, suffix in ((0, "n"), (-1, "l"), (1, "r")):
                name = f"switch_c{north}_d{delay}_{suffix}"
                group = _switch_rooms(name, "probe_test", branch + delay, branch)
                for context, room in group.items():
                    # Place the two exits on either side of the two-step crossing's end.
                    offset = 1 if room.exit_column == 4 else 3
                    rooms[context] = room._replace(
                        exit_column=7 + room.switch_side * offset,
                        corner_row=corner,
                        lateral_steps=2,
                        decoy_side=decoy,
                    )
    return rooms


_COMBINED_PROBES = MappingProxyType(_combined_rooms())


def _wide_switch_rooms(name: str, north: int, width: int, delay: int) -> dict[str, _Spacing]:
    """Keep the crossing out of the key-facing camera and center both final exits on its end."""
    corner = north + 1
    branch = corner + 4
    group = _switch_rooms(name, "probe_test", branch + delay, branch)
    for context, room in group.items():
        offset = width - 1 if room.exit_column == 4 else width + 1
        group[context] = room._replace(
            exit_column=7 + room.switch_side * offset,
            corner_row=corner,
            lateral_steps=width,
        )
    return group


def _post_pickup_rooms() -> dict[str, _Spacing]:
    """Pair lateral decoys with a wall at the same position in each switchback."""
    rooms: dict[str, _Spacing] = {}
    for north, width in ((7, 4), (7, 5), (8, 4)):
        for suffix in ("n", "d"):
            name = f"switch_p{north}_w{width}_{suffix}"
            group = _wide_switch_rooms(name, north, width, 1)
            for context, room in group.items():
                rooms[context] = room._replace(decoy_side=room.switch_side if suffix == "d" else 0)
    return rooms


_POST_PICKUP_PROBES = MappingProxyType(_post_pickup_rooms())


def _two_decoy_rooms() -> dict[str, _Spacing]:
    """Cross three pre-key conditions with a wall or lock at the far end of the crossing."""
    rooms: dict[str, _Spacing] = {}
    for side, early in ((0, "n"), (-1, "l"), (1, "r")):
        for late in ("n", "d"):
            group = _wide_switch_rooms(f"switch_t_{early}_{late}", 7, 4, 2)
            for context, room in group.items():
                rooms[context] = room._replace(decoy_side=side, crossing_decoy=late == "d")
    return rooms


_TWO_DECOY_PROBES = MappingProxyType(_two_decoy_rooms())

# A context names one immutable physical orientation. Only square probe rooms rotate.
_ORIENTED_PROBES = MappingProxyType(
    {
        f"{name}_r{turn}": room._replace(rotation=turn)
        for rooms in (_BEND_PROBES, _SWITCH_PROBES)
        for turn in (1, 2, 3)
        for name, room in rooms.items()
    }
)
_SPACING = MappingProxyType(
    {
        **_SPACING_ROOMS,
        **_COLOR_PROBES,
        **_TRANSFER_PROBES,
        **_EXIT_TRAIN,
        **_EXIT_PROBES,
        **_GEOMETRY_TRAIN,
        **_GEOMETRY_PROBES,
        **_BEND_TRAIN,
        **_BEND_PROBES,
        **_SWITCH_TRAIN,
        **_SWITCH_PROBES,
        **_ORIENTED_PROBES,
        **_LENGTH_PROBES,
        **_LATERAL_PROBES,
        **_EARLY_PROBES,
        **_DELAY_PROBES,
        **_FORWARD_PROBES,
        **_COMBINED_PROBES,
        **_POST_PICKUP_PROBES,
        **_TWO_DECOY_PROBES,
    }
)


@dataclass(frozen=True)
class MiniGridKeyDoorLayout:
    context: str
    rotation: int = 0
    branch_row: int = 3
    swap_keys: bool = False
    wall_color: str = "grey"

    def __post_init__(self) -> None:
        if type(self.context) is not str or self.context not in (
            "A",
            "B",
            "C_train",
            "G_train",
            "D",
            "E-blue",
            "E-red",
            "F-blue",
            "F-red",
            *_SPACING,
        ):
            raise ValueError(
                "context must be A, B, C_train, G_train, D, E-blue/E-red, F-blue/F-red "
                "or a predefined spacing context"
            )
        if type(self.rotation) is not int or not 0 <= self.rotation <= 3:
            raise ValueError("rotation must be a native integer in 0..3")
        spacing = _SPACING.get(self.context)
        branch_rows: tuple[int, ...]
        if spacing is not None:
            branch_rows = (spacing.branch_row,)
        elif self.context == "G_train":
            branch_rows = (5,)
        elif self.context in ("F-blue", "F-red"):
            branch_rows = (2,)
        else:
            branch_rows = (3, 4)
        if type(self.branch_row) is not int or self.branch_row not in branch_rows:
            if spacing is not None:
                raise ValueError(f"branch_row must be {spacing.branch_row} for {self.context}")
            raise ValueError("branch_row must be 5 for G_train, 2 for F probes, otherwise 3 or 4")
        if type(self.swap_keys) is not bool:
            raise ValueError("swap_keys must be a native bool")
        if type(self.wall_color) is not str or self.wall_color not in (
            "grey",
            "blue",
            "red",
            "yellow",
        ):
            raise ValueError("wall_color must be grey, blue, red or yellow")
        if spacing is not None and (
            self.rotation != spacing.rotation
            or self.swap_keys != spacing.swap_keys
            or self.wall_color != spacing.wall_color
        ):
            raise ValueError("spacing contexts require their fixed layout")
        if self.context in ("F-blue", "F-red") and (
            self.rotation != 0 or self.swap_keys is not False or self.wall_color != "grey"
        ):
            raise ValueError("F probes require the fixed unrotated, unswapped grey layout")
        if self.context == "G_train" and (
            self.rotation != 0 or self.swap_keys is not False or self.wall_color != "grey"
        ):
            raise ValueError("G_train requires the fixed unrotated, unswapped grey layout")

    @property
    def start_row(self) -> int:
        """Return the starting row in the unrotated room."""
        spacing = _SPACING.get(self.context)
        return spacing.start_row if spacing is not None else 5

    @property
    def narrow(self) -> bool:
        spacing = _SPACING.get(self.context)
        return spacing.narrow if spacing is not None else False

    @property
    def geometry(self) -> str:
        """Describe the wall footprint without adding a policy input or record field."""
        spacing = _SPACING.get(self.context)
        if spacing is None:
            return "open"
        return "alcove" if spacing.narrow else spacing.geometry

    @property
    def exit_column(self) -> int:
        spacing = _SPACING.get(self.context)
        return spacing.exit_column if spacing is not None else 3

    @property
    def exit_row(self) -> int:
        """Locate the neutral door in unrotated room coordinates."""
        spacing = _SPACING.get(self.context)
        return spacing.exit_row if spacing is not None else 1

    @property
    def switch_side(self) -> int:
        """Return the unrotated switchback side (-1 left, +1 right) or 0 elsewhere."""
        spacing = _SPACING.get(self.context)
        return spacing.switch_side if spacing is not None else 0

    @property
    def decoy_side(self) -> int:
        """First visible decoy side (-1 left, +1 right), or 0 for a wall."""
        spacing = _SPACING.get(self.context)
        return spacing.decoy_side if spacing is not None else 0

    @property
    def post_pickup_probe(self) -> bool:
        return self.context in _POST_PICKUP_PROBES

    @property
    def two_decoy_probe(self) -> bool:
        return self.context in _TWO_DECOY_PROBES

    @property
    def crossing_decoy_cell(self) -> tuple[int, int] | None:
        """Locate the optional second lock independently of the pre-key wall."""
        if self.two_decoy_probe and _SPACING[self.context].crossing_decoy:
            return self.center_column + self.lateral_steps * self.switch_side, self.corner_row + 1
        return None

    @property
    def decoy_cell(self) -> tuple[int, int] | None:
        if not self.decoy_side:
            return None
        if self.post_pickup_probe:
            # Four columns puts the lock outside the northbound 7x7 approach.
            return self.center_column + 4 * self.switch_side, self.corner_row + 1
        return self.center_column + self.decoy_side, self.branch_row + 1

    @property
    def corner_row(self) -> int:
        """Locate the first forced turn in unrotated bend and switchback rooms."""
        spacing = _SPACING.get(self.context)
        return spacing.corner_row if spacing is not None else 3

    @property
    def is_lateral_probe(self) -> bool:
        return self.context in _LATERAL_PROBES or self.context in _EARLY_PROBES

    @property
    def _uses_wide_grid(self) -> bool:
        # Combined probes share the crossing geometry but only allow the original camera.
        return (
            self.is_lateral_probe
            or self.context in _COMBINED_PROBES
            or self.post_pickup_probe
            or self.two_decoy_probe
        )

    @property
    def center_column(self) -> int:
        """Locate the start column before rotation."""
        if self._uses_wide_grid:
            return 7
        return 4 if self.geometry.startswith(("bend_", "switch_")) else 3

    @property
    def lateral_steps(self) -> int:
        """Count forward moves between the first corner and the next turn."""
        if self._uses_wide_grid:
            return _SPACING[self.context].lateral_steps
        if self.switch_side:
            return 1
        return 2 if self.geometry.startswith("bend_") else 0

    @property
    def return_cost(self) -> int:
        """Count attempts to enter the single return tile, or zero for a bare corridor."""
        spacing = _SPACING.get(self.context)
        return spacing.return_cost if spacing is not None else 0

    @property
    def action_limit(self) -> int:
        """Give each length probe exactly enough actions to complete its shortest route."""
        # Both paths require nine actions beyond their start row count, including
        # pickup, realignment, the three turns, opening the door and reaching the goal.
        if self.context in _DELAY_PROBES or self.context in _FORWARD_PROBES:
            # The ordinary forward move already costs one action.
            return self.start_row + 9 + max(self.return_cost - 1, 0)
        if self._uses_wide_grid:
            original = 1 if self.switch_side else 2
            return self.start_row + 9 + self.lateral_steps - original
        return self.start_row + 9 if self.context in _LENGTH_PROBES else 16

    @property
    def spacing_role(self) -> str | None:
        """Only the extended spacing contexts bind an exclusive role here."""
        spacing = _SPACING.get(self.context)
        return spacing.role if spacing is not None else None


def _spacing_layout(context: str) -> MiniGridKeyDoorLayout:
    spec = _SPACING[context]
    return MiniGridKeyDoorLayout(
        context,
        rotation=spec.rotation,
        branch_row=spec.branch_row,
        swap_keys=spec.swap_keys,
        wall_color=spec.wall_color,
    )


def predefined_spacing_layouts() -> tuple[MiniGridKeyDoorLayout, ...]:
    """Two matched TRAIN corridors followed by three development probe rooms."""
    return tuple(_spacing_layout(context) for context in _SPACING_ROOMS)


def predefined_color_probe_layouts() -> tuple[MiniGridKeyDoorLayout, ...]:
    """Pair both key orders at a six-move approach reserved for development probes."""
    return tuple(_spacing_layout(context) for context in _COLOR_PROBES)


def predefined_transfer_layouts() -> tuple[MiniGridKeyDoorLayout, ...]:
    """Return the paired delay, alcove and shifted-exit development rooms."""
    return tuple(_spacing_layout(context) for context in _TRANSFER_PROBES)


def predefined_exit_train_layouts() -> tuple[MiniGridKeyDoorLayout, ...]:
    """Return one-column shifted exits for public TRAIN demonstrations."""
    return tuple(_spacing_layout(context) for context in _EXIT_TRAIN)


def predefined_exit_probe_layouts() -> tuple[MiniGridKeyDoorLayout, ...]:
    """Reserve longer one-column approaches and wider offsets for development probes."""
    return tuple(_spacing_layout(context) for context in _EXIT_PROBES)


def predefined_geometry_train_layouts() -> tuple[MiniGridKeyDoorLayout, ...]:
    """Collect TRAIN views with a short end wall beside the locked door."""
    return tuple(_spacing_layout(context) for context in _GEOMETRY_TRAIN)


def predefined_geometry_probe_layouts() -> tuple[MiniGridKeyDoorLayout, ...]:
    """Reserve the T, flared hall and asymmetric wing for transfer probes."""
    return tuple(_spacing_layout(context) for context in _GEOMETRY_PROBES)


def predefined_bend_train_layouts() -> tuple[MiniGridKeyDoorLayout, ...]:
    """Return paired TRAIN bends with the keys one step from the start."""
    return tuple(_spacing_layout(context) for context in _BEND_TRAIN)


def predefined_bend_probe_layouts() -> tuple[MiniGridKeyDoorLayout, ...]:
    """Reserve the longer approach and deeper key branch for transfer."""
    return tuple(_spacing_layout(context) for context in _BEND_PROBES)


def _oriented_layouts(
    rooms: MappingProxyType[str, _Spacing], rotation: int
) -> tuple[MiniGridKeyDoorLayout, ...]:
    if type(rotation) is not int or not 0 <= rotation <= 3:
        raise ValueError("rotation must be a native integer in 0..3")
    suffix = f"_r{rotation}" if rotation else ""
    return tuple(_spacing_layout(context + suffix) for context in rooms)


def predefined_rotated_bend_layouts(rotation: int) -> tuple[MiniGridKeyDoorLayout, ...]:
    """Replay the bend probes under a specified number of clockwise quarter-turns."""
    return _oriented_layouts(_BEND_PROBES, rotation)


def predefined_switchback_train_layouts() -> tuple[MiniGridKeyDoorLayout, ...]:
    """Return short north-facing two-turn demonstrations in both key orders."""
    return tuple(_spacing_layout(context) for context in _SWITCH_TRAIN)


def predefined_switchback_probe_layouts(rotation: int) -> tuple[MiniGridKeyDoorLayout, ...]:
    """Reserve both longer two-turn approaches under a fixed physical rotation."""
    return _oriented_layouts(_SWITCH_PROBES, rotation)


def predefined_length_probe_layouts() -> tuple[MiniGridKeyDoorLayout, ...]:
    """Four bend and six switchback lengths, paired across exits and key orders."""
    return tuple(_spacing_layout(context) for context in _LENGTH_PROBES)


def predefined_lateral_probe_layouts() -> tuple[MiniGridKeyDoorLayout, ...]:
    """Reserve longer lateral crossings with both mirrors, key orders and exit positions."""
    return tuple(_spacing_layout(context) for context in _LATERAL_PROBES)


def predefined_early_probe_layouts() -> tuple[MiniGridKeyDoorLayout, ...]:
    """Reserve intermediate cue delays where the door appears before key pickup."""
    return tuple(_spacing_layout(context) for context in _EARLY_PROBES)


def predefined_delay_probe_layouts() -> tuple[MiniGridKeyDoorLayout, ...]:
    """Reserve longer returns and paired tile costs for transfer probes."""
    return tuple(_spacing_layout(context) for context in _DELAY_PROBES)


def predefined_forward_probe_layouts() -> tuple[MiniGridKeyDoorLayout, ...]:
    """Reserve new return lanes where the exit first appears during forward travel."""
    return tuple(_spacing_layout(context) for context in _FORWARD_PROBES)


def predefined_combined_probe_layouts() -> tuple[MiniGridKeyDoorLayout, ...]:
    """Pair pre-key decoys with delayed exit views on the original camera."""
    return tuple(_spacing_layout(context) for context in _COMBINED_PROBES)


def predefined_post_pickup_probe_layouts() -> tuple[MiniGridKeyDoorLayout, ...]:
    """Test unseen switchbacks with and without a lock after the first turn."""
    return tuple(_spacing_layout(context) for context in _POST_PICKUP_PROBES)


def predefined_two_decoy_probe_layouts() -> tuple[MiniGridKeyDoorLayout, ...]:
    """Reserve switchbacks with independently varied approach and crossing locks."""
    return tuple(_spacing_layout(context) for context in _TWO_DECOY_PROBES)


def predefined_layouts() -> tuple[MiniGridKeyDoorLayout, ...]:
    return (
        MiniGridKeyDoorLayout("A"),
        MiniGridKeyDoorLayout("B", 1, 4, True, "blue"),
        MiniGridKeyDoorLayout("C_train", 2, 3, True, "red"),
        MiniGridKeyDoorLayout("D", 3, 4, False, "yellow"),
    )


def predefined_recurring_train_layout() -> MiniGridKeyDoorLayout:
    """Original ordinary TRAIN geometry, separate from reserved probe/final layouts."""
    # Why: a new key position survives canonical encoding. Native G alone moves
    # its visible cue aside so that the branch-five left key is never overwritten.
    return MiniGridKeyDoorLayout("G_train", branch_row=5)


def predefined_probe_layouts() -> tuple[MiniGridKeyDoorLayout, MiniGridKeyDoorLayout]:
    """Declare cue-specific disposable probe contexts, separate from final D."""
    # Why: distinct cue contexts keep recurrent episodes separate in the existing
    # probe port. This geometry is fixed independently of final D outcomes; the
    # context is report metadata, not an added observation or generalization claim.
    return (
        MiniGridKeyDoorLayout("E-blue", 1, 3, False, "yellow"),
        MiniGridKeyDoorLayout("E-red", 1, 3, False, "yellow"),
    )


def predefined_distinct_probe_layouts() -> tuple[MiniGridKeyDoorLayout, MiniGridKeyDoorLayout]:
    """Move the key branch toward the door for a distinct public task.

    Why: wall color and compass are removed by canonical encoding. A changed
    key position survives that projection while retaining the original cue rule,
    native actions and nine-step path. Observed support is checked by the pilot.
    """
    return (
        MiniGridKeyDoorLayout("F-blue", branch_row=2),
        MiniGridKeyDoorLayout("F-red", branch_row=2),
    )


def _public_image(observation: tuple[float, ...]) -> np.ndarray:
    if (
        type(observation) is not tuple
        or len(observation) != 148
        or any(
            type(value) is not float or not isfinite(value) or not -1 <= value <= 1
            for value in observation
        )
    ):
        raise ValueError("teacher requires a tuple of148 finite native float coordinates")
    scales = np.tile(np.array([10.0, 5.0, 2.0]), 49)
    raw = (np.asarray(observation[:147], dtype=np.float64) + 1.0) * scales / 2.0
    direction = (observation[-1] + 1.0) * 1.5
    if np.any(np.abs(raw - np.rint(raw)) > 1e-8) or abs(direction - round(direction)) > 1e-8:
        raise ValueError("teacher observation must encode exact public MiniGrid integers")
    return np.rint(raw).astype(np.int64).reshape(7, 7, 3)


class CueKeyDoorTeacher:
    """One fresh teacher per episode, with cue and navigation phase from public history.

    Left/right/front references are egocentric public pixels, independent of map
    rotation, key swap or layout metadata. No target is reconstructed after hiding.
    """

    def __init__(self) -> None:
        self._cue: int | None = None
        self._phase = "approach_keys"
        self._turn_back = 0

    def choose_action(self, observation: tuple[float, ...]) -> int:
        image = _public_image(observation)
        if self._cue is None:
            cue_cells = image[image[:, :, 0] == 6]
            if len(cue_cells) != 1 or int(cue_cells[0, 1]) not in (0, 2):
                raise ValueError("teacher requires exactly one initial visible red or blue cue")
            self._cue = int(cue_cells[0, 1])
        if self._phase == "pickup":
            if tuple(image[3, 5, :2]) != (5, self._cue):
                raise ValueError("matching key must be visible in front before pickup")
            self._phase = "face_corridor"
            return 3
        if self._phase == "face_corridor":
            if tuple(image[3, 6, :2]) != (5, self._cue):
                raise ValueError("matching held key must be publicly visible after pickup")
            self._phase = "approach_door"
            return self._turn_back
        if self._phase == "approach_keys":
            candidates = [
                turn for turn, x in ((0, 2), (1, 4)) if tuple(image[x, 6, :2]) == (5, self._cue)
            ]
            if len(candidates) > 1:
                raise ValueError("matching adjacent key must be unique")
            if candidates:
                turn = candidates[0]
                self._turn_back = 1 - turn
                self._phase = "pickup"
                return turn
        front_object, _, state = map(int, image[3, 5])
        if front_object == 4:
            if self._phase != "approach_door":
                raise ValueError("door reached before a matching key was collected")
            return 2 if state == 0 else 5
        if self._phase == "approach_door" and front_object == 2:
            # At the end wall, a visible offset door tells us which way to turn.
            doors = [x for x in (1, 2, 4, 5) if image[x, 5, 0] == 4]
            if len(doors) != 1:
                raise ValueError("blocked corridor requires one visible offset door")
            self._phase = "follow_wall"
            return 0 if doors[0] < 3 else 1
        if self._phase == "follow_wall":
            # Once alongside the door, face it before unlocking with the held key.
            turns = [turn for turn, x in ((0, 2), (1, 4)) if image[x, 6, 0] == 4]
            if len(turns) > 1:
                raise ValueError("adjacent exit must be unique")
            if turns:
                self._phase = "approach_door"
                return turns[0]
        if front_object not in (1, 3, 8):
            raise ValueError("teacher path must expose traversable floor, door or goal")
        return 2
