"""Display the admitted family/arm activity counters at their original scope.

The public projection supplies one cell for every declared seed and arm.
Offers belong to a family and seed and stay outside the arm totals.
"""

from typing import Any


_Cell = dict[str, Any]
_RECORDED = "recorded_own_transactions"


def _scope(family: str, arm: str, records: bool) -> str:
    if family == "schedule":
        if records:
            return "neutral controller"
        if arm in ("backprop_12_no_sleep", "pc_12_no_sleep"):
            return "wide control"
        return "matched follower"
    return "arm record" if records else "counter only"


def render(view: dict[str, Any]) -> str:
    """Group in first appearance order and preserve the original missing outcomes."""
    groups: dict[tuple[str, str], list[_Cell]] = {}
    for cell in view["cells"]:
        groups.setdefault((cell["family"], cell["arm"]), []).append(cell)

    lines = [
        "| Family | Arm | Decision scope | Seeds | Recorded | Absent | Sleep attempts | Accepted | Rolled back | Skipped |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (family, arm), cells in groups.items():
        # An admitted row can report no attempts without recording individual
        # transactions. In that case all outcome counts must remain unknown.
        recorded = [
            row["recorded_transaction_outcomes"]
            for row in cells
            if row["transaction_scope"] == _RECORDED
        ]
        fields = (
            family,
            arm,
            _scope(family, arm, bool(recorded)),
            len(cells),
            len(recorded),
            len(cells) - len(recorded),
            sum(row["sleep_attempts"] for row in cells),
            *(
                sum(record[key] for record in recorded) if recorded else "unmeasured"
                for key in ("accepted", "rolled_back", "skipped")
            ),
        )
        lines.append("| " + " | ".join(map(str, fields)) + " |")
    return "\n".join(lines) + "\n"
