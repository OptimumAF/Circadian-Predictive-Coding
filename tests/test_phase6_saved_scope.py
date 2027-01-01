"""Cross-check the historical Phase 6 smoke claim against printed P9.5b34 receipts.

The full-stack review includes two earlier checks. Input admission checked
the same four records as the final semantic review. This test guards the
documented arithmetic and deferral only, without loading study records.
"""

from dataclasses import dataclass
from pathlib import Path
import re

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
INVENTORY = "phase6-smoke-evidence-inventory"
BASIC = "phase6-config-result-semantic-validation"
EFFECTS = "phase6-side-effect-difficulty-semantic-validation"
STRUCTURE = "phase6-structure-trigger-semantic-validation"
STACK = "phase6-full-stack-semantic-validation"
ADMISSION = "phase6-repeated-representative-input-admission"
REPEATED = "phase6-repeated-representative-semantic-validation"
SUMMARY = "phase6-available-evidence-reconciliation"


def documents() -> dict[str, str]:
    names = (
        INVENTORY,
        BASIC,
        EFFECTS,
        STRUCTURE,
        STACK,
        ADMISSION,
        REPEATED,
        SUMMARY,
        "phase6-smoke-matrix",
        "presentation-evidence-routes",
        "published-experiment-register",
    )
    return {name: (DOCS / f"{name}.md").read_text(encoding="utf-8") for name in names}


def counts(guide: str, statement: str) -> tuple[int, ...]:
    """Read one labelled clause, ignoring wrapping and thousands delimiters."""
    text = " ".join(guide.replace("–", "-").split())
    # Escape the prose before inserting the numeric capture for each placeholder.
    number = r"([1-9][0-9]{0,2}(?:,[0-9]{3})+|[1-9][0-9]*)"
    pattern = number.join(re.escape(part) for part in statement.split("#"))
    matches = list(re.finditer(pattern, text))
    assert len(matches) == 1, f"expected exactly one {statement!r} claim"
    return tuple(int(value.replace(",", "")) for value in matches[0].groups())


@dataclass(frozen=True)
class Scope:
    bodies: int
    nodes: int
    controls: int


def combine(*scopes: Scope) -> Scope:
    return Scope(
        sum(s.bodies for s in scopes), sum(s.nodes for s in scopes), sum(s.controls for s in scopes)
    )


def stage_totals(guide: dict[str, str], shared: int) -> Scope:
    """Combine the config/result, v10–11, v12–13 and v14 increments once each."""
    basic_bodies, basic_nodes = counts(
        guide[BASIC], "All# toy/Torch/continual-v5 bodies (# complete typed nodes)"
    )
    semantic, structural, total = counts(
        guide[BASIC], "# semantic corruption controls plus# structural controls refuse:# total."
    )
    assert structural == shared
    assert semantic + shared == total
    assert basic_bodies == 15
    first = Scope(basic_bodies, basic_nodes, semantic)

    effect_bodies, effect_nodes = counts(
        guide[EFFECTS], "Complete#v10/v11 bodies/#typednodes checked:"
    )
    assert "Forty independent semantic refusals," in guide[EFFECTS]
    (complete,) = counts(guide[EFFECTS], "rehashed altered manifest controls,#total controls.")
    assert complete == 40 + shared

    structure_nodes, structure_controls, structure_total = counts(
        guide[STRUCTURE],
        "All four complete v12 structural/v13 trigger train-scored bodies/#typednodes checked;#semantic corruption refusals,#total controls.",
    )
    assert structure_controls + shared == structure_total

    (stack_nodes,) = counts(
        guide[STACK], "Three whole v14 schedule/training/outcome bodies/#typednodes pass."
    )
    refusals, subtotal = counts(
        guide[STACK], "#semantic corruptions refused,#controls for current three-body increment."
    )
    assert refusals + shared == subtotal

    # The nine-file reconciliation includes the three smaller increments.
    stack = combine(
        Scope(effect_bodies, effect_nodes, 40),
        Scope(4, structure_nodes, structure_controls),
        Scope(3, stack_nodes, refusals),
    )
    observed = counts(
        guide[STACK],
        "Full#paths exactly equal all registered v10-v14 originals, no omission/deduplication;#typednodes and#unique semantic refusals plus#shared structural controls",
    )
    assert observed == (stack.bodies, stack.nodes, stack.controls, shared)
    assert observed[0] == 9
    return combine(first, stack)


def inventory_totals(guide: dict[str, str]) -> Scope:
    inventory = guide[INVENTORY]
    source_files, byte_count = counts(inventory, "All# registered originals (# bytes) were frozen")
    (nodes,) = counts(inventory, "inventory contains# ordered typed nodes.")
    (shared,) = counts(inventory, "full ordered projection.# controls refuse")
    assert "Scope is structural equality only" in inventory
    assert (source_files, byte_count, nodes, shared) == (38, 4_879_344, 109_423, 23)
    summary = guide[SUMMARY]
    assert counts(summary, "Fresh full freeze:# registered originals/#B;") == (
        source_files,
        byte_count,
    )
    assert counts(summary, "Inventory contains all# ordered typed nodes,") == (nodes,)
    # A Windows clone can check the same matrix out with CRLF.
    matrix = guide["phase6-smoke-matrix"]
    (matrix_size,) = counts(inventory, "original#-byte Phase6 smoke matrix context")
    assert counts(summary, "original#B/#-line matrix;") == (matrix_size, len(matrix.splitlines()))
    assert len(matrix.encode("utf8")) == matrix_size
    return Scope(source_files, nodes, shared)


def repeated_scope(guide: dict[str, str]) -> Scope:
    assert "Two complete declared feasibility request/result JSON supplements" in guide[ADMISSION]
    (admission,) = counts(
        guide[ADMISSION], "Four selected records preserve all#ordered typed nodes."
    )
    (repeated,) = counts(guide[REPEATED], "Four complete selected records contain#typed nodes/")
    assert admission == repeated
    supplements = counts(guide[ADMISSION], "all#supplement typed nodes")
    assert supplements == counts(guide[REPEATED], "and#supplement typed nodes") == (221,)
    assert "Thirty-seven independent admission corruptions refused" in guide[ADMISSION]
    assert (
        "One hundred thirty-two meaningful independent semantic corruptions refused"
        in guide[REPEATED]
    )
    assert (
        "Four admission records duplicate four semantically validated records and are counted once."
        in guide[SUMMARY]
    )
    return Scope(4, repeated, 132)


def check_partition(guide: dict[str, str]) -> None:
    inventory = inventory_totals(guide)
    summary = guide[SUMMARY]
    # Admission describes the same four originals. Only the later semantic scope adds them.
    accepted = combine(stage_totals(guide, inventory.controls), repeated_scope(guide))
    partition = counts(
        summary,
        "Exact registered partition:# available saved-semantic bodies/# nodes;# human-deferred v6-v9 bodies/# structural-only nodes.",
    )
    assert partition[:2] == (accepted.bodies, accepted.nodes)
    deferred = inventory.bodies - accepted.bodies
    assert partition[2:] == (deferred, inventory.nodes - accepted.nodes)
    assert (accepted.bodies, deferred) == (28, 10)
    assert counts(
        guide[BASIC],
        "Semantic b34b is not complete:# v6-v14 bodies and# repeated/representative bodies",
    ) == (deferred + 9, 4)
    # Reconcile the earlier remaining-work count without revisiting the deferred bodies.
    assert counts(
        guide[STRUCTURE],
        "Remaining#original semantic bodies comprise#human-deferred v6-v9,#v14 and#repeated/representative;",
    ) == (deferred + 3 + 4, deferred, 3, 4)
    assert counts(
        summary,
        "Carried# unique semantic controls plus# admission controls and# shared structural controls;",
    ) == (accepted.controls, 37, inventory.controls)
    (direct,) = counts(summary, "current independent reconciliation rejected# direct corruptions")
    assert direct == 37  # New reconciliation refusals are outside the carried controls.
    assert "Original matrix and physical execution gates remain unfinished." in summary
    assert "presentation parents remain unchecked." in summary
    assert "P9.5b34b2a remains HUMAN-DEFERRED" in summary
    assert "no v6-v9 semantic work resumed." in summary.replace("–", "-")
    assert "Phase6 presentation remain unproved." in summary
    assert "Saved records and opaque hashes do not establish physical execution." in summary

    check_inventory_rows(guide, inventory.bodies, accepted.bodies)


def check_inventory_rows(guide: dict[str, str], source_files: int, saved: int) -> None:
    (family,) = [
        row
        for row in guide["published-experiment-register"].splitlines()
        if row.startswith("| `phase6-smoke` ")
    ]
    assert family.split("|")[4].strip() == f"{source_files} / 0"
    assert "Descriptive pipeline fixtures" in family
    assert "not general superiority evidence" in family
    assert "[docs/phase6-smoke-matrix.md](phase6-smoke-matrix.md)" in family
    (row,) = [
        line
        for line in guide["presentation-evidence-routes"].splitlines()
        if line.startswith("| [phase6-smoke]")
    ]
    assert f"| {source_files} | Partial " in row
    assert "](phase6-smoke-matrix.md)" in row
    assert f"]({SUMMARY}.md)" in row
    assert f"Keep {saved} saved semantic records separate from ten structural-only records." in row
    assert "Physical and presentation criteria remain open." in row


def test_layout_and_grouping_delimiters_do_not_change_the_counts() -> None:
    claims = documents()
    claims[INVENTORY] = claims[INVENTORY].replace("109,423 ordered", "109423\nordered")
    claims[SUMMARY] = claims[SUMMARY].replace("78581 nodes", "78,581 nodes")
    check_partition(claims)


def test_registered_phase6_scope_matches_saved_guide_claims() -> None:
    check_partition(documents())


@pytest.mark.parametrize(
    ("guide", "original", "change"),
    [
        ("phase6-smoke-matrix", "Phase 6 smoke coverage matrix", "Phase 6 smoke matrix"),
        (
            "published-experiment-register",
            "| 38 / 0 | Descriptive pipeline",
            "| 39 / 0 | Descriptive pipeline",
        ),
        (INVENTORY, "109,423 ordered typed nodes", "109,424 ordered typed nodes"),
        (
            INVENTORY,
            "109,423 ordered typed nodes.",
            "109,423 ordered typed nodes. inventory contains109,423 ordered typed nodes.",
        ),
        (INVENTORY, "Scope is structural equality only", "Scope includes semantics"),
        (BASIC, "All15 toy", "All16 toy"),
        (SUMMARY, "Exact registered partition:", "Different partition:"),
        (BASIC, "complete:19 v6-v14 bodies", "complete:09 v6-v14 bodies"),
        (BASIC, "plus23 structural controls", "plus24 structural controls"),
        (EFFECTS, "7754typednodes", "7755typednodes"),
        (STRUCTURE, "86semantic corruption refusals", "87semantic corruption refusals"),
        (STACK, "Full9paths", "Full12paths"),
        (STACK, "61027typednodes", "27766typednodes"),
        (ADMISSION, "all12401ordered typed nodes", "all12622ordered typed nodes"),
        (REPEATED, "Four complete selected records", "Eight complete selected records"),
        (SUMMARY, "78581 nodes", "78802 nodes"),
        (SUMMARY, "78581 nodes", "78581 nodes plus 221 counted probe nodes"),
        (SUMMARY, "30842 structural-only nodes", "30841 structural-only nodes"),
        (SUMMARY, "28 available saved-semantic bodies", "32 available saved-semantic bodies"),
        (SUMMARY, "37 admission controls", "74 admission controls"),
        (STACK, "23shared structural controls", "46shared structural controls"),
        (SUMMARY, "rejected37 direct corruptions", "rejected38 direct corruptions"),
        (SUMMARY, "presentation parents remain unchecked.", "presentation parents accepted."),
        (SUMMARY, "10 human-deferred", "10 approved"),
        (SUMMARY, "structural-only nodes.", "semantic nodes."),
        (SUMMARY, "are counted once.", "are counted twice."),
        (SUMMARY, "Carried367 unique semantic controls", "Carried404 unique semantic controls"),
        (SUMMARY, "23 shared structural controls", "138 shared structural controls"),
        (SUMMARY, "remains HUMAN-DEFERRED", "was completed"),
        (SUMMARY, "do not establish physical execution.", "establish physical execution."),
        (
            "presentation-evidence-routes",
            "Keep 28 saved semantic records",
            "Keep 38 saved semantic records",
        ),
        (
            "presentation-evidence-routes",
            "Physical and presentation criteria remain open.",
            "Physical execution proved.",
        ),
    ],
)
def test_inconsistent_markdown_is_refused(guide: str, original: str, change: str) -> None:
    claims = documents()
    assert original in claims[guide], guide
    claims[guide] = claims[guide].replace(original, change, 1)
    with pytest.raises(AssertionError):
        check_partition(claims)
