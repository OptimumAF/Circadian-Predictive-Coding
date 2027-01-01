"""Read parent call counters from the admitted historical activity decisions."""

from typing import Any

from src.app.historical_factor_work import _canonical

_Row = dict[str, Any]
_ADDS = (4, 8, 12, 16, 20)


def _parent(raw: _Row, outcome: str) -> tuple[int, int, int]:
    event = raw["event"]
    epoch = event["completed_epoch"]
    if type(epoch) is not int or not 1 <= epoch <= 24 or event["outcome"] != outcome:
        raise ValueError("parent selector decision differs")
    allowed = ("accepted", "rolled_back") if epoch % 4 == 0 else ("skipped",)
    requested = raw["requested_add_count"]
    changes = event["changes"]
    proposed, applied = changes["proposed_split_pairs"], changes["applied_split_pairs"]
    if (
        outcome not in allowed
        or type(requested) is not int
        or requested != int(epoch in _ADDS)
        or type(proposed) is not list
        or len(proposed) != requested
        or type(applied) is not list
        or _canonical(applied) != _canonical(proposed if outcome == "accepted" else [])
    ):
        raise ValueError("parent selector proposal differs")

    before, proposal, after = (raw[stage]["selector"] for stage in ("before", "proposed", "after"))
    start, offered, retained = (state["selection_calls"] for state in (before, proposal, after))
    if (
        any(type(count) is not int for count in (start, offered, retained))
        or not 0 <= start <= sum(boundary < epoch for boundary in _ADDS)
        or offered != start + requested
        or retained != (offered if outcome == "accepted" else start)
    ):
        raise ValueError("parent selector call counts differ")

    # Epoch 24 still has a guard but no split. Compare the opaque saved selector
    # declarations without interpreting or publishing any private state.
    committed = proposal if outcome == "accepted" else before
    if _canonical(after) != _canonical(committed) or (
        not requested and _canonical(proposal) != _canonical(before)
    ):
        raise ValueError("parent selector commit or restoration differs")
    return start, offered, retained


def selectors(row: _Row) -> dict[str, int | None]:
    """Return three saved cumulative snapshots, leaving unrelated scopes empty."""
    before: int | None = None
    proposed: int | None = None
    after: int | None = None
    try:
        if row["family"] == "parent":
            before, proposed, after = _parent(row["raw_record"], row["outcome"])
        elif row["family"] not in ("sleep", "schedule", "combined"):
            raise ValueError("unexpected historical decision family")
    except (KeyError, TypeError, RecursionError, OverflowError) as exc:
        raise ValueError("malformed historical selector declaration") from exc
    return {
        "selector_calls_before": before,
        "selector_calls_proposed": proposed,
        "selector_calls_after": after,
    }
