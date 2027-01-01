"""Extract only recorded structural changes and replay updates from one admitted decision."""

from typing import Any

_Row = dict[str, Any]
_Counts = dict[str, int | None]


def _require(valid: bool) -> None:
    if not valid:
        raise ValueError("inconsistent historical proposal or applied work")


def _counter(value: Any) -> int:
    _require(type(value) is int and value >= 0)
    return value


def _splits(pairs: Any) -> int:
    _require(type(pairs) is list)
    parents, children = set(), set()
    for pair in pairs:
        _require(type(pair) is list and len(pair) == 2)
        parent, child = map(_counter, pair)
        _require(parent != child and parent not in parents and child not in children)
        parents.add(parent)
        children.add(child)
    return len(pairs)


def _removals(ids: Any) -> int:
    _require(type(ids) is list and all(type(value) is int and value >= 0 for value in ids))
    _require(len(set(ids)) == len(ids))
    return len(ids)


def _structure(changes: _Row, outcome: str) -> _Counts:
    proposed = changes["proposed_split_pairs"]
    applied = changes["applied_split_pairs"]
    # A pending prune retains the neuron. Only actual removals affect width,
    # and those can include a previously pending ID finalized during replay.
    removed = changes["proposed_removed_prune_ids"]
    retained = changes["applied_removed_prune_ids"]
    result: _Counts = {
        "proposed_splits": _splits(proposed),
        "applied_splits": _splits(applied),
        "proposed_prunes": _removals(removed),
        "applied_prunes": _removals(retained),
    }
    if outcome == "skipped":
        _require(not proposed and not removed)
    _require(applied == (proposed if outcome == "accepted" else []))
    _require(retained == (removed if outcome == "accepted" else []))
    return result


def _replay_ids(ids: Any, count: int) -> None:
    _require(type(ids) is list and len(ids) == count and all(type(v) is str and v for v in ids))


def _schedule(raw: _Row, outcome: str, owner: str) -> _Counts:
    attempted = outcome != "skipped"
    _require(raw["policy"] == owner and raw["attempted"] is attempted)
    _require(owner != "no_sleep" or not attempted)
    proposed = _counter(raw["proposed_replay_updates"])
    _require(_counter(raw["proposed_replay_examples"]) == proposed == (2 if attempted else 0))
    offered = raw["proposed_replay_ids"]
    _replay_ids(offered, proposed)
    # One neutral controller, three matched appliers. Validate the full ordered
    # evidence before counting the recorded neutral application once.
    methods = raw["applied_ids_by_method"]
    _require(type(methods) is dict and methods.keys() == {"backprop", "pc", "neutral"})
    expected = offered if outcome == "accepted" else []
    for applied_ids in methods.values():
        _require(type(applied_ids) is list and applied_ids == expected)
    return {
        "proposed_splits": None,
        "applied_splits": None,
        "proposed_prunes": None,
        "applied_prunes": None,
        "proposed_replay": proposed,
        "applied_replay": len(methods["neutral"]),
    }


def _individual(raw: _Row, owner: str, outcome: str, parent: bool) -> _Counts:
    event = raw["event"]
    _require(raw["name"] == owner and event["outcome"] == outcome)
    changes = event["changes"]
    result = _structure(changes, outcome)
    candidates = _removals(changes["proposed_prune_ids"])
    # Neither fixed protocol used deferred removal. A disabled component
    # still has saved empty lists, unlike the schedule's absent structural fields.
    for field in ("proposed_scheduled_prune_ids", "applied_scheduled_prune_ids"):
        _require(_removals(changes[field]) == 0)
    if outcome == "skipped" or parent or owner == "minus_structure":
        _require(not candidates and not result["proposed_prunes"])
    if owner == "minus_structure":
        _require(not result["proposed_splits"])
    if owner == "minus_schedule":
        _require(outcome == "skipped")

    replay = event["replay"]
    proposed = _counter(replay["proposed_updates"])
    applied = _counter(replay["applied_updates"])
    _require(_counter(replay["proposed_examples"]) == proposed)
    _require(_counter(replay["applied_examples"]) == applied)
    _require(applied == (proposed if outcome == "accepted" else 0))
    if parent or outcome == "skipped" or owner in ("minus_replay", "periodic_structure_only"):
        _require(proposed == 0)
    else:
        _require(proposed == 2)
    if not parent:
        offered, kept = raw["proposed_replay_ids"], raw["applied_replay_ids"]
        _replay_ids(offered, proposed)
        _replay_ids(kept, applied)
        _require(kept == (offered if outcome == "accepted" else []))
    return {**result, "proposed_replay": proposed, "applied_replay": applied}


def counts(row: _Row) -> _Counts:
    """Check one saved transaction after activity admission. Never emit private identities."""
    try:
        family, owner, outcome = row["family"], row["owner"], row["outcome"]
        raw = row["raw_record"]
        _require(type(raw) is dict and outcome in ("accepted", "rolled_back", "skipped"))
        if family == "schedule":
            _require(raw["outcome"] == outcome)
            return _schedule(raw, outcome, owner)
        if family in ("combined", "parent"):
            return _individual(raw, owner, outcome, family == "parent")
        _require(family == "sleep" and outcome != "skipped" and raw["outcome"] == outcome)
        result = _structure(raw, outcome)
        expected = int(owner == "structure_only")
        _require(result["proposed_splits"] == result["proposed_prunes"] == expected)
        # The A-boundary declaration saved only the applied update counter.
        retained = _counter(raw["replay_updates"])
        _require(retained == 0)
        return {**result, "proposed_replay": None, "applied_replay": retained}
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError("malformed historical proposal record") from exc
