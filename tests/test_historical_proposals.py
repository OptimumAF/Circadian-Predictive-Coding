"""Check the admitted activity join using inert decision and counter ports."""

import json
from typing import Any

import pytest

from src.app import historical_proposals as proposals

Row = dict[str, Any]
_PRIVATE = "PRIVATE_SENTINEL"
_ADDRESSES = (
    {
        "owner": "structure_only",
        "family": "sleep",
        "seed": 151,
        "phase": "a",
        "epoch": 12,
        "outcome": "accepted",
    },
    {
        "owner": "random_growth",
        "family": "parent",
        "seed": 359,
        "phase": "b",
        "epoch": 1,
        "outcome": "rolled_back",
    },
)
_COUNTS = (
    {
        "proposed_splits": 1,
        "applied_splits": 1,
        "proposed_prunes": 0,
        "applied_prunes": 0,
        "proposed_replay": None,
        "applied_replay": None,
    },
    {
        "proposed_splits": 1,
        "applied_splits": 0,
        "proposed_prunes": 0,
        "applied_prunes": 0,
        "proposed_replay": 0,
        "applied_replay": 0,
    },
)
_SELECTORS = (
    {
        "selector_calls_before": None,
        "selector_calls_proposed": None,
        "selector_calls_after": None,
    },
    {
        "selector_calls_before": 0,
        "selector_calls_proposed": 1,
        "selector_calls_after": 0,
    },
)


def _ports(monkeypatch, fault=""):
    bodies = {
        f"p612-confirmation-activity{suffix}.result.json": b"invented" for suffix in ("", "-repeat")
    }
    calls: list[str] = []
    public: list[Row] = [dict(record) for record in _ADDRESSES]
    raw: list[Row] = [
        {**record, "raw_record": {"ordinal": i, "hidden": _PRIVATE}}
        for i, record in enumerate(public)
    ]
    if fault == "missing":
        raw.pop()
    elif fault == "short_view":
        public.pop()
    elif fault == "reversed":
        raw.reverse()
    elif fault == "alias":
        raw[-1]["epoch"] = True
    elif fault == "outcome":
        raw[-1]["outcome"] = "accepted"

    def admit(parts):
        calls.append("admit")
        assert parts == bodies
        if fault == "refused":
            raise ValueError("activity refused")
        return {"decisions": public, "replay_offers": [{"ordinal": 0}]}

    def decode(data):
        calls.append("decode")
        assert data == b"invented"
        return {"decisions": raw, "replay_offers": [{"private": _PRIVATE}]}

    def counts(row):
        i = row["raw_record"]["ordinal"]
        calls.append(f"counts:{i}")
        result: Row = dict(_COUNTS[i])
        if i == 1:
            if fault == "bool_count":
                result["applied_splits"] = False
            elif fault == "private":
                result["proposal_ids"] = [_PRIVATE]
        return result

    def selectors(row):
        i = row["raw_record"]["ordinal"]
        calls.append(f"selectors:{i}")
        result: Row = dict(_SELECTORS[i])
        if i == 1:
            if fault == "negative":
                result["selector_calls_after"] = -1
            elif fault == "discontinuity":
                result.update(
                    selector_calls_before=2, selector_calls_proposed=3, selector_calls_after=2
                )
            elif fault == "missing_counter":
                del result["selector_calls_proposed"]
        return result

    monkeypatch.setattr(proposals, "ROW_COUNT", 2)
    monkeypatch.setattr(proposals, "build_view", admit)
    monkeypatch.setattr(proposals, "_decode", decode)
    monkeypatch.setattr(proposals, "counts", counts)
    monkeypatch.setattr(proposals, "selectors", selectors)
    return bodies, calls


def test_admitted_rows_keep_missing_and_zero_separate_without_replay_offers(monkeypatch):
    bodies, calls = _ports(monkeypatch)
    rows = proposals.build_rows(bodies)
    assert calls[:2] == ["admit", "decode"]
    assert sorted(calls[2:]) == ["counts:0", "counts:1", "selectors:0", "selectors:1"]
    expected = [
        {"index": i, **address, **_COUNTS[i], **_SELECTORS[i]}
        for i, address in enumerate(_ADDRESSES)
    ]
    assert rows == expected
    for actual, wanted in zip(rows, expected, strict=True):
        assert all(type(actual[key]) is type(value) for key, value in wanted.items())
    assert _PRIVATE not in json.dumps(rows)


def test_refused_pair_never_reaches_decoder_or_proposal_ports(monkeypatch):
    bodies, calls = _ports(monkeypatch, "refused")
    with pytest.raises(ValueError):
        proposals.build_rows(bodies)
    assert calls == ["admit"]


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "short_view",
        "reversed",
        "alias",
        "discontinuity",
        "outcome",
        "bool_count",
        "private",
        "negative",
        "missing_counter",
    ],
)
def test_mismatch_or_late_counter_drift_refuses_all_rows(monkeypatch, fault):
    bodies, _ = _ports(monkeypatch, fault)
    with pytest.raises(ValueError) as refusal:
        proposals.build_rows(bodies)
    assert _PRIVATE not in str(refusal.value)
